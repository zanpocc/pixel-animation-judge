"""把 Knight 的 Slash + Slash2 + Slash3 拼成三连击（combo）训练组。

背景：用户 2026-12-11 问过没训过的动作（比如三连击）Judge
能不能评。当时只能答“不能，动作条件是未知字”。第二轮把
attack 加进了训练，但三段连招本身一直没建：Slash / Slash2 /
Slash3 是三组独立的单段攻击，Judge 学不到“段与段衔接、
顺序不能乱”这件事。

拼法：三段帧直接首尾相接（46 + 101 + 51 = 198 帧）。
2026-12-13 实测衔接质量：段边界帧差（Slash 末帧→Slash2
首帧 2.2、Slash2 末帧→Slash3 首帧 1.92）与段内相邻帧差
（约 2.0–2.7）同量级，三段的包围盒也一致（脚底同基线），
拼起来没有位置跳变——每段都从近中立姿势起、回收势止，
正是游戏里连招的接法。

坏样本：5 种通用破坏（m2.CORRUPTIONS）+ 连招专属的
segment_shuffle（段落轮换成 3-1-2 顺序）。段序打乱后
单帧都“没问题”，错的只是段与段的先后——这是连招区别于
单段攻击的核心信号，整段倒放（shuffle）替代不了它。

用法（在已有 slash-knight 等三组的目录上跑）：
  py data/cut_combo.py --samples data/samples
输出 combo-knight 组（meta.json 里 action=combo），
训练前 judge_model.py 的 ACTION_SPECS 已有 combo 说明。
"""
import argparse
import importlib.util
import json
from pathlib import Path

from PIL import Image


def load_m2_dataset(script: Path):
    spec = importlib.util.spec_from_file_location("m2_dataset", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("frame_*.png"),
                  key=lambda p: int(p.stem.split("_")[1]))


def corrupt_segment_shuffle(segments: list[list[Image.Image]]) -> list[Image.Image]:
    """段落轮换：[1,2,3] -> [3,1,2]。单帧全对，段序全错。"""
    order = [segments[-1]] + segments[:-1]
    return [f.copy() for seg in order for f in seg]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True,
                    help="含 slash-knight / slash2-knight / slash3-knight 的目录")
    args = ap.parse_args()
    samples = Path(args.samples)
    m2 = load_m2_dataset(Path(__file__).with_name("m2-dataset.py"))

    segments = []
    for name in ("slash-knight", "slash2-knight", "slash3-knight"):
        files = frame_files(samples / name / "frames")
        if not files:
            raise SystemExit(f"{samples / name} 里没有帧，先把攻击组切出来")
        segments.append([Image.open(p).convert("RGBA") for p in files])
    frames = [m2.normalize(f) for seg in segments for f in seg]
    print(f"三段帧数：{[len(s) for s in segments]}，连招共 {len(frames)} 帧")

    outdir = samples / "combo-knight"
    good_dir = outdir / "frames"
    good_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(good_dir / f"frame_{i}.png")

    corruptions = dict(m2.CORRUPTIONS)
    corruptions["segment_shuffle"] = lambda _: corrupt_segment_shuffle(segments)
    pairs = []
    for name, fn in corruptions.items():
        bad = [m2.normalize(f) for f in fn(frames)]
        if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
            print(f"跳过 {name}：与好样本相同")
            continue
        if m2.identical_after_sampling(frames, bad):
            print(f"跳过 {name}：抽帧后与好样本相同（标签噪声）")
            continue
        bad_dir = outdir / "corrupted" / name
        bad_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(bad):
            f.save(bad_dir / f"frame_{i}.png")
        pairs.append({"good": "frames", "bad": f"corrupted/{name}",
                      "corruption": name, "n_frames": len(frames)})
    (outdir / "pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "meta.json").write_text(
        json.dumps({"n_frames": len(frames), "fps": 8.0,
                    "n_pairs": len(pairs), "action": "combo",
                    "segments": [len(s) for s in segments]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"combo-knight：{len(frames)} 帧，{len(pairs)} 对，写到 {outdir}")


if __name__ == "__main__":
    main()
