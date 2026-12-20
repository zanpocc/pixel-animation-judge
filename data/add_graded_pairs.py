"""给已有数据组追加分级严重度配对链（2026-12-19 第十一轮）。

弧线先导批（第九轮判官打分，46.2% 成对一致）暴露三个程度盲区：
- 总分不奖励弧线高度（与抬升量秩相关 -0.61）：弧线信号只有
  二值版 arc_break，总分从没在“只差抬升量”上排过序；
- 单帧异常一帧定生死（G3-s0 去 f2 后原始分 -4.01 -> +5.04）：
  单帧破坏只有极端版 frame_swap（整帧镜像）；
- 身份崩坏只被轻罚（G4 一致性 66.1）：身份破坏只有整段版。

分级链给每类缺陷加一个中间档，成对序变成三级：
  frames > arc_grade（抬升减半） > arc_break（贴地）
  frames > frame_grade（单帧轻压扁） > frame_swap（单帧镜像）
  frames > identity_grade（单帧轻配色） > identity_flicker（隔帧强偏移）

链的第二级把分级目录写进 pairs.json 的 good 字段，
train_judge.py 的 PairDataset 已改为按 good 字段加载
（此前写死 frames，分级链会被读成重复对）。

守卫与 add_corruptions.py 一致：任一对抽帧后逐像素相同就跳过；
arc_grade 自带腾空门槛（脚底高度差 <8px 原样返回，守卫跳过）；
极端版目录缺失时先补生成，保证链完整。已存在的对不重复加。

弧线链只对 jump/run 动作生成（2026-12-19 审计修正）：语料
走路帧的脚底高度差多来自背景残留（平台/百叶）而非身体起伏，
把起伏压平对走路反而更稳，标坏是标签噪声；走路的基线不稳
已有 arc_jitter 覆盖。frame/identity 两条链对全部动作成立
（单帧姿态/配色缺陷与动作无关）。

用法：
  py data/add_graded_pairs.py --samples data/samples
"""
import argparse
import importlib.util
import json
from pathlib import Path

from PIL import Image

# (分级破坏, 极端版破坏, 链第二级标签)
CHAINS = (
    ("frame_grade", "frame_swap", "frame_swap"),
    ("identity_grade", "identity_flicker", "identity_flicker"),
)

# 弧线链（第十二轮备包，2026-12-20）：多级档位从轻到重，
# 相邻对依次 frames > 0.75 > 0.5 > 0.25 > arc_break。
# 第十一轮只有 0.5 一档，弧线相邻教学对仅 37 对（全部对的
# 1.4%），frame/identity 链各 194 对——多级化后每个合格
# 跳跃组贡献 4 对相邻对。旧对（frames>arc_grade、
# arc_grade>arc_break）已在数据里时由去重逻辑跳过，不重复加。
ARC_LEVELS = ("arc_grade75", "arc_grade", "arc_grade25")


def load_m2_dataset(script: Path):
    spec = importlib.util.spec_from_file_location("m2_dataset", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("frame_*.png"),
                  key=lambda p: int(p.stem.split("_")[1]))


def load_frames(folder: Path) -> list[Image.Image]:
    return [Image.open(p).convert("RGBA") for p in frame_files(folder)]


def save_frames(frames: list[Image.Image], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(folder / f"frame_{i}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    args = ap.parse_args()
    root = Path(args.samples)
    m2 = load_m2_dataset(Path(__file__).with_name("m2-dataset.py"))

    added = {}
    total_before = total_after = 0
    for group in sorted(root.iterdir()):
        if not group.is_dir() or not (group / "pairs.json").exists():
            continue
        frames = load_frames(group / "frames")
        if len(frames) < 4:
            continue
        meta_path = group / "meta.json"
        action = ""
        if meta_path.exists():
            action = json.loads(meta_path.read_text(encoding="utf-8")).get("action", "")
        if not action:
            action = group.name.split("-")[0]
        pairs = json.loads((group / "pairs.json").read_text(encoding="utf-8"))
        total_before += len(pairs)
        have = {(p.get("good", "frames"), p["bad"], p["corruption"]) for p in pairs}

        def ensure_dir(name: str):
            """生成破坏目录（已存在则直接加载），返回帧列表或 None（守卫跳过）。"""
            d = group / "corrupted" / name
            if d.exists() and frame_files(d):
                return load_frames(d)
            bad = [m2.normalize(f) for f in m2.CORRUPTIONS[name](frames)]
            if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
                return None
            save_frames(bad, d)
            return bad

        def add_pair(good_rel, good_frames, bad_rel, bad_frames, label):
            key = (good_rel, bad_rel, label)
            if key in have:
                return
            if m2.identical_after_sampling(good_frames, bad_frames):
                return
            pairs.append({"good": good_rel, "bad": bad_rel,
                          "corruption": label, "n_frames": len(frames)})
            have.add(key)
            added[label] = added.get(label, 0) + 1

        for graded, extreme, chain_label in CHAINS:
            graded_frames = ensure_dir(graded)
            if graded_frames is None:
                continue
            add_pair("frames", frames, f"corrupted/{graded}", graded_frames, graded)
            extreme_frames = ensure_dir(extreme)
            if extreme_frames is None:
                continue
            add_pair(f"corrupted/{graded}", graded_frames,
                     f"corrupted/{extreme}", extreme_frames, chain_label)

        if action in ("jump", "run"):
            prev_rel, prev_frames = "frames", frames
            for level in ARC_LEVELS:
                level_frames = ensure_dir(level)
                if level_frames is None:
                    break
                add_pair(prev_rel, prev_frames,
                         f"corrupted/{level}", level_frames, level)
                prev_rel, prev_frames = f"corrupted/{level}", level_frames
            else:
                extreme_frames = ensure_dir("arc_break")
                if extreme_frames is not None:
                    add_pair(prev_rel, prev_frames,
                             "corrupted/arc_break", extreme_frames, "arc_break")

        total_after += len(pairs)
        (group / "pairs.json").write_text(
            json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        meta_path = group / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["n_pairs"] = len(pairs)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(f"新增对（按标签）：{added}")
    print(f"成对样本：{total_before} -> {total_after}")


if __name__ == "__main__":
    main()
