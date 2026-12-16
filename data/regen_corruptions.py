"""重生成 scale_jitter / foot_slide 坏样本，并清掉抽帧后与好样本相同的对。

2026-12-13 发现的两个破坏设计问题（详见 m2-dataset.py 里
两个函数的注释）：
- scale_jitter 只改第 2 帧，长序列抽帧到 16 帧后坏样本与
  好样本逐像素相同：332 对里 6 对是分不开的标签噪声，
  正好对应第二轮 scale_jitter 的 63/69。
- foot_slide 用 i*3 无上限漂移，长序列角色被推出画布：
  69 组里 13 组的抽样坏帧像素保留不足一半。

这个脚本对每个组：用新版函数重写 corrupted/scale_jitter
与 corrupted/foot_slide；再对全部 5 种破坏跑
identical_after_sampling 守卫，抽帧后与好样本相同的对
从 pairs.json 里删掉（实测只有 idle-knight 的 shuffle：
51 帧近静止待机倒放后抽样帧全同）。好样本 frames/ 不动，
palette_shift / shuffle / loop_break 的坏帧不动（守卫
通过的原样保留）。meta.json 的 n_pairs 同步更新。

用法：
  py data/regen_corruptions.py --samples data/samples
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    args = ap.parse_args()
    root = Path(args.samples)
    m2 = load_m2_dataset(Path(__file__).with_name("m2-dataset.py"))

    total_before = total_after = 0
    for group in sorted(root.iterdir()):
        if not group.is_dir() or not (group / "pairs.json").exists():
            continue
        frames = [Image.open(p).convert("RGBA")
                  for p in frame_files(group / "frames")]
        pairs = json.loads((group / "pairs.json").read_text(encoding="utf-8"))
        total_before += len(pairs)

        # 重写两种改过的破坏（只重写 pairs 里已有的，避免给
        # 本来就没有该破坏的组凭空加对）。
        for name in ("scale_jitter", "foot_slide"):
            if not any(p["corruption"] == name for p in pairs):
                continue
            bad = [m2.normalize(f) for f in m2.CORRUPTIONS[name](frames)]
            bad_dir = group / "corrupted" / name
            bad_dir.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(bad):
                f.save(bad_dir / f"frame_{i}.png")

        # 守卫：抽帧后与好样本相同的对删掉。
        kept = []
        for p in pairs:
            bad = [Image.open(f).convert("RGBA")
                   for f in frame_files(group / p["bad"])]
            if m2.identical_after_sampling(frames, bad):
                print(f"{group.name}：删掉 {p['corruption']} 对（抽帧后与好样本相同）")
                continue
            kept.append(p)
        total_after += len(kept)
        (group / "pairs.json").write_text(
            json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
        meta_path = group / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["n_pairs"] = len(kept)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(f"成对样本：{total_before} -> {total_after}")


if __name__ == "__main__":
    main()
