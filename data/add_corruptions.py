"""给已有数据组追加退化动作破坏（2026-12-16 第四轮）。

第三轮候选测试暴露：Judge 没学过生图式失败（中段冻住、
只做半个周期、整段静止、跳跃没弧线），把冻住的 walk
打了 97.6 分、把真 walk 打了 13.3 分。m2-dataset.py 新增
segment_repeat / half_cycle / static_pose / arc_break 四种
破坏后，用这个脚本给每个已有组补上新对：

- 退化动作破坏先过 mean_motion 闸门：近静止序列（待机）
  冻住也不算坏，跳过。
- arc_break 自带腾空检查：脚底高度差 <8px 原样返回，
  再被 identical_after_sampling 守卫跳过。
- 已有该破坏的组不重复加。pairs.json 追加、meta.json 的
  n_pairs 同步。

用法：
  py data/add_corruptions.py --samples data/samples
"""
import argparse
import importlib.util
import json
from pathlib import Path

from PIL import Image

NEW = ("segment_repeat", "half_cycle", "static_pose", "arc_break",
       "arc_jitter", "loop_stutter", "proportion_drift", "frame_swap",
       "identity_flicker", "torso_gap", "limb_recolor",
       "segment_bob", "appendage_streak")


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

    added = {name: 0 for name in NEW}
    total_before = total_after = 0
    for group in sorted(root.iterdir()):
        if not group.is_dir() or not (group / "pairs.json").exists():
            continue
        frames = [Image.open(p).convert("RGBA")
                  for p in frame_files(group / "frames")]
        pairs = json.loads((group / "pairs.json").read_text(encoding="utf-8"))
        total_before += len(pairs)
        have = {p["corruption"] for p in pairs}
        motion = m2.mean_motion(frames)
        for name in NEW:
            if name in have:
                continue
            if name in m2.MOTION_GATED and motion < m2.MOTION_THRESHOLD:
                continue
            bad = [m2.normalize(f) for f in m2.CORRUPTIONS[name](frames)]
            if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
                continue
            if m2.identical_after_sampling(frames, bad):
                continue
            bad_dir = group / "corrupted" / name
            bad_dir.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(bad):
                f.save(bad_dir / f"frame_{i}.png")
            pairs.append({"good": "frames", "bad": f"corrupted/{name}",
                          "corruption": name, "n_frames": len(frames)})
            added[name] += 1
        total_after += len(pairs)
        (group / "pairs.json").write_text(
            json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        meta_path = group / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["n_pairs"] = len(pairs)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(f"新增对：{added}")
    print(f"成对样本：{total_before} -> {total_after}")


if __name__ == "__main__":
    main()
