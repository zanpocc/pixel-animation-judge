"""Batch-5 corpus builder: generated strips + blind tiers -> training pairs.

Why (round 5, 2026-12-17): rounds 3-4 trained only on synthetic
corruptions of clean sprites and did not transfer to generated
candidates. This builds pairwise training data from real generated
strips ranked by blind visual labels (written before measurements,
see results/batch5-blind-labels.md).

Pairs: same action, higher tier = good, lower tier = bad. The bad
strip's worst dimension (from the blind notes) is expressed through
an existing corruption label so the dim-ranking loss supervises the
right dimension.

Held-out strips (never trained on): B-walk-s2, B-jump-s2, C-walk-s1
-- written to the test root as single groups with meta only; the
round-5 test scores them and checks tier ordering.

Usage:
  python3 data/build_batch5_corpus.py <corpus_png_dir> <train_root> <test_root>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# Blind ordinal ranks within action (higher = better), from the
# blind notes: walk s3 ranks last despite good identity because f2
# contains two characters; C walks rank below B walks on identity
# drift. Jump s1 last (identity collapse), s3 above it (identity
# mostly held, arc missing).
RANKS = {
    "B-walk-s1": 7, "B-walk-s2": 6, "B-walk-s0": 5,
    "C-walk-s2": 4, "C-walk-s1": 3, "C-walk-s0": 2, "B-walk-s3": 1,
    "B-jump-s0": 4, "B-jump-s2": 3, "B-jump-s3": 2, "B-jump-s1": 1,
}
WORST_DIM = {
    "B-walk-s0": "consistency", "B-walk-s1": "consistency",
    "B-walk-s2": "consistency", "B-walk-s3": "consistency",
    "B-jump-s0": "physics", "B-jump-s1": "consistency",
    "B-jump-s2": "physics", "B-jump-s3": "physics",
    "C-walk-s0": "consistency", "C-walk-s1": "consistency",
    "C-walk-s2": "consistency",
}
LABELS = {k: (RANKS[k], WORST_DIM[k]) for k in RANKS}
HELD_OUT = {"B-walk-s2", "B-jump-s2", "C-walk-s1"}
DIM_TO_CORRUPTION = {
    "consistency": "scale_jitter",
    "physics": "arc_break",
    "style": "palette_shift",
    "readability": "segment_repeat",
    "loop": "loop_break",
}
FPS = {"walk": 10, "jump": 12}


def action_of(name: str) -> str:
    return name.split("-")[1]


def strip_bg(frame: Image.Image) -> Image.Image:
    """Border-median distance + largest connected component -> RGBA.

    frame_prep.strip_background only handles solid backgrounds with
    consistent corners; generated frames have gradients and scenery,
    so corpus frames are pre-stripped here and saved with alpha.
    """
    a = np.array(frame.convert("RGB")).astype(int)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    # 第八轮：边框颜色聚类洪泛。旧版只取边框中位色做距离阈值，
    # 多色调背景（平台/百叶/白板）与角色连成一片时最大连通域
    # 把背景一起保留。改为：边框颜色量化聚类，凡与任一簇中心
    # 接近且与边框连通的像素都算背景，再取最大剩余连通域。
    q = (border // 32) * 32 + 16
    centers, counts = np.unique(q, axis=0, return_counts=True)
    centers = centers[np.argsort(-counts)[:4]]
    dmin = np.min([np.abs(a - c).sum(axis=2) for c in centers], axis=0)
    bg_like = dmin <= 60
    lab, n = ndimage.label(bg_like)
    if n:
        border_labels = set(np.unique(np.concatenate(
            [lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        bg_mask = np.isin(lab, list(border_labels))
    else:
        bg_mask = bg_like
    m = ~bg_mask
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    rgba = np.dstack([np.array(frame.convert("RGB")),
                      (m * 255).astype(np.uint8)])
    rgba[~m, :3] = 0  # load_frames converts RGBA->RGB ignoring alpha;
    # transparent pixels must be black or backgrounds leak back in.
    return Image.fromarray(rgba, "RGBA")


def write_frames(strip: Path, out: Path) -> None:
    im = Image.open(strip).convert("RGB")
    w, h = im.size
    n = w // h
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        f = im.crop((i * h, 0, (i + 1) * h, h))
        strip_bg(f).save(out / f"frame_{i}.png")


def main() -> None:
    corpus_dir, train_root, test_root = map(Path, sys.argv[1:4])
    strips = {p.stem: p for p in corpus_dir.glob("*.png")}
    missing = set(LABELS) - set(strips)
    if missing:
        raise SystemExit(f"missing strips: {sorted(missing)}")

    # Held-out test groups: frames + meta only.
    for name in sorted(HELD_OUT):
        g = test_root / f"b5-{name}"
        write_frames(strips[name], g / "frames")
        (g / "meta.json").write_text(json.dumps(
            {"action": action_of(name), "fps": FPS[action_of(name)],
             "tier": LABELS[name][0], "source": "batch5"}), encoding="utf-8")

    # Train pairs grouped by good strip.
    names = [n for n in LABELS if n not in HELD_OUT]
    n_pairs = 0
    for good in sorted(names):
        g = train_root / f"b5-{good}"
        write_frames(strips[good], g / "frames")
        (g / "meta.json").write_text(json.dumps(
            {"action": action_of(good), "fps": FPS[action_of(good)],
             "source": "batch5"}), encoding="utf-8")
        pairs = []
        for bad in sorted(names):
            if action_of(bad) != action_of(good):
                continue
            if LABELS[bad][0] >= LABELS[good][0]:
                continue
            write_frames(strips[bad], g / f"bad-{bad}")
            pairs.append({"bad": f"bad-{bad}",
                          "corruption": DIM_TO_CORRUPTION[LABELS[bad][1]]})
        (g / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
        n_pairs += len(pairs)
        print(f"{good}: {len(pairs)} pairs")
    print(f"total corpus pairs: {n_pairs}; held out: {sorted(HELD_OUT)}")


if __name__ == "__main__":
    main()
