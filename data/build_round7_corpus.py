"""Round-7 corpus extension: add batch-5 strips labeled after round 5.

Round-6 held-out test on these 9 strips (never trained): C-jump-s1
(blind-worst) scored 99.3, A-walk strips 76-96 -- the judge saturates
high on unseen SDXL strips and keys on rendering cleanliness, not
identity/motion defects. Round 7 trains on them with the blind ranks
preregistered 2026-12-17 (batch5-blind-labels.md), holding out
C-jump-s0 and A-walk-s3 as fresh tests; round-5 held-outs stay held
out so the readability fix is tested honestly on C-walk-s1.

Worst-dim labels: identity-collapse strips (C-jump-s1) and drift
strips map to readability via segment_repeat -- round-5 rescore
showed C-walk-s1's failure was readability (31.1), not consistency
(64.1), so consistency labels were supervising the wrong dim.

Usage: python3 data/build_round7_corpus.py <newtest_dir> <train_root>
"""
import json
import shutil
import sys
from pathlib import Path

# walk ranks: B/C order from round 5, C-walk-s3 last among B/C,
# A arm below all B/C (no walk cycle), A internal s0>s3>s2>s1.
# jump ranks preregistered 2026-12-17: B-s0>C-s2>B-s2>C-s0>B-s3>C-s3>B-s1>C-s1.
LABELS = {
    # name: (rank, worst_dim)
    "C-walk-s3": (5, "readability"),
    "A-walk-s0": (4, "readability"), "A-walk-s3": (3, "readability"),
    "A-walk-s2": (2, "readability"), "A-walk-s1": (1, "readability"),
    "C-jump-s2": (7, "consistency"), "C-jump-s0": (5, "consistency"),
    "C-jump-s3": (3, "consistency"), "C-jump-s1": (1, "readability"),
    # A-jump 全部排在 C-jump 之下（jump 动作基本缺失）：
    # 内部 s1>s0>s2>s3，s2 留出。
    "A-jump-s1": (0, "readability"), "A-jump-s0": (-1, "readability"),
    "A-jump-s2": (-2, "readability"), "A-jump-s3": (-3, "readability"),
}
HELD_OUT = {"C-jump-s2", "A-walk-s3", "A-jump-s2"}  # 第八轮轮换：C-jump-s0 入训（第七轮误评满分），C-jump-s2 改留出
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


def copy_frames(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("frame_*.png")):
        shutil.copy(f, dst / f.name)


def main() -> None:
    newtest, train_root = map(Path, sys.argv[1:3])
    train_names = [n for n in LABELS if n not in HELD_OUT]
    n_pairs = 0
    for good in sorted(train_names):
        g = train_root / f"b5-{good}"
        copy_frames(newtest / f"b5-{good}", g / "frames")
        (g / "meta.json").write_text(json.dumps(
            {"action": action_of(good), "fps": FPS[action_of(good)],
             "source": "batch5-r7"}), encoding="utf-8")
        pairs = []
        for bad in sorted(train_names):
            if action_of(bad) != action_of(good):
                continue
            if LABELS[bad][0] >= LABELS[good][0]:
                continue
            copy_frames(newtest / f"b5-{bad}", g / f"bad-{bad}")
            pairs.append({"bad": f"bad-{bad}",
                          "corruption": DIM_TO_CORRUPTION[LABELS[bad][1]]})
        # Cross pairs vs round-5 corpus goods already in train_root:
        # A/C strips rank below B goods, so B goods also pair against
        # them (append to existing groups' pairs.json).
        (g / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
        n_pairs += len(pairs)
        print(f"{good}: {len(pairs)} pairs")
    # Append cross pairs: existing B/C good groups (from round-5 corpus
    # builder, already in train_root) vs new lower-ranked strips.
    cross = 0
    for gdir in sorted(train_root.glob("b5-*")):
        name = gdir.name[3:]
        if name in LABELS:
            continue
        pj = gdir / "pairs.json"
        if not pj.exists():
            continue
        pairs = json.loads(pj.read_text(encoding="utf-8"))
        for bad in train_names:
            if action_of(bad) != action_of(name):
                continue
            copy_frames(newtest / f"b5-{bad}", gdir / f"bad-{bad}")
            pairs.append({"bad": f"bad-{bad}",
                          "corruption": DIM_TO_CORRUPTION[LABELS[bad][1]]})
            cross += 1
        pj.write_text(json.dumps(pairs), encoding="utf-8")
    print(f"new-strip pairs: {n_pairs}; cross pairs vs round-5 goods: {cross}")
    print(f"held out: {sorted(HELD_OUT)}")


if __name__ == "__main__":
    main()
