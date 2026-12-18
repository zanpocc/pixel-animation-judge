"""Round-10 preflight audit (paired-sequence training preflight skill).

Checks, in one pass, before the pack is zipped:
1. Counts: groups / pairs / candidates / corpus.
2. Leakage: jump-cand3 absent as group or bad reference.
3. Every corruption name in pairs.json maps in CORRUPTION_TO_DIM
   (judge_model.py) — a missing name would KeyError on Colab.
4. Every bad dir exists with >=2 frames; every group frames >=2;
   meta.json action present.
5. identical_after_sampling recount: no pair whose sampled bad
   sequence is pixel-identical to its good sequence (trainer uses
   linspace indices to 16 frames; m2-dataset guard replicated).
6. Transparent-pixel RGB hygiene on the 7 new groups' frames
   (load_frames ignores alpha; hidden RGB shifts statistics).
7. Frame-stat gap between new groups and the rest of the corpus.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R10 = Path("/home/hatch/workspace/pixel-hero/round10/dataset")
SAMPLES = R10 / "data" / "samples"
NEW_GROUPS = ["b5-B-jump-s3", "b5-B-walk-s0", "b5-C-jump-s2", "b5-A-walk-s3",
              "b5-A-jump-s2", "b5-C-walk-s1", "gpt-walk-cand3"]


def frame_files(folder: Path):
    return sorted(folder.glob("frame_*.png"),
                  key=lambda p: int(p.stem.split("_")[1]))


def sampled_indices(n: int, max_frames: int = 16):
    if n <= max_frames:
        return list(range(n))
    return [int(x) for x in np.linspace(0, n - 1, max_frames, dtype=np.float32)]


def load_seq(folder: Path):
    return [np.asarray(Image.open(p).convert("RGBA")) for p in frame_files(folder)]


def seqs_identical(good, bad) -> bool:
    gi = sampled_indices(len(good))
    bi = sampled_indices(len(bad))
    if len(gi) != len(bi):
        return False
    return all(np.array_equal(good[a], bad[b]) for a, b in zip(gi, bi))


def main():
    problems = []
    groups = sorted(d for d in SAMPLES.iterdir() if d.is_dir())
    total_pairs = 0
    corruptions = set()
    identical = []
    checked_pairs = 0
    seq_cache = {}

    def seq(folder: Path):
        key = str(folder)
        if key not in seq_cache:
            seq_cache[key] = load_seq(folder)
        return seq_cache[key]

    for g in groups:
        pj = g / "pairs.json"
        if not pj.exists():
            continue
        meta_p = g / "meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if "action" not in meta:
                problems.append(f"{g.name}: meta.json lacks action")
        else:
            problems.append(f"{g.name}: no meta.json")
        good_frames = frame_files(g / "frames")
        if len(good_frames) < 2:
            problems.append(f"{g.name}: only {len(good_frames)} good frames")
            continue
        pairs = json.loads(pj.read_text(encoding="utf-8"))
        total_pairs += len(pairs)
        good_seq = seq(g / "frames")
        for p in pairs:
            corruptions.add(p["corruption"])
            bad_dir = g / p["bad"]
            if not bad_dir.exists():
                problems.append(f"{g.name}: missing bad dir {p['bad']}")
                continue
            if len(frame_files(bad_dir)) < 2:
                problems.append(f"{g.name}/{p['bad']}: <2 frames")
                continue
            checked_pairs += 1
            if seqs_identical(good_seq, seq(bad_dir)):
                identical.append(f"{g.name} -> {p['bad']} ({p['corruption']})")

    # CORRUPTION_TO_DIM completeness (parse judge_model.py without torch)
    jm = (R10 / "training" / "judge_model.py").read_text(encoding="utf-8")
    m = re.search(r"CORRUPTION_TO_DIM\s*=\s*\{([^}]+)\}", jm)
    dim_map = dict(re.findall(r'"(\w+)":\s*"(\w+)"', m.group(1))) if m else {}
    missing = corruptions - set(dim_map)
    if missing:
        problems.append(f"corruptions missing from CORRUPTION_TO_DIM: {missing}")

    # Leakage
    for g in groups:
        if g.name == "gpt-jump-cand3":
            problems.append("held-out group gpt-jump-cand3 present")
        for d in g.iterdir():
            if d.name == "bad-jump-cand3":
                problems.append(f"{g.name}: bad-jump-cand3 dir present")

    # Transparent-RGB hygiene on new groups
    dirty = 0
    total_new_frames = 0
    for name in NEW_GROUPS:
        for p in frame_files(SAMPLES / name / "frames"):
            total_new_frames += 1
            arr = np.asarray(Image.open(p).convert("RGBA"))
            transparent = arr[..., 3] == 0
            if transparent.any() and arr[..., :3][transparent].any():
                dirty += 1

    # Frame-stat gap: new corpus groups vs existing corpus groups
    def stats(names):
        means = []
        for n in names:
            for p in frame_files(SAMPLES / n / "frames"):
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
                means.append(arr.mean())
        return float(np.mean(means)), float(np.std(means))
    new_corpus = [n for n in NEW_GROUPS if n.startswith("b5-")]
    old_corpus = [g.name for g in groups
                  if g.name.startswith("b5-") and g.name not in NEW_GROUPS]
    nm, ns = stats(new_corpus)
    om, os_ = stats(old_corpus)

    cands = sorted(d.name for d in (R10 / "data" / "generated").iterdir() if d.is_dir())
    corpus = sorted(d.name for d in (R10 / "data" / "corpus-all").iterdir() if d.is_dir())

    print(f"groups={len(groups)} pairs={total_pairs} candidates={len(cands)} corpus={len(corpus)}")
    print(f"corruptions used: {sorted(corruptions)}")
    print(f"pairs checked for identical_after_sampling: {checked_pairs}; identical: {len(identical)}")
    for x in identical[:10]:
        print(f"  IDENTICAL: {x}")
    print(f"new-group frames with nonzero RGB under transparency: {dirty}/{total_new_frames}")
    print(f"frame mean (new corpus {nm:.1f}±{ns:.1f} vs old corpus {om:.1f}±{os_:.1f})")
    if identical:
        problems.append(f"{len(identical)} pairs identical after sampling")
    if dirty:
        problems.append(f"{dirty} new-group frames have hidden RGB under transparency")
    if total_pairs != 1767:
        problems.append(f"pair count {total_pairs} != expected 1767")
    if problems:
        print("\nAUDIT FAIL:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("\nAUDIT PASS")


if __name__ == "__main__":
    main()
