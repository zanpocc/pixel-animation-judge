"""Round-10 rebuild: train on ALL 24 corpus strips (no corpus held-out).

Round-9 verdict (2026-12-18, raw-score criteria): 5 PASS / 4 PARTIAL /
2 FAIL. Ranking quality improved (walk12 rho 0.867->0.958, jump12
0.874->0.937, gpt-jump 6/6), but the held-out penalty persisted:
held-out strips averaged +1.17 ranks below their blind rank vs -0.39
for trained strips (round 8: +1.50 vs -0.50). Switchers prove the
mechanism: B-jump-s3 trained in r8 (gap -2, raw 4.51) collapsed when
held out in r9 (gap +3, raw 1.10) because the s3>s1 comparison was
never trained that round; B-walk-s2/B-jump-s2 recovered the moment
they entered training. The corpus is too small to spare strips:
rotation moves the penalty, it does not remove it.

Round 10 therefore trains on the full pairwise order of all 24
corpus strips plus all gpt candidates except jump-cand3, which stays
held out as the cross-domain test. Generalization is measured on
jump-cand3 and on the jump-arc pilot strips (G1-G4, generated
2026-12-18, blind-labeled before scoring, never trained).

Single variable vs round 9: training-set completeness. Everything
else (bg augmentation, seeds, lr 5e-4, two-stage 50+50, x3 corpus
upweight) is unchanged; warm start from round 9 stage-B best
(init_round9.pt = judge_partial-b.pt, epoch 45, acc 0.90).
"""
import json
import shutil
from pathlib import Path

R10 = Path("/home/hatch/workspace/pixel-hero/round10/dataset")
SAMPLES = R10 / "data" / "samples"
CORPUS_ALL = R10 / "data" / "corpus-all"
GENERATED = R10 / "data" / "generated"

HELD_OUT = {"jump-cand3"}  # cross-domain test; arc strips scored separately

DIM_TO_CORRUPTION = {"consistency": "scale_jitter", "physics": "arc_break",
                     "readability": "segment_repeat", "style": "palette_shift",
                     "loop": "loop_break"}

WALK_RANK = {"B-walk-s1": 12, "B-walk-s2": 11, "B-walk-s0": 10,
             "C-walk-s2": 9, "C-walk-s1": 8, "C-walk-s0": 7,
             "B-walk-s3": 6, "C-walk-s3": 5, "A-walk-s0": 4,
             "A-walk-s3": 3, "A-walk-s2": 2, "A-walk-s1": 1}
JUMP_RANK = {"B-jump-s0": 12, "C-jump-s2": 11, "B-jump-s2": 10,
             "C-jump-s0": 9, "B-jump-s3": 8, "C-jump-s3": 7,
             "B-jump-s1": 6, "C-jump-s1": 5, "A-jump-s1": 4,
             "A-jump-s0": 3, "A-jump-s2": 2, "A-jump-s3": 1}
RANKS = {**WALK_RANK, **JUMP_RANK}

# Worst dimension per strip (blind-label semantics, checked against
# round-9 rescoring: C-walk-s1's lowest dim is consistency 20.9, so
# its identity drift is labeled consistency, superseding the round-7
# readability relabel which rested on round-5 head calibration).
WORST_DIM = {
    "B-walk-s0": "consistency", "B-walk-s1": "consistency",
    "B-walk-s2": "consistency", "B-walk-s3": "consistency",
    "C-walk-s0": "consistency", "C-walk-s1": "consistency",
    "C-walk-s2": "consistency", "C-walk-s3": "readability",
    "A-walk-s0": "readability", "A-walk-s1": "readability",
    "A-walk-s2": "readability", "A-walk-s3": "readability",
    "B-jump-s0": "physics", "B-jump-s1": "consistency",
    "B-jump-s2": "physics", "B-jump-s3": "consistency",
    "C-jump-s0": "consistency", "C-jump-s1": "readability",
    "C-jump-s2": "consistency", "C-jump-s3": "consistency",
    "A-jump-s0": "readability", "A-jump-s1": "readability",
    "A-jump-s2": "readability", "A-jump-s3": "readability",
}
FPS = {"walk": 10, "jump": 12}
UPWEIGHT = 3


def copy_frames(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("frame_*.png")):
        shutil.copy(f, dst / f.name)


def load_pairs(g: Path) -> list:
    return json.loads((g / "pairs.json").read_text(encoding="utf-8"))


def save_pairs(g: Path, pairs: list) -> None:
    (g / "pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    meta_p = g / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["n_pairs"] = len(pairs)
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def ensure_group(name: str) -> Path:
    g = SAMPLES / f"b5-{name}"
    if not (g / "frames").exists():
        copy_frames(CORPUS_ALL / f"b5-{name}", g / "frames")
        action = name.split("-")[1]
        (g / "meta.json").write_text(json.dumps(
            {"action": action, "fps": FPS[action], "source": "batch5-r10"}),
            encoding="utf-8")
        save_pairs(g, [])
        print(f"created group b5-{name}")
    return g


def main() -> None:
    # 1) All 24 corpus groups present.
    for name in RANKS:
        ensure_group(name)

    # 2) Full pairwise order: every good vs every lower-ranked bad of
    #    the same action, topped up to UPWEIGHT pairs per bad.
    for good, grank in sorted(RANKS.items()):
        g = SAMPLES / f"b5-{good}"
        pairs = load_pairs(g)
        counts = {}
        for p in pairs:
            if p["bad"].startswith("bad-"):
                counts[p["bad"]] = counts.get(p["bad"], 0) + 1
        added = 0
        for bad, brank in sorted(RANKS.items()):
            if bad.split("-")[1] != good.split("-")[1] or brank >= grank:
                continue
            key = f"bad-{bad}"
            have = counts.get(key, 0)
            if have >= UPWEIGHT:
                continue
            copy_frames(CORPUS_ALL / f"b5-{bad}", g / key)
            p = {"bad": key,
                 "corruption": DIM_TO_CORRUPTION[WORST_DIM[bad]]}
            pairs.extend([dict(p) for _ in range(UPWEIGHT - have)])
            added += UPWEIGHT - have
        if added:
            save_pairs(g, pairs)
            print(f"b5-{good}: +{added} corpus pairs (now {len(pairs)})")

    # 3) gpt walk-cand3 back in: cand3 > cand2 (view deviation is a
    #    moderate defect) and cand3 > cand1, x3 each.
    g = SAMPLES / "gpt-walk-cand3"
    if not (g / "frames").exists():
        copy_frames(GENERATED / "walk-cand3", g / "frames")
        (g / "meta.json").write_text(json.dumps(
            {"action": "walk", "fps": 10, "source": "gpt-candidate"}),
            encoding="utf-8")
        save_pairs(g, [])
    pairs = load_pairs(g)
    counts = {}
    for p in pairs:
        counts[p["bad"]] = counts.get(p["bad"], 0) + 1
    for bad in ("walk-cand2", "walk-cand1"):
        key = f"bad-{bad}"
        have = counts.get(key, 0)
        if have < UPWEIGHT:
            copy_frames(GENERATED / bad, g / key)
            p = {"bad": key, "corruption": "segment_repeat"}
            pairs.extend([dict(p) for _ in range(UPWEIGHT - have)])
    save_pairs(g, pairs)
    print(f"gpt-walk-cand3: {len(pairs)} pairs")

    # 4) Leakage audit: jump-cand3 must not appear as group or bad.
    problems = []
    for g in sorted(SAMPLES.iterdir()):
        if not g.is_dir():
            continue
        name = g.name[3:] if g.name.startswith("b5-") else \
            g.name[4:] if g.name.startswith("gpt-") else None
        if name in HELD_OUT:
            problems.append(f"held-out group present: {g.name}")
        if (g / "pairs.json").exists():
            for p in load_pairs(g):
                bad = p["bad"]
                if bad.startswith("bad-") and bad[4:] in HELD_OUT:
                    problems.append(f"{g.name}: pair references {bad}")
        for d in g.iterdir():
            if d.is_dir() and d.name.startswith("bad-") and \
                    d.name[4:] in HELD_OUT:
                problems.append(f"{g.name}: bad dir {d.name}")
    # 5) Completeness: all 24 corpus groups + full pair matrix.
    for name in RANKS:
        g = SAMPLES / f"b5-{name}"
        if not (g / "frames").exists():
            problems.append(f"missing corpus group b5-{name}")
    if problems:
        raise SystemExit("AUDIT FAIL:\n" + "\n".join(problems))
    total = sum(len(load_pairs(g)) for g in SAMPLES.iterdir()
                if (g / "pairs.json").exists())
    corpus_pairs = 0
    for name in RANKS:
        corpus_pairs += sum(1 for p in load_pairs(SAMPLES / f"b5-{name}")
                            if p["bad"].startswith("bad-"))
    expected = UPWEIGHT * (66 + 66)  # C(12,2) per action
    print(f"leakage audit PASS; held out: {sorted(HELD_OUT)}")
    print(f"corpus pairs: {corpus_pairs} (expected {expected})")
    print(f"pairs before add_corruptions: {total}")


if __name__ == "__main__":
    main()
