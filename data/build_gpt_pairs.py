"""Round-6: gpt-image candidates as labeled training pairs.

Why: round 5's judge keys on the SDXL rendering domain (gpt jump
candidates with real arcs scored 8-14 while corpus jumps without
airborne frames scored 94). The 8 gpt candidates carry blind ranks
(walk cand3>cand2>cand1; jump cand4>=cand3>cand2>cand1; idle good),
so they enter training as pairs. Held out for cross-domain test:
walk-cand2 and jump-cand3 (never trained on).

Idle has a single candidate, so its pairs come from corruptions of
itself (scale_jitter / foot_slide / loop_break), teaching "idle
good > idle corrupted" inside the gpt domain.

Usage:
  python3 data/build_gpt_pairs.py <generated_dir> <train_root> <test_root>
"""
import json
import shutil
import sys
from pathlib import Path

# Blind ranks (higher = better) and worst dimension per candidate.
WALK = {"walk-cand3": (3, "consistency"), "walk-cand2": (2, "consistency"),
        "walk-cand1": (1, "readability")}      # cand1: frozen middle
JUMP = {"jump-cand4": (4, "consistency"),      # view drift f4-5
        "jump-cand3": (3, "consistency"),      # proportions drift
        "jump-cand2": (2, "consistency"),
        "jump-cand1": (1, "physics")}          # upright mid-air
HELD_OUT = {"walk-cand2", "jump-cand3"}
DIM_TO_CORRUPTION = {"consistency": "scale_jitter", "physics": "arc_break",
                     "readability": "segment_repeat", "style": "palette_shift",
                     "loop": "loop_break"}
FPS = {"walk": 10, "jump": 12, "idle": 8}


def copy_frames(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("frame_*.png")):
        shutil.copy(p, dst / p.name)


def build_action(gen: Path, train_root: Path, test_root: Path,
                 action: str, labels: dict) -> int:
    for name in labels:
        if name in HELD_OUT:
            g = test_root / f"gpt-{name}"
            copy_frames(gen / name, g / "frames")
            (g / "meta.json").write_text(json.dumps(
                {"action": action, "fps": FPS[action], "rank": labels[name][0],
                 "source": "gpt-candidate"}), encoding="utf-8")
    n_pairs = 0
    train_names = [n for n in labels if n not in HELD_OUT]
    for good in train_names:
        g = train_root / f"gpt-{good}"
        copy_frames(gen / good, g / "frames")
        (g / "meta.json").write_text(json.dumps(
            {"action": action, "fps": FPS[action], "source": "gpt-candidate"}),
            encoding="utf-8")
        pairs = []
        for bad in train_names:
            if labels[bad][0] >= labels[good][0]:
                continue
            copy_frames(gen / bad, g / f"bad-{bad}")
            pairs.append({"bad": f"bad-{bad}",
                          "corruption": DIM_TO_CORRUPTION[labels[bad][1]]})
        (g / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
        n_pairs += len(pairs)
    return n_pairs


def build_idle(gen: Path, train_root: Path) -> int:
    """idle-cand1 vs its own corruptions (m2-dataset corruption fns)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "m2", Path(__file__).parent / "m2-dataset.py")
    m2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m2)
    from PIL import Image
    src = gen / "idle-cand1"
    files = sorted(src.glob("frame_*.png"),
                   key=lambda p: int(p.stem.split("_")[1]))
    frames = [m2.normalize(Image.open(p)) for p in files]
    g = train_root / "gpt-idle-cand1"
    copy_frames(src, g / "frames")
    (g / "meta.json").write_text(json.dumps(
        {"action": "idle", "fps": FPS["idle"], "source": "gpt-candidate"}),
        encoding="utf-8")
    pairs = []
    for name in ("scale_jitter", "foot_slide", "loop_break"):
        bad = m2.CORRUPTIONS[name](frames)
        if m2.identical_after_sampling(frames, bad):
            print(f"idle {name}: identical after sampling, skipped")
            continue
        d = g / f"bad-{name}"
        d.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(bad):
            f.save(d / f"frame_{i}.png")
        pairs.append({"bad": f"bad-{name}", "corruption": name})
    (g / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    return len(pairs)


def main() -> None:
    gen, train_root, test_root = map(Path, sys.argv[1:4])
    n = build_action(gen, train_root, test_root, "walk", WALK)
    n += build_action(gen, train_root, test_root, "jump", JUMP)
    n += build_idle(gen, train_root)
    print(f"gpt pairs: {n}; held out: {sorted(HELD_OUT)}")


if __name__ == "__main__":
    main()
