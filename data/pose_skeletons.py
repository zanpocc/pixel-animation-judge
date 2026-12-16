"""Hand-authored pose skeletons for pixel-hero generation (dual constraint).

Why hand-authored: pose estimators cannot read pixel-art sprites.
Measured 2026-12-16 (MediaPipe Pose, this repo's frames): nearest-neighbor
upscale 0/55 detections; bilinear+blur + heavy model + thr 0.1 only 10/64
sporadic. A skeleton sequence needs every frame, so extraction is out;
authoring keyframes from walk-cycle biomechanics is deterministic and
matches the character spec exactly.

Grounding numbers (measured 2026-12-16 on training groups, 128-space):
- standing height 110-123 (Benchmoth ranger/knight/alien) -> author 116
- body bob (top-y range): ranger 6, alien 6, knight 2 -> author +-3
- jump feet arc from jump-cand4: feet y 127,127,123,98,122,125
  -> peak offset -29 at frame 4

Output: OpenPose COCO-18 skeleton strips (black bg) sized to the
generation spec in docs/generation-local-setup.md: 256px cells,
idle 1024x256, walk 2048x256, jump 1536x256. Feed as the ControlNet
OpenPose image alongside the reference image (IP-Adapter).

Coordinates below are in 128-space, character faces right, center x=64,
standing ankle y=118, feet baseline ~124-127. Renderer scales to cell.
"""

# COCO-18 keypoint indices
NOSE, NECK = 0, 1
RSHO, RELB, RWRI = 2, 3, 4
LSHO, LELB, LWRI = 5, 6, 7
RHIP, RKNE, RANK = 8, 9, 10
LHIP, LKNE, LANK = 11, 12, 13
REYE, LEYE, REAR, LEAR = 14, 15, 16, 17

LIMBS = [
    (NECK, RSHO), (NECK, LSHO), (RSHO, RELB), (RELB, RWRI),
    (LSHO, LELB), (LELB, LWRI), (NECK, RHIP), (RHIP, RKNE),
    (RKNE, RANK), (NECK, LHIP), (LHIP, LKNE), (LKNE, LANK),
    (NECK, NOSE), (NOSE, REYE), (REYE, REAR), (NOSE, LEYE), (LEYE, LEAR),
]

# OpenPose limb colors (COCO)
LIMB_COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170),
]

CX = 64          # body center x in 128-space
ANKLE_Y = 118    # standing ankle height


def base_pose():
    """Neutral standing pose (dict idx -> (x, y))."""
    return {
        NOSE: (70, 26), NECK: (62, 44),
        RSHO: (64, 50), RELB: (66, 66), RWRI: (64, 82),
        LSHO: (58, 50), LELB: (57, 66), LWRI: (57, 82),
        RHIP: (64, 76), RKNE: (66, 96), RANK: (66, ANKLE_Y),
        LHIP: (58, 76), LKNE: (58, 96), LANK: (58, ANKLE_Y),
        REYE: (68, 24), LEYE: (64, 24), REAR: (60, 25), LEAR: (57, 25),
    }


def _shift(pose, idxs, dx=0, dy=0):
    for i in idxs:
        x, y = pose[i]
        pose[i] = (x + dx, y + dy)


UPPER = [NOSE, NECK, RSHO, RELB, RWRI, LSHO, LELB, LWRI, REYE, LEYE, REAR, LEAR]
HIPS = [RHIP, LHIP]


def _leg(pose, side, ankle_dx, ankle_y, knee_dx, knee_y):
    hip = RHIP if side == "R" else LHIP
    kne = RKNE if side == "R" else LKNE
    ank = RANK if side == "R" else LANK
    hx, _ = pose[hip]
    pose[kne] = (hx + knee_dx, knee_y)
    pose[ank] = (hx + ankle_dx, ankle_y)


def _arm(pose, side, wrist_dx, wrist_y, elbow_dx=None, elbow_y=66):
    sho = RSHO if side == "R" else LSHO
    elb = RELB if side == "R" else LELB
    wri = RWRI if side == "R" else LWRI
    sx, _ = pose[sho]
    pose[wri] = (sx + wrist_dx, wrist_y)
    if elbow_dx is None:
        elbow_dx = wrist_dx * 0.55 + 2
    pose[elb] = (sx + elbow_dx, elbow_y)


def walk_cycle():
    """8 frames: Contact/Down/Passing/Up x2 (R support, then L support).

    Arms swing opposite the same-side leg. Bob: Down lowest (+3),
    Up highest (-2), per measured top-y ranges.
    """
    frames = []
    # (support leg params, swing leg params, bob, support-arm wrist dx, swing-arm wrist dx, wrist y)
    # Arm swing amplitude raised after overlay check vs walk-cand3
    # (2026-12-16): cand3's forward arm reaches near-horizontal, so
    # contact/up wrists go to +-18 and rise to y=78.
    phases = [
        # Contact R: R fwd heel-strike, L back toe-off
        (("R", 26, ANKLE_Y, 16, 97), ("L", -24, ANKLE_Y - 6, -14, 95), 1, -18, 18, 78),
        # Down R: R under body, L trailing
        (("R", -2, ANKLE_Y, 2, 97), ("L", -20, ANKLE_Y - 4, -12, 96), 3, -8, 8, 82),
        # Passing R: R support behind, L swings through, foot lifted
        (("R", -8, ANKLE_Y, -3, 96), ("L", 2, ANKLE_Y - 8, 8, 94), 1, 2, -2, 82),
        # Up R: R pushes off heel-raised, L reaches fwd
        (("R", -16, ANKLE_Y - 4, -8, 95), ("L", 18, ANKLE_Y - 6, 12, 95), -2, 14, -14, 78),
    ]
    for sup, swi, bob, arm_sup, arm_swi, wrist_y in phases:
        p = base_pose()
        _shift(p, UPPER + HIPS, dy=bob)
        _leg(p, *sup)
        _leg(p, *swi)
        _arm(p, sup[0], arm_sup, wrist_y + bob)
        _arm(p, swi[0], arm_swi, wrist_y + bob)
        frames.append(p)
    # Mirror: swap R/L roles for frames 5-8
    swap = {RSHO: LSHO, LSHO: RSHO, RELB: LELB, LELB: RELB, RWRI: LWRI, LWRI: RWRI,
            RHIP: LHIP, LHIP: RHIP, RKNE: LKNE, LKNE: RKNE, RANK: LANK, LANK: RANK,
            REYE: LEYE, LEYE: REYE, REAR: LEAR, LEAR: REAR}
    for p in list(frames):
        q = {}
        for i, xy in p.items():
            q[swap.get(i, i)] = xy
        # far/near x-offsets: shift swapped limbs 2px back so they read as far side
        for i in (LSHO, LELB, LWRI, LHIP, LKNE, LANK):
            q[i] = (q[i][0] - 2, q[i][1])
        frames.append(q)
    return frames


def jump_cycle():
    """6 frames: stand, crouch, takeoff, peak (tucked), descent, land.

    Feet arc anchored to jump-cand4 measurements (peak -29 @ frame 4).
    """
    frames = []

    p = base_pose()  # 1 stand
    frames.append(p)

    p = base_pose()  # 2 crouch
    _shift(p, UPPER + HIPS, dy=14)
    _shift(p, [NOSE, NECK, REYE, LEYE, REAR, LEAR], dx=4)
    _leg(p, "R", 2, ANKLE_Y, 12, 100)
    _leg(p, "L", -4, ANKLE_Y, 8, 100)
    _arm(p, "R", -16, 92, elbow_y=78)
    _arm(p, "L", -18, 92, elbow_y=78)
    frames.append(p)

    p = base_pose()  # 3 takeoff extension, toes pointed
    _shift(p, UPPER + HIPS, dy=-6)
    _leg(p, "R", -2, ANKLE_Y + 4, 0, 100)
    _leg(p, "L", -6, ANKLE_Y + 4, -4, 100)
    _arm(p, "R", 12, 34, elbow_dx=10, elbow_y=44)
    _arm(p, "L", 8, 36, elbow_dx=6, elbow_y=46)
    frames.append(p)

    p = base_pose()  # 4 peak, knees tucked (feet lift 23 @ ankle)
    # body dy was -27, which put NOSE at y=-1 and eyes at y=-3: head
    # keypoints clipped off the top of the cell (seen in rendered
    # strip 2026-12-16). dy=-21 keeps the head on-canvas; ankles
    # unchanged so the feet arc is identical, knees raised to match.
    _shift(p, UPPER + HIPS, dy=-21)
    _leg(p, "R", 2, ANKLE_Y - 23, 14, 82)
    _leg(p, "L", -3, ANKLE_Y - 21, 10, 84)
    _arm(p, "R", 16, 58, elbow_y=48)
    _arm(p, "L", -10, 58, elbow_y=48)
    frames.append(p)

    p = base_pose()  # 5 descent, legs extending
    _shift(p, UPPER + HIPS, dy=-6)
    _leg(p, "R", 4, ANKLE_Y - 2, 6, 98)
    _leg(p, "L", -2, ANKLE_Y - 2, 2, 98)
    _arm(p, "R", 14, 76, elbow_y=64)
    _arm(p, "L", 10, 76, elbow_y=64)
    frames.append(p)

    p = base_pose()  # 6 land crouch (shallower than frame 2)
    _shift(p, UPPER + HIPS, dy=11)
    _shift(p, [NOSE, NECK, REYE, LEYE, REAR, LEAR], dx=3)
    _leg(p, "R", 3, ANKLE_Y, 11, 100)
    _leg(p, "L", -3, ANKLE_Y, 7, 100)
    _arm(p, "R", 16, 84, elbow_y=72)
    _arm(p, "L", 12, 84, elbow_y=72)
    frames.append(p)

    return frames


def idle_cycle():
    """4 frames: feet planted, breathing bob 0/+1/+2/+1, arm sway +-2.

    Frame 3 is the blink frame per character spec; skeletons cannot
    express blinking, so the blink stays prompt-driven.
    """
    frames = []
    for bob, sway in [(0, 0), (1, 1), (2, 2), (1, 1)]:
        p = base_pose()
        _shift(p, UPPER + HIPS, dy=bob)
        _leg(p, "R", 2, ANKLE_Y, 2, 96 + bob // 2)
        _leg(p, "L", -2, ANKLE_Y, -2, 96 + bob // 2)
        _arm(p, "R", sway, 82 + bob)
        _arm(p, "L", -sway, 82 + bob)
        frames.append(p)
    return frames


ACTIONS = {"idle": idle_cycle, "walk": walk_cycle, "jump": jump_cycle}
LOOPING = {"idle", "walk"}


def render_strip(frames, cell=256):
    """Render frames side by side as an OpenPose skeleton strip."""
    from PIL import Image, ImageDraw
    s = cell / 128.0
    img = Image.new("RGB", (cell * len(frames), cell), (0, 0, 0))
    d = ImageDraw.Draw(img)
    lw = max(2, int(cell / 32))
    jr = max(2, int(cell / 42))
    for fi, pose in enumerate(frames):
        ox = fi * cell
        def pt(i):
            x, y = pose[i]
            return (ox + x * s, y * s)
        for li, (a, b) in enumerate(LIMBS):
            d.line([pt(a), pt(b)], fill=LIMB_COLORS[li % len(LIMB_COLORS)], width=lw)
        for i in range(18):
            x, y = pt(i)
            d.ellipse([x - jr, y - jr, x + jr, y + jr], fill=LIMB_COLORS[i % len(LIMB_COLORS)])
    return img


def self_check():
    ok = True
    for name, fn in ACTIONS.items():
        frames = fn()
        print(f"\n{name}: {len(frames)} frames")
        rank = [f[RANK][0] - f[RHIP][0] for f in frames]
        lank = [f[LANK][0] - f[LHIP][0] for f in frames]
        feet = [max(f[RANK][1], f[LANK][1]) for f in frames]
        stride = [abs(f[RANK][0] - f[LANK][0]) for f in frames]
        print("  R ankle dx:", rank)
        print("  L ankle dx:", lank)
        print("  stride |dx|:", stride)
        print("  lowest ankle y:", feet)
        # contact frames must touch baseline
        if name == "walk":
            for i in (0, 4):
                if feet[i] != ANKLE_Y:
                    print(f"  FAIL frame {i+1} contact ankle y={feet[i]} != {ANKLE_Y}"); ok = False
            if not (stride[0] > stride[2] and stride[4] > stride[6]):
                print("  FAIL stride peaks not at contact frames"); ok = False
        if name in LOOPING:
            for label, seq in (("R", rank), ("L", lank)):
                wrap = abs(seq[0] - seq[-1])
                steps = [abs(seq[i + 1] - seq[i]) for i in range(len(seq) - 1)]
                print(f"  {label} ankle wrap delta={wrap}, max step={max(steps)}")
                if wrap > max(steps) + 6:
                    print(f"  FAIL {label} loop wrap jump too large"); ok = False
        if name == "jump":
            peak = min(range(len(feet)), key=lambda i: feet[i])
            print(f"  peak frame={peak+1}, peak lift={ANKLE_Y - feet[peak]}px")
            if peak != 3:
                print("  FAIL jump peak not at frame 4"); ok = False
    print("\nSELF-CHECK:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    if not self_check():
        sys.exit(1)
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    import os
    os.makedirs(outdir, exist_ok=True)
    for name, fn in ACTIONS.items():
        img = render_strip(fn())
        path = os.path.join(outdir, f"skeleton-{name}.png")
        img.save(path)
        print(f"wrote {path} {img.size}")
