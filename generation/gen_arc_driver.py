#!/usr/bin/env python3
"""Jump-arc experiment driver (Colab): one strip per session chunk.

Env: ARC_ARM (B/C), ARC_TAG (G1..G4), ARC_SKELETON (base/amp),
ARC_IP_PEAK (float or ""), ARC_CN_PEAK (float or ""),
ARC_ONLY (e.g. B-jump-s0). Results -> /content/gen-arc-results.zip.
"""
import os, subprocess, sys, zipfile, glob, time

WORK = "/content/work"
ZIP = "/content/gen-arc-pack.zip"


def step(n, msg):
    print(f"\n=== STEP {n}: {msg} ===", flush=True)


def run(cmd, log=None, check=True):
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True)
    out = p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr else "")
    print(out[-6000:], flush=True)
    print(f"[took {time.time()-t0:.1f}s, exit {p.returncode}]", flush=True)
    if log:
        with open(os.path.join(WORK, log), "a") as f:
            f.write("\n$ " + " ".join(cmd) + "\n" + out + "\n")
    if check and p.returncode != 0:
        print(f"FAILED (exit {p.returncode}): {' '.join(cmd)}", flush=True)
        sys.exit(1)
    return p


step("0", "unzip pack and verify")
os.makedirs(WORK, exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    z.testzip()
    z.extractall(WORK)
for f in ["generation/gen_dual_arc.py", "data/pose_skeletons.py",
          "concept-scarf-fix.png"]:
    assert os.path.exists(os.path.join(WORK, f)), f"missing {f}"
print("pack ok", flush=True)

step("1", "gpu + install deps")
run([sys.executable, "-m", "pip", "install", "-q",
     "diffusers", "transformers", "accelerate"], log="arc.log")

step("2", "skeleton self-check")
run([sys.executable, "data/pose_skeletons.py", "skeletons"], log="arc.log")

step("3", "generate one arc strip")
cmd = [sys.executable, "generation/gen_dual_arc.py",
       "--reference", "concept-scarf-fix.png", "--out", "out",
       "--cn-scale", "1.1",
       "--arms", os.environ["ARC_ARM"],
       "--only", os.environ["ARC_ONLY"],
       "--skeleton", os.environ.get("ARC_SKELETON", "base"),
       "--tag", os.environ["ARC_TAG"]]
if os.environ.get("ARC_IP_PEAK"):
    cmd += ["--ip-peak-scale", os.environ["ARC_IP_PEAK"]]
if os.environ.get("ARC_CN_PEAK"):
    cmd += ["--cn-peak-scale", os.environ["ARC_CN_PEAK"]]
for _attempt in range(3):
    # Stream generation output to a file so an external watcher can
    # see live progress (driver's capture_output hid everything until
    # the subprocess ended, which made session deaths undiagnosable).
    with open(os.path.join(WORK, "arc-gen.log"), "a") as _lf:
        _lf.write(f"\n=== gen attempt {_attempt + 1} ===\n")
        _lf.flush()
        _p = subprocess.run(cmd, cwd=WORK, stdout=_lf,
                            stderr=subprocess.STDOUT, text=True)
    print(f"gen attempt {_attempt + 1} rc={_p.returncode}", flush=True)
    if _p.returncode == 0:
        break
    print(f"gen attempt {_attempt + 1} failed rc={_p.returncode}; "
          "retrying (saved frames are skipped)", flush=True)
else:
    print("FAILED: generation after 3 attempts", flush=True)
    sys.exit(1)

step("4", "verify + pack")
outs = sorted(glob.glob(os.path.join(WORK, "out/*.png")))
strips = [p for p in outs if "-f" not in os.path.basename(p)]
print(f"strips: {len(strips)}, total pngs: {len(outs)}", flush=True)
assert len(strips) == 1, f"expected 1 strip, got {len(strips)}"
with zipfile.ZipFile("/content/gen-arc-results.zip", "w",
                     zipfile.ZIP_DEFLATED) as z:
    for p in outs:
        z.write(p, os.path.join("out", os.path.basename(p)))
    z.write(os.path.join(WORK, "arc.log"), "arc.log")
    _gl = os.path.join(WORK, "arc-gen.log")
    if os.path.exists(_gl):
        z.write(_gl, "arc-gen.log")
print("DONE /content/gen-arc-results.zip", flush=True)
