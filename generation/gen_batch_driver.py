#!/usr/bin/env python3
"""Batch-5 FULL driver (Colab): frame-test, then per-frame 24-strip batch.

Arms A/B/C x actions walk/jump x seeds 0-3, per-frame generation,
strips assembled on-VM. Results -> /content/gen-batch5-results.zip.
"""
import os, subprocess, sys, zipfile, glob, time

WORK = "/content/work"
ZIP = "/content/gen-smoke-pack.zip"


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
for f in ["generation/gen_dual_colab.py", "data/pose_skeletons.py",
          "concept-scarf-fix.png"]:
    assert os.path.exists(os.path.join(WORK, f)), f"missing {f}"
print("pack ok", flush=True)

step("1", "gpu + install deps")
run([sys.executable, "-m", "pip", "install", "-q",
     "diffusers", "transformers", "accelerate"], log="batch5.log")

step("2", "skeleton self-check")
run([sys.executable, "data/pose_skeletons.py", "skeletons"], log="batch5.log")

step("3", "frame-test (timing + OOM check)")
run([sys.executable, "generation/gen_dual_colab.py", "--frame-test",
     "--reference", "concept-scarf-fix.png", "--out", "out"], log="batch5.log")

step("4", "full batch: 3 arms x walk/jump x 4 seeds, per-frame")
run([sys.executable, "generation/gen_dual_colab.py",
     "--reference", "concept-scarf-fix.png", "--out", "out",
     "--cn-scale", "0.8"], log="batch5.log")

step("5", "verify + pack")
outs = sorted(glob.glob(os.path.join(WORK, "out/*.png")))
strips = [p for p in outs if "-f" not in os.path.basename(p)]
print(f"strips: {len(strips)}, total pngs: {len(outs)}", flush=True)
with zipfile.ZipFile("/content/gen-batch5-results.zip", "w",
                     zipfile.ZIP_DEFLATED) as z:
    for p in outs:
        z.write(p, os.path.join("out", os.path.basename(p)))
    z.write(os.path.join(WORK, "batch5.log"), "batch5.log")
print("DONE /content/gen-batch5-results.zip", flush=True)
