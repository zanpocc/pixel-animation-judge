"""Batch-5 dual-constraint generation driver (Colab T4, diffusers).

Arms: A = IP-Adapter reference only, B = reference + OpenPose ControlNet,
C = ControlNet only. Design + pre-registered criteria:
docs/generation-dual-constraint.md. Skeletons: data/pose_skeletons.py.

UNTESTED on GPU as of 2026-12-16. Run --smoke first (one B-arm jump strip,
ControlNet strength sweep) and eyeball view consistency before the full
24-strip batch.

Usage (Colab):
    pip install -q diffusers transformers accelerate
    python generation/gen_dual_colab.py --smoke \
        --reference concept-scarf-fix.png --out out/
    python generation/gen_dual_colab.py \
        --reference concept-scarf-fix.png --out out/ --cn-scale 0.8
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import pose_skeletons as ps  # noqa: E402

# CLIP truncates at 77 tokens: keep the whole prompt under that, action
# first so the motion description can never be cut off (observed
# truncation 2026-12-16 with the long character description first).
PREFIX = (
    "16-bit pixel art sprite, side view facing right, "
    "brown hair, blue jacket, dark blue pants, red scarf hanging down "
    "the chest, dark shoes, hard edges, plain solid black background, "
    "single character centered."
)
ACTIONS = {
    "walk": ("8-frame walk cycle loop: legs alternate stepping forward, "
             "arms swing opposite the legs, feet land on fixed spots "
             "without sliding, first and last frame connect seamlessly.", 8),
    "jump": ("6-frame jump: crouch to launch, airborne with knees tucked "
             "at the peak, land with a crouch.", 6),
}
NEGATIVE = ("front view, three-quarter view, blurry, gradient, "
            "different character, extra limbs, watermark, door, shutter, "
            "window, panels, scenery, room, wall, background objects")


def build_pipe(arm):
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
    from transformers import CLIPVisionModelWithProjection

    # IP-Adapter Plus SDXL (vit-h) needs the ViT-H image encoder at
    # models/image_encoder (1280-dim). sdxl_models/image_encoder is the
    # ViT-bigG encoder (1664-dim) for the non-Plus SDXL adapter and
    # crashes the Plus projection (verified by runtime error 2026-12-16:
    # mat1 514x1664 vs mat2 1280x1280).
    image_encoder = None
    if arm in ("A", "B"):
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter", subfolder="models/image_encoder",
            torch_dtype=torch.float16)

    cn = None
    if arm in ("B", "C"):
        cn = ControlNetModel.from_pretrained(
            "xinsir/controlnet-openpose-sdxl-1.0", torch_dtype=torch.float16)
    # Arm A has no ControlNet: StableDiffusionXLControlNetPipeline with
    # controlnet=None is not a supported construction, so use the plain
    # SDXL pipeline there.
    if arm == "A":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            image_encoder=image_encoder,
            torch_dtype=torch.float16, variant="fp16")
    else:
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=cn, image_encoder=image_encoder,
            torch_dtype=torch.float16, variant="fp16")
    # fp16-fix VAE: stock SDXL VAE upcasts to fp32 at decode and the
    # decode spike OOM-killed the process on T4 (exit -9, 2026-12-16).
    from diffusers import AutoencoderKL
    pipe.vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    # nerijs/pixel-art-xl ships only pixel-art-xl.safetensors (verified
    # via HF API 2026-12-16); the v1.1 filename exists only in mirrors
    # and would 404 here.
    pipe.load_lora_weights("nerijs/pixel-art-xl",
                           weight_name="pixel-art-xl.safetensors")
    pipe.fuse_lora(lora_scale=0.9)
    if arm in ("A", "B"):
        pipe.load_ip_adapter(
            "h94/IP-Adapter", subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors")
        pipe.set_ip_adapter_scale(0.7)
    # Do NOT call pipe.to("cuda") before enable_model_cpu_offload():
    # offload manages device placement itself and the two conflict.
    # Full dual-constraint stack is ~13.4G, tight on a 16G T4, so
    # model cpu offload is the safe route.
    # Model-level offload first (fast); sequential was only needed when
    # the fp32 VAE decode spiked RAM. With the fp16-fix VAE + tiling,
    # model offload fits T4 (smoke strip mode OOMed pre-fp16-VAE).
    pipe.enable_model_cpu_offload()
    # VAE tiling: full-strip fp32 decode OOM-killed the process on T4
    # (exit -9 after 28/28 steps, 2026-12-16).
    pipe.vae.enable_tiling()
    # NOTE: enable_attention_slicing() breaks IP-Adapter attention
    # processors on current diffusers (encoder_hidden_states arrives as
    # a tuple -> AttributeError, observed 2026-12-16). Do not re-add.
    return pipe


def gen_frame(pipe, arm, action, frame_idx, seed, reference, cn_scale):
    """One 256x256 frame from its single-frame skeleton (batch-5 fix:
    strip-mode generation produced scenery backgrounds + drifting
    cells; per-frame keeps every cell exact)."""
    import torch
    sentence, n = ACTIONS[action]
    prompt = f"{sentence} {PREFIX} frame {frame_idx + 1} of {n}."
    frames = ps.ACTIONS[action]()
    skeleton = ps.render_strip([frames[frame_idx]])
    kwargs = dict(
        prompt=prompt, negative_prompt=NEGATIVE,
        width=256, height=256, num_inference_steps=28,
        guidance_scale=7.0,
        generator=torch.Generator("cuda").manual_seed(seed * 100 + frame_idx),
    )
    if arm in ("B", "C"):
        kwargs["image"] = skeleton
        kwargs["controlnet_conditioning_scale"] = cn_scale
    if arm in ("A", "B"):
        embeds = pipe.prepare_ip_adapter_image_embeds(
            [reference], None, "cuda", 1, True)
        kwargs["ip_adapter_image_embeds"] = embeds
    return pipe(**kwargs).images[0]


def gen_strip(pipe, arm, action, seed, reference, cn_scale):
    import torch
    sentence, n = ACTIONS[action]
    prompt = (f"{sentence} {PREFIX} {n} frames in a "
              f"horizontal strip, equal-width cells.")
    frames = ps.ACTIONS[action]()
    skeleton = ps.render_strip(frames)
    kwargs = dict(
        prompt=prompt, negative_prompt=NEGATIVE,
        width=256 * n, height=256, num_inference_steps=28,
        guidance_scale=7.0,
        generator=torch.Generator("cuda").manual_seed(seed),
    )
    if arm in ("B", "C"):
        kwargs["image"] = skeleton
        kwargs["controlnet_conditioning_scale"] = cn_scale
    if arm in ("A", "B"):
        # Precompute embeds: passing ip_adapter_image=PIL hits a tuple
        # bug in current diffusers' IP-Adapter processors.
        embeds = pipe.prepare_ip_adapter_image_embeds(
            [reference], None, "cuda", 1, True)
        kwargs["ip_adapter_image_embeds"] = embeds
    return pipe(**kwargs).images[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="approved concept art PNG")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cn-scale", type=float, default=0.8)
    ap.add_argument("--smoke", action="store_true",
                    help="B-arm jump, 1 seed, cn-scale sweep 0.6/0.8/1.0")
    ap.add_argument("--frame-test", action="store_true",
                    help="one B-arm jump frame (timing/OOM check)")
    args = ap.parse_args()

    from PIL import Image
    reference = Image.open(args.reference).convert("RGB")
    os.makedirs(args.out, exist_ok=True)

    if args.frame_test:
        import time
        pipe = build_pipe("B")
        t0 = time.time()
        img = gen_frame(pipe, "B", "jump", 3, 0, reference, 0.8)
        img.save(os.path.join(args.out, "frame-test.png"))
        print(f"frame-test ok in {time.time() - t0:.1f}s", flush=True)
        return

    if args.smoke:
        import torch
        pipe = build_pipe("B")
        for scale in (0.6, 0.8, 1.0):
            img = gen_strip(pipe, "B", "jump", 0, reference, scale)
            p = os.path.join(args.out, f"smoke-B-jump-cn{scale}.png")
            img.save(p)
            print("wrote", p, flush=True)
            torch.cuda.empty_cache()
        return

    # Full batch: per-frame generation, strips assembled locally.
    from PIL import Image as PILImage
    for arm in ("A", "B", "C"):
        pipe = build_pipe(arm)
        for action in ACTIONS:
            _, n = ACTIONS[action]
            for seed in range(4):
                strip = PILImage.new("RGB", (256 * n, 256))
                for fi in range(n):
                    fr = gen_frame(pipe, arm, action, fi, seed,
                                   reference, args.cn_scale)
                    strip.paste(fr, (256 * fi, 0))
                    fr.save(os.path.join(
                        args.out, f"{arm}-{action}-s{seed}-f{fi}.png"))
                p = os.path.join(args.out, f"{arm}-{action}-s{seed}.png")
                strip.save(p)
                print("wrote", p, flush=True)
        del pipe


if __name__ == "__main__":
    main()
