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
    "brown hair, blue jacket, red scarf hanging on the chest, "
    "plain white background, single character centered."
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
    # Offload is enabled later by finalize_pipe() (lean model offload:
    # text encoders dropped after prompt encoding, which is what makes
    # model offload fit the T4 VM's RAM; plain model offload OOM-killed
    # x4 and sequential offload costs 17s/step at 512px).
    pipe.vae.enable_tiling()
    # NOTE: enable_attention_slicing() breaks IP-Adapter attention
    # processors on current diffusers (encoder_hidden_states arrives as
    # a tuple -> AttributeError, observed 2026-12-16). Do not re-add.
    return pipe


DECODE_SNIPPET = """
import sys, torch
from diffusers import AutoencoderKL
from PIL import Image
import numpy as np
lat = torch.load(sys.argv[1])
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix",
                                    torch_dtype=torch.float32)
lat = lat.to(torch.float32) / vae.config.scaling_factor
with torch.no_grad():
    img = vae.decode(lat).sample
img = (img / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
Image.fromarray((img * 255).round().astype("uint8")).save(sys.argv[2])
"""


def decode_latents(pipe, latents):
    """Decode in a subprocess: in-process decode (GPU or CPU) OOM-killed
    the T4 VM repeatedly (exit -9) because diffusion weights stay
    resident under model offload. A fresh process holds only the VAE."""
    import subprocess
    import sys
    import tempfile
    import torch
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        lp, pp = f"{td}/lat.pt", f"{td}/out.png"
        torch.save(latents.detach().cpu(), lp)
        subprocess.run([sys.executable, "-c", DECODE_SNIPPET, lp, pp],
                       check=True, capture_output=True)
        return Image.open(pp).convert("RGB")


FRAME_POSES = {
    "jump": [
        "standing still, feet on the ground",
        "crouching low, knees bent, arms swung back",
        "jumping up, body extended, toes pointed down, arms raised",
        "mid-air at the peak of the jump, knees tucked up, feet off the ground",
        "falling down from the jump, legs extending toward the ground",
        "landing in a crouch, knees bent",
    ],
    "walk": [
        "walking, front leg forward heel down, back leg pushing off, arms swinging opposite",
        "walking, legs passing each other, body rising",
        "walking, one leg supporting the body, other leg swinging through",
        "walking, body lowering, legs coming together",
        "walking, opposite leg forward heel down, arms swinging opposite",
        "walking, legs passing each other, body rising",
        "walking, one leg supporting the body, other leg swinging through",
        "walking, body lowering, legs coming together",
    ],
}


def frame_prompt(action, frame_idx):
    pose = FRAME_POSES[action][frame_idx]
    return f"The character is {pose}. {PREFIX}"


def _stub_encoders(pipe):
    """Replace text/image encoders with stubs after offload setup:
    pipe.__call__ still calls encode_prompt for casting and reads
    text_encoder_2.dtype/config.projection_dim even with precomputed
    embeds, but the real encoders are never forwarded again."""
    import torch as _t

    class _EncStub(_t.nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace
            self.config = SimpleNamespace(projection_dim=1280)
            self._dummy = _t.nn.Parameter(_t.zeros(1, dtype=_t.float16))

        @property
        def dtype(self):
            return _t.float16

    for attr in ("text_encoder", "image_encoder"):
        if hasattr(pipe, attr):
            setattr(pipe, attr, None)
    if hasattr(pipe, "text_encoder_2"):
        pipe.text_encoder_2 = _EncStub()
    for attr in ("tokenizer", "tokenizer_2"):
        if hasattr(pipe, attr):
            delattr(pipe, attr)


def finalize_pipe(pipe, arm, reference, offload="sequential"):
    """Encode every prompt + IP embeds, drop text encoders, then enable
    model CPU offload. Returns embeds dict keyed (action, frame_idx)."""
    import gc
    import torch
    embeds = {}
    # Only encoders go to GPU for encoding; UNet/CN/VAE stay on CPU
    # (pipe.to("cuda") OOMed the 15G T4 during CLIP forward).
    for attr in ("text_encoder", "text_encoder_2", "image_encoder"):
        mod = getattr(pipe, attr, None)
        if mod is not None:
            mod.to("cuda")
    for action, (_, n) in ACTIONS.items():
        for fi in range(n):
            pe, npe, ppe, nppe = pipe.encode_prompt(
                prompt=frame_prompt(action, fi), device="cuda",
                num_images_per_prompt=1, do_classifier_free_guidance=True,
                negative_prompt=NEGATIVE)
            embeds[(action, fi)] = (
                pe.cpu(), npe.cpu(), ppe.cpu(), nppe.cpu())
    ip = None
    if arm in ("A", "B"):
        ip = pipe.prepare_ip_adapter_image_embeds(
            [reference], None, "cuda", 1, True)
        ip = [t.cpu() if hasattr(t, "cpu") else t for t in ip] \
            if isinstance(ip, (list, tuple)) else ip
    gc.collect()
    torch.cuda.empty_cache()
    # Enable offload BEFORE stubbing encoders: enable_*_offload reads
    # self.device, which breaks once components are stubbed/None.
    if offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        # Sequential fits T4 GPU+RAM at 448px; model offload OOMs GPU
        # activations (UNet+CN+CFG ~14G, measured 2026-12-16).
        pipe.enable_sequential_cpu_offload()
    _stub_encoders(pipe)
    return {"prompts": embeds, "ip": ip}


def gen_frames(pipe, embeds, arm, action, frame_indices, seed, cn_scale,
               steps=20):
    """Batched per-frame generation (batch amortizes sequential-offload
    weight swapping). Returns list of PIL frames."""
    import torch
    frames = ps.ACTIONS[action]()
    skeletons = [ps.render_strip([frames[fi]], cell=448)
                 for fi in frame_indices]
    pes, npes, ppes, nppes = [], [], [], []
    for fi in frame_indices:
        pe, npe, ppe, nppe = embeds["prompts"][(action, fi)]
        pes.append(pe); npes.append(npe); ppes.append(ppe); nppes.append(nppe)
    kwargs = dict(
        prompt_embeds=torch.cat(pes).to("cuda"),
        negative_prompt_embeds=torch.cat(npes).to("cuda"),
        pooled_prompt_embeds=torch.cat(ppes).to("cuda"),
        negative_pooled_prompt_embeds=torch.cat(nppes).to("cuda"),
        width=448, height=448, num_inference_steps=steps,
        guidance_scale=7.0,
        generator=torch.Generator("cuda").manual_seed(
            seed * 100 + frame_indices[0]),
    )
    if arm in ("B", "C"):
        kwargs["image"] = skeletons
        kwargs["controlnet_conditioning_scale"] = cn_scale
    if arm in ("A", "B"):
        ip = embeds["ip"]
        b = len(frame_indices)
        kwargs["ip_adapter_image_embeds"] = [
            t.repeat(b, *([1] * (t.dim() - 1))) if hasattr(t, "repeat")
            else t for t in ip]
    kwargs["output_type"] = "latent"
    latents = pipe(**kwargs).images
    return [decode_latents(pipe, latents[i:i + 1])
            for i in range(len(frame_indices))]


def gen_frame(pipe, embeds, arm, action, frame_idx, seed, cn_scale):
    """One 256x256 frame from its single-frame skeleton (batch-5 fix:
    strip-mode generation produced scenery backgrounds + drifting
    cells; per-frame keeps every cell exact)."""
    import torch
    frames = ps.ACTIONS[action]()
    # 448px generation: SDXL at 256x256 produced glitchy frames
    # (batch-5 arm A, 2026-12-16); 512px OOMs GPU activations under
    # model offload on T4 (UNet+CN+CFG activations > 14.5G).
    skeleton = ps.render_strip([frames[frame_idx]], cell=448)
    pe, npe, ppe, nppe = embeds["prompts"][(action, frame_idx)]
    kwargs = dict(
        prompt_embeds=pe.to("cuda"), negative_prompt_embeds=npe.to("cuda"),
        pooled_prompt_embeds=ppe.to("cuda"),
        negative_pooled_prompt_embeds=nppe.to("cuda"),
        width=448, height=448, num_inference_steps=28,
        guidance_scale=7.0,
        generator=torch.Generator("cuda").manual_seed(seed * 100 + frame_idx),
    )
    if arm in ("B", "C"):
        kwargs["image"] = skeleton
        kwargs["controlnet_conditioning_scale"] = cn_scale
    if arm in ("A", "B"):
        kwargs["ip_adapter_image_embeds"] = embeds["ip"]
    kwargs["output_type"] = "latent"
    return decode_latents(pipe, pipe(**kwargs).images)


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
    kwargs["output_type"] = "latent"
    return decode_latents(pipe, pipe(**kwargs).images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="approved concept art PNG")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cn-scale", type=float, default=0.8)
    ap.add_argument("--smoke", action="store_true",
                    help="B-arm jump, 1 seed, cn-scale sweep 0.6/0.8/1.0")
    ap.add_argument("--frame-test", action="store_true",
                    help="one B-arm jump frame (timing/OOM check)")
    ap.add_argument("--arms", default="A,B,C",
                    help="comma list of arms to run (parallel sessions)")
    ap.add_argument("--offload", default="sequential",
                    choices=["sequential", "model"])
    args = ap.parse_args()

    from PIL import Image
    reference = Image.open(args.reference).convert("RGB")
    os.makedirs(args.out, exist_ok=True)

    if args.frame_test:
        import time
        pipe = build_pipe("B")
        embeds = finalize_pipe(pipe, "B", reference, offload=args.offload)
        t0 = time.time()
        imgs = gen_frames(pipe, embeds, "B", "jump", [0, 1, 2, 3], 0, 1.0)
        for i, img in enumerate(imgs):
            img.save(os.path.join(args.out, f"frame-test-{i}.png"))
        print(f"frame-test ok in {time.time() - t0:.1f}s", flush=True)
        return

    if args.smoke:
        import torch
        pipe = build_pipe("B")
        pipe.enable_sequential_cpu_offload()
        for scale in (0.6, 0.8, 1.0):
            img = gen_strip(pipe, "B", "jump", 0, reference, scale)
            p = os.path.join(args.out, f"smoke-B-jump-cn{scale}.png")
            img.save(p)
            print("wrote", p, flush=True)
            torch.cuda.empty_cache()
        return

    # Full batch: per-frame generation, strips assembled locally.
    from PIL import Image as PILImage
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        pipe = build_pipe(arm)
        embeds = finalize_pipe(pipe, arm, reference,
                               offload=args.offload)
        for action in ACTIONS:
            _, n = ACTIONS[action]
            for seed in range(4):
                strip = PILImage.new("RGB", (256 * n, 256))
                idxs = list(range(n))
                for j in range(0, n, 4):
                    batch = idxs[j:j + 4]
                    frs = gen_frames(pipe, embeds, arm, action, batch,
                                     seed, args.cn_scale)
                    for fi, fr in zip(batch, frs):
                        fr.save(os.path.join(
                            args.out, f"{arm}-{action}-s{seed}-f{fi}.png"))
                        strip.paste(fr.resize((256, 256), PILImage.LANCZOS),
                                    (256 * fi, 0))
                p = os.path.join(args.out, f"{arm}-{action}-s{seed}.png")
                strip.save(p)
                print("wrote", p, flush=True)
        del pipe


if __name__ == "__main__":
    main()
