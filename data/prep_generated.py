"""把生图模型产出的精灵条预处理成 Judge 能打分的帧目录。

为什么需要这一步（2026-12-13 生成测试准备）：
- 本地 SDXL 类模型产出的是 1024 级"像素风"图：像素块大小不均、
  边缘发糊、颜色几百种。直接切帧喂 Judge，量到的是生图伪影，
  不是动画质量。
- 本脚本做三件确定的事：等分切帧 -> 全帧统一裁剪框（保住脚底
  基线与帧间相对位置）-> 最近邻缩到 64x64 并把颜色吸附到角色
  定稿调色板。吸附只动颜色不改形状；Judge 仍是唯一的打分者，
  这里不做任何"好坏"判定，只打印预处理诊断（每帧包围盒、脚底
  基线漂移、调色板平均色距），供人对照 Judge 分数时参考。

用法：
  py data/prep_generated.py --strip <精灵条.png> --n-frames 8 \
      --out data/generated/walk-cand1
输出 frame_0.png ... frame_N.png（64x64 RGBA），可直接：
  py training/score.py --frames data/generated/walk-cand1 --action walk
"""
import argparse
import colorsys
from pathlib import Path

from PIL import Image

# 角色定稿调色板（docs/character-spec.md）；吸附目标只用这组颜色。
PALETTE_HEX = ["#5B3A29", "#F2C29B", "#2E86DE", "#1B3A5C", "#E4572E",
               "#333333", "#222222"]
FRAME = 64
ALPHA_CUT = 128


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


PALETTE = [hex_rgb(h) for h in PALETTE_HEX]


def slice_strip(im: Image.Image, n: int) -> list[Image.Image]:
    """横向精灵条等分切帧；宽度不能整除时报错而不是悄悄错位。"""
    w, h = im.size
    if w % n != 0:
        raise SystemExit(f"精灵条宽度 {w} 不能被帧数 {n} 整除，"
                         "请先确认生图时每帧等宽（或手动裁到可整除宽度）。")
    cw = w // n
    return [im.crop((i * cw, 0, (i + 1) * cw, h)) for i in range(n)]


def content_bbox(frames: list[Image.Image]) -> tuple[int, int, int, int]:
    """所有帧不透明像素的并集包围盒——统一裁剪框保住帧间相对位置。"""
    boxes = []
    for f in frames:
        alpha = f.getchannel("A").point(lambda a: 255 if a >= ALPHA_CUT else 0)
        b = alpha.getbbox()
        if b:
            boxes.append(b)
    if not boxes:
        raise SystemExit("所有帧都几乎全透明：生图可能没产出角色，检查原图。")
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def snap_to_palette(im: Image.Image) -> tuple[Image.Image, float]:
    """不透明像素吸附到最近的调色板颜色；返回吸附图与平均色距。"""
    px = im.load()
    total, count = 0.0, 0
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = px[x, y]
            if a < ALPHA_CUT:
                px[x, y] = (0, 0, 0, 0)
                continue
            best = min(PALETTE, key=lambda c: (r - c[0]) ** 2 + (g - c[1]) ** 2 + (b - c[2]) ** 2)
            total += ((r - best[0]) ** 2 + (g - best[1]) ** 2 + (b - best[2]) ** 2) ** 0.5
            count += 1
            px[x, y] = (*best, 255)
    return im, (total / count if count else 0.0)


def prep(strip_path: Path, n_frames: int, out_dir: Path) -> list[dict]:
    im = Image.open(strip_path).convert("RGBA")
    frames = slice_strip(im, n_frames)
    box = content_bbox(frames)
    # 统一裁剪框四周留 2% 边距，再等比补边到方形，避免贴边。
    pad = max(2, int(0.02 * max(box[2] - box[0], box[3] - box[1])))
    box = (max(0, box[0] - pad), max(0, box[1] - pad),
           min(frames[0].width, box[2] + pad), min(frames[0].height, box[3] + pad))
    side = max(box[2] - box[0], box[3] - box[1])
    cx, cy = (box[0] + box[2]) // 2, box[1] + side // 2  # 底边对齐：脚底基线不动
    sq = (cx - side // 2, box[3] - side, cx - side // 2 + side, box[3])

    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for i, f in enumerate(frames):
        crop = f.crop(sq).resize((FRAME, FRAME), Image.NEAREST)
        crop, dist = snap_to_palette(crop)
        alpha = crop.getchannel("A").point(lambda a: 255 if a >= ALPHA_CUT else 0)
        bb = alpha.getbbox()
        crop.save(out_dir / f"frame_{i}.png")
        report.append({"frame": i, "bbox": bb,
                       "baseline_y": bb[3] if bb else None,
                       "palette_dist": round(dist, 1)})
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip", required=True)
    ap.add_argument("--n-frames", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = prep(Path(args.strip), args.n_frames, Path(args.out))
    baselines = [r["baseline_y"] for r in report if r["baseline_y"] is not None]
    drift = (max(baselines) - min(baselines)) if baselines else 0
    print(f"已写 {len(report)} 帧到 {args.out}（64x64，调色板吸附完成）")
    for r in report:
        print(f"  frame_{r['frame']}: bbox={r['bbox']} 脚底y={r['baseline_y']} "
              f"平均色距={r['palette_dist']}")
    print(f"脚底基线漂移：{drift}px（>2px 说明生成时脚底没对齐，Judge 的 foot_slide 可能会响）")
    print("下一步：py training/score.py --frames "
          f"{args.out} --action <idle|walk|jump|run|attack|combo>")


if __name__ == "__main__":
    main()
