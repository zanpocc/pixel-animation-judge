"""M2 数据集 v1 脚手架：帧预处理 + 自动生成坏样本。

用法：
    python3 m2-dataset.py <精灵条图片> <帧数> <输出目录>

输入一张横向精灵条（N 帧并排），输出：
- frames/      每帧归一化到 128x128（最近邻插值，保持像素 crisp）
- corrupted/   每种破坏各出一组坏样本
- pairs.json   成对数据：好样本 vs 坏样本，带破坏类型标签
"""
import json
import sys
from pathlib import Path

from PIL import Image

CANVAS = 128


def split_strip(path: Path, n_frames: int) -> list[Image.Image]:
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    fw = w // n_frames
    return [img.crop((i * fw, 0, (i + 1) * fw, h)) for i in range(n_frames)]


def normalize(frame: Image.Image) -> Image.Image:
    """等比缩放到 128x128 画布，不足补透明边；最近邻插值。"""
    w, h = frame.size
    scale = CANVAS / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = frame.resize((nw, nh), Image.NEAREST)
    canvas = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    canvas.paste(small, ((CANVAS - nw) // 2, (CANVAS - nh) // 2))
    return canvas


def corrupt_scale_jitter(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 1：第 2 帧放大 12%，模拟比例突变。"""
    out = [f.copy() for f in frames]
    if len(out) > 1:
        f = out[1]
        w, h = f.size
        big = f.resize((int(w * 1.12), int(h * 1.12)), Image.NEAREST)
        bw, bh = big.size
        out[1] = big.crop(((bw - w) // 2, (bh - h) // 2, (bw + w) // 2, (bh + h) // 2))
    return out


def corrupt_palette_shift(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 2：全部帧色相偏移，模拟颜色跑偏。"""
    out = []
    for f in frames:
        rgb = f.convert("RGB")
        r, g, b = rgb.split()
        out.append(Image.merge("RGB", (b, r, g)).convert("RGBA"))
    return out


def corrupt_foot_slide(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 3：每帧横向错位递增，模拟脚打滑 / 位置漂移。"""
    out = []
    for i, f in enumerate(frames):
        w, h = f.size
        shifted = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shifted.paste(f, (i * 3, 0))
        out.append(shifted)
    return out


def corrupt_shuffle(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 4：整段倒放，模拟节奏错乱。帧数不足 3 帧时无法打乱，原样返回。

    为什么不用“换两帧”：换相邻两帧在待机/平滑循环里几乎看不出来；
    而且训练时序列会被均匀抽帧到最多 16 帧，换掉的那两帧很可能
    根本没被抽到，坏样本抽完和好样本一模一样。整段倒放不存在
    这个问题：走、跑、跳倒放都明显是错的，抽帧后顺序还是反的。
    （待机倒放本身几乎看不出区别，这是待机动作的固有性质。）
    """
    if len(frames) < 3:
        return [f.copy() for f in frames]
    return [f.copy() for f in reversed(frames)]


def corrupt_loop_break(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 5：末帧换成第 2 帧，模拟首尾接不上。"""
    out = [f.copy() for f in frames]
    if len(out) > 2:
        out[-1] = frames[1].copy()
    return out


CORRUPTIONS = {
    "scale_jitter": corrupt_scale_jitter,
    "palette_shift": corrupt_palette_shift,
    "foot_slide": corrupt_foot_slide,
    "shuffle": corrupt_shuffle,
    "loop_break": corrupt_loop_break,
}


def main() -> None:
    strip, n_frames, outdir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    frames = [normalize(f) for f in split_strip(strip, n_frames)]

    good_dir = outdir / "frames"
    good_dir.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        f.save(good_dir / f"frame_{i}.png")

    pairs = []
    for name, fn in CORRUPTIONS.items():
        bad = [normalize(f) for f in fn(frames)]
        # 破坏后与好样本像素相同（比如 2 帧待机打乱顺序）就跳过，没意义
        if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
            continue
        bad_dir = outdir / "corrupted" / name
        bad_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(bad):
            f.save(bad_dir / f"frame_{i}.png")
        pairs.append({"good": "frames", "bad": f"corrupted/{name}",
                      "corruption": name, "n_frames": len(frames)})

    (outdir / "pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"好样本 {len(frames)} 帧，坏样本 {len(pairs)} 组，写到 {outdir}")


if __name__ == "__main__":
    main()
