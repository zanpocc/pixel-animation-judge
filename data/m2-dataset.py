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


def strip_background(frame: Image.Image, tol: int = 12) -> Image.Image:
    """去掉纯色背景：从四边泛洪，只删与边上颜色相近且连通的像素。

    为什么需要：训练数据大多是透明底（进模型时当黑底），但有些
    来源是白底不透明图（Margery、alizard 的马）。白底进模型后
    整个特征都跑偏——alizard 的马好样本在测试里总分约 0 就是
    这么来的。泛洪只走连通区域，白衣服、白色肚皮这种被轮廓
    线围住的白色不会被删；四个角颜色不一致（比如角色顶到角）
    时直接返回原图，不动手。
    """
    frame = frame.convert("RGBA")
    w, h = frame.size
    px = frame.load()
    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    if any(c[3] == 0 for c in corners):
        return frame  # 已有透明底，不用处理
    bg = corners[0]
    if any(abs(c[i] - bg[i]) > tol for c in corners for i in range(3)):
        return frame  # 四个角颜色不一致，不是纯色底
    from collections import deque
    seen = bytearray(w * h)
    q = deque()
    for x in range(w):
        q.append((x, 0))
        q.append((x, h - 1))
    for y in range(h):
        q.append((0, y))
        q.append((w - 1, y))
    while q:
        x, y = q.popleft()
        i = y * w + x
        if seen[i]:
            continue
        seen[i] = 1
        c = px[x, y]
        if c[3] == 0 or any(abs(c[j] - bg[j]) > tol for j in range(3)):
            continue
        px[x, y] = (c[0], c[1], c[2], 0)
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h:
                q.append((nx, ny))
    return frame


def normalize(frame: Image.Image) -> Image.Image:
    """先去纯色背景，再等比缩放到 128x128 画布，不足补透明边；最近邻插值。"""
    frame = strip_background(frame)
    w, h = frame.size
    scale = CANVAS / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = frame.resize((nw, nh), Image.NEAREST)
    canvas = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    canvas.paste(small, ((CANVAS - nw) // 2, (CANVAS - nh) // 2))
    return canvas


def corrupt_scale_jitter(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 1：中间一段帧放大 12%，模拟比例突变。

    不能只改第 2 帧：训练时序列被均匀抽帧到最多 16 帧
    （train_judge.py 的 --max-frames），超过约 17 帧的序列
    抽样下标里没有 1，只改第 2 帧的坏样本抽完和好样本
    逐像素相同，成了分不开的标签噪声。2026-12-13 实测：
    332 对里 6 对 scale_jitter 抽帧后好坏相同（全是 Knight
    的长序列），正好对应第二轮 scale_jitter 的 63/69。
    改成中间一段（从 n//3 起、长约 n//6）整体放大：段宽
    大于抽样间距，任何长度的序列抽样都会命中；语义是
    “中段角色突然变大一截”，仍是比例一致性破坏。
    """
    out = [f.copy() for f in frames]
    n = len(out)
    if n > 1:
        start = n // 3
        end = min(n, start + max(1, n // 6))
        for i in range(start, end):
            f = out[i]
            w, h = f.size
            big = f.resize((int(w * 1.12), int(h * 1.12)), Image.NEAREST)
            bw, bh = big.size
            out[i] = big.crop(((bw - w) // 2, (bh - h) // 2, (bw + w) // 2, (bh + h) // 2))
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
    """坏样本 3：横向位置随帧递增漂移，模拟脚打滑 / 位置漂移。

    总漂移固定 24px、按帧数均摊，不能用 i*3 无上限递增：
    128px 画布上 i*3 到第 40 帧就把角色整幅推出画布。
    2026-12-13 实测：69 组里 13 组的抽样坏帧像素保留
    不足一半，Slash2（101 帧）16 个抽样帧里 12 个角色
    基本消失——模型学到的是“角色消失=物理差”，不是打滑。
    24px 总漂移在 9 帧序列上恰好是每帧 3px，和旧版一致；
    长序列则变成缓慢漂移，角色始终在画布内。
    """
    out = []
    n = len(frames)
    for i, f in enumerate(frames):
        w, h = f.size
        shift = round(24 * i / max(n - 1, 1))
        shifted = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shifted.paste(f, (shift, 0))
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


def sampled_indices(n: int, max_frames: int = 16) -> list[int]:
    """复刻 train_judge.py 的均匀抽帧下标：torch.linspace(0, n-1, 16).long()。

    linspace 在 float32 下计算、long() 向零截断；这里用同样的
    float32 运算，避免边界下标差一位。
    """
    if n <= max_frames:
        return list(range(n))
    import numpy as np
    return [int(x) for x in np.linspace(0, n - 1, max_frames, dtype=np.float32)]


def identical_after_sampling(good: list[Image.Image], bad: list[Image.Image],
                             max_frames: int = 16) -> bool:
    """抽帧后好坏是否逐像素相同。相同就是标签噪声：排序损失
    要求好>坏，但两份张量一模一样，模型永远分不开，只会
    往训练里灌恒定损失和噪声梯度。生成坏样本时用它守卫：
    抽帧后相同的破坏直接跳过（比如近静止的待机倒放）。
    """
    idx = sampled_indices(len(good), max_frames)
    return all(good[i].tobytes() == bad[i].tobytes() for i in idx)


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
        # 破坏后与好样本像素相同（比如 2 帧待机打乱顺序）就跳过，没意义。
        # 抽帧到 16 帧后相同也要跳过：训练时看到的就是抽帧后的
        # 张量，抽帧后相同等于没破坏（见 identical_after_sampling）。
        if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
            continue
        if identical_after_sampling(frames, bad):
            print(f"跳过 {name}：抽帧到 16 帧后与好样本相同，是标签噪声")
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
