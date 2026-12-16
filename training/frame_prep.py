"""帧预处理：训练和打分必须用同一套，不能各写一份。

训练数据落盘前走 data/m2-dataset.py 的 normalize：去纯色背景
（四边泛洪）+ 等比缩放到 128x128 画布居中补边。打分入口原来
是另一套：convert("RGB") 后直接 resize((128,128)) 拉伸——
白底生成图不去底（alizard 的马就是白底被整组打到约 0 的），
非方形帧格（如 70x80）会被拉成方形，比例变形正是模型被
训练去罚的 scale_jitter。第一次生成测试要是这样打分，分数
分不清是动画的问题还是预处理的问题。

这里把同一套逻辑放进 training/，load_frames 和 score.py 的
精灵条切分共用。逻辑与 data/m2-dataset.py 的 strip_background
/ normalize 保持一致，test_frame_prep.py 会逐像素对照两边，
改了一边忘了另一边测试就会挂。本模块只依赖 PIL，本地没有
torch 也能跑测试。
"""
from collections import deque

from PIL import Image

CANVAS = 128


def strip_background(frame: Image.Image, tol: int = 12) -> Image.Image:
    """去掉纯色背景：从四边泛洪，只删与边上颜色相近且连通的像素。

    泛洪只走连通区域，白衣服、白色肚皮这种被轮廓线围住的白色
    不会被删；四个角颜色不一致（比如角色顶到角）时直接返回
    原图，不动手；已有透明底直接返回。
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


def normalize_frame(frame: Image.Image) -> Image.Image:
    """先去纯色背景，再等比缩放到 128x128 画布，不足补透明边；最近邻插值。

    对已经归一化好的 128x128 透明底训练帧是恒等操作（去底提前
    返回、缩放比 1、居中贴回原位），所以训练路径换用它不改变
    训练数据。
    """
    frame = strip_background(frame)
    w, h = frame.size
    scale = CANVAS / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = frame.resize((nw, nh), Image.NEAREST)
    canvas = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    canvas.paste(small, ((CANVAS - nw) // 2, (CANVAS - nh) // 2))
    return canvas
