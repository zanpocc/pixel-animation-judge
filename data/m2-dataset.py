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

import numpy as np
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


def mean_motion(frames: list[Image.Image]) -> float:
    """相邻帧平均变化像素占比。近静止序列（待机眨眼、呼吸）
    在 0.1% 量级，真动作（走/跑/跳/攻击）在 1% 以上。"""
    if len(frames) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(frames, frames[1:]):
        ba, bb = a.tobytes(), b.tobytes()
        changed = sum(1 for i in range(0, len(ba), 4)
                      if ba[i:i + 4] != bb[i:i + 4])
        total += changed / (a.size[0] * a.size[1])
    return total / (len(frames) - 1)


# 退化动作破坏只对真有动作的序列成立：把近静止待机冻住，
# 得到的还是个像样待机，标成坏样本是错的。生成时先过
# mean_motion 闸门（阈值 0.2%），不够动就跳过。
MOTION_GATED = {"segment_repeat", "half_cycle", "static_pose"}
MOTION_THRESHOLD = 0.002


def corrupt_segment_repeat(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 6：中段帧全部换成该段第一帧，模拟动作冻住。

    来历（2026-12-16 第三轮候选测试）：生图模型做的 walk
    中间 7 帧是同一个跨步姿势重复，腿不交替。Judge 没见过
    这种坏法，反而给它 97.6 分（帧间越像越“一致”）。
    中段冻结是这种失败的像素级签名：一段帧逐像素相同，
    动作在中段停滞。段长取中间一半，抽帧后仍能命中。
    """
    out = [f.copy() for f in frames]
    n = len(out)
    if n >= 4:
        start, end = n // 4, max(n // 4 + 1, 3 * n // 4)
        for i in range(start, end):
            out[i] = frames[start].copy()
    return out


def corrupt_half_cycle(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 7：只播前半段、播两遍，模拟动作只做一半。

    走路前半个周期是单侧一步，重复播就是同一条腿反复迈、
    另一条腿永远不迈——生图 walk 常见的“不交替”失败。
    跳跃的前半段是蓄力+上升，重复播就是永远不落地。
    """
    n = len(frames)
    if n < 4:
        return [f.copy() for f in frames]
    half = max(1, n // 2)
    return [frames[i % half].copy() for i in range(n)]


def corrupt_static_pose(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 8：全部帧换成中间帧，模拟角色摆个姿势不动。

    生图跳跃里出现过“腾空帧站直不动”：单帧看姿势没问题，
    连起来动作是死的。整段静止是这种失败的极端签名。
    """
    if not frames:
        return []
    mid = frames[len(frames) // 2]
    return [mid.copy() for _ in frames]


def corrupt_arc_break(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 9：把每帧下移、脚底对齐到最低的那帧，抹掉腾空弧线。

    跳跃的好坏在脚底高度曲线（升-峰-落）；生图跳跃失败时
    常见脚底高度乱跳或全程贴地。把所有帧脚底压到同一基线，
    角色变成贴地滑行，弧线消失。只在真有腾空（脚底高度差
    >=8px）时成立：走路脚底只有 2-4px 起伏，压平了也看不
    出区别，强行标坏是噪声，所以高度差不足时原样返回，
    交给 identical_after_sampling 守卫跳过。
    """
    bottoms = []
    for f in frames:
        bbox = f.getchannel("A").getbbox()
        bottoms.append(bbox[3] if bbox else f.size[1])
    if not bottoms or max(bottoms) - min(bottoms) < 8:
        return [f.copy() for f in frames]
    base = max(bottoms)
    out = []
    for f, b in zip(frames, bottoms):
        shifted = Image.new("RGBA", f.size, (0, 0, 0, 0))
        shifted.paste(f, (0, base - b))
        out.append(shifted)
    return out


def corrupt_arc_jitter(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 10：每帧随机上下抖动，毁掉平滑的脚底高度曲线。

    arc_break 只抹掉腾空（跳跃专属且只有 4 对）；生图更常见的
    物理失败是脚底高度乱跳（基线不稳、腾空帧忽高忽低）。随机
    ±5px 偏移（确定性种子，保证可复现）让高度曲线变成噪声。
    脚底高度差 <4px 的序列抖动也看不出，交给守卫跳过。
    """
    bottoms = []
    for f in frames:
        bbox = f.getchannel("A").getbbox()
        bottoms.append(bbox[3] if bbox else f.size[1])
    if not bottoms or max(bottoms) - min(bottoms) < 4:
        return [f.copy() for f in frames]
    import random
    rng = random.Random(20261217)
    out = []
    for f in frames:
        dy = rng.randint(-5, 5)
        shifted = Image.new("RGBA", f.size, (0, 0, 0, 0))
        shifted.paste(f, (0, dy))
        out.append(shifted)
    return out


def corrupt_loop_stutter(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 11：抽掉第 2 帧、末帧复制一份，循环点相位跳一格。

    loop_break（末帧换第 2 帧）太粗；生图循环失败更常见的是
    周期相位错位一格：动作本身连贯，但首尾衔接时跳半拍。
    抽帧+补帧保持帧数不变，只动相位。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [frames[0].copy()] + [f.copy() for f in frames[2:]]
    out.append(frames[-1].copy())
    return out


def corrupt_proportion_drift(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 12：逐帧垂直拉伸比例漂移（脚底对齐），头身比逐帧变。

    jump-cand3 的真实失败：弧线对、视角对，但身高 96->109 逐帧
    漂移。scale_jitter 是整体缩放（宽高同变），这里只拉垂直
    方向且幅度随帧渐变，模拟生图的比例不稳。打击一致性。
    """
    out = []
    n = len(frames)
    for i, f in enumerate(frames):
        t = i / max(n - 1, 1)
        sy = 1.0 + 0.14 * t  # 末帧拉高 14%
        w, h = f.size
        stretched = f.resize((w, int(h * sy)), Image.NEAREST)
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas.paste(stretched, (0, h - stretched.size[1]))
        out.append(canvas)
    return out


def corrupt_frame_swap(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 13：中间一帧替换为本序列的镜像帧（身份突变模拟）。

    C-walk-s1 的真实失败：某一帧头发/服装突变，判官可读性塌陷
    （31.1）而非一致性。跨组换帧需要外部帧，这里用镜像帧
    近似"同一角色但朝向/细节突变一帧"。打击可读性。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    mid = len(frames) // 2
    out[mid] = frames[mid].transpose(Image.FLIP_LEFT_RIGHT)
    return out


def corrupt_identity_flicker(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 14：隔帧身份闪烁（偶数帧角色配色偏移）。

    C-jump-s0 的真实失败：弧线真实存在，但中间帧视角/身份
    破裂；判官只看弧线给了满分。palette_shift 是整段统一
    变色（风格问题），这里隔帧变色模拟"身份逐帧闪烁"，
    打击一致性。
    """
    out = []
    for i, f in enumerate(frames):
        if i % 2 == 1:
            a = np.array(f.convert("RGBA")).astype(int)
            m = a[:, :, 3] > 0
            a[m, 0] = np.clip(a[m, 0] * 0.75 + 40, 0, 255)
            a[m, 2] = np.clip(a[m, 2] * 1.2, 0, 255)
            out.append(Image.fromarray(a.astype(np.uint8)))
        else:
            out.append(f.copy())
    return out


def _arc_scale(frames: list[Image.Image], keep: float) -> list[Image.Image]:
    """把每帧脚底向基线压，保留 keep 比例的腾空高度。

    keep=1 是原样，keep=0 等价 arc_break（贴地）。脚底高度差
    <8px 时原样返回，交给 identical_after_sampling 守卫跳过
    （与 arc_break 同门槛）。
    """
    bottoms = []
    for f in frames:
        bbox = f.getchannel("A").getbbox()
        bottoms.append(bbox[3] if bbox else f.size[1])
    if not bottoms or max(bottoms) - min(bottoms) < 8:
        return [f.copy() for f in frames]
    base = max(bottoms)
    out = []
    for f, b in zip(frames, bottoms):
        dy = round((base - b) * (1.0 - keep))
        shifted = Image.new("RGBA", f.size, (0, 0, 0, 0))
        shifted.paste(f, (0, dy))
        out.append(shifted)
    return out


def corrupt_arc_grade(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 15（第十一轮，分级弧线）：腾空高度减半。

    弧线先导批（2026-12-19）实测：第九轮判官物理头能认出弧线
    强弱（与盲标抬升量秩相关 +0.56），但总分与抬升量反相关
    （-0.61）、与可读性几乎同序（0.976）——总分不奖励弧线
    高度。原因是训练里弧线信号只有二值版（arc_break：有弧线
    vs 贴地），且语料成对序由身份/视角主导，总分从没被要求
    在“同一条、只差抬升量”上排序。arc_grade 把每帧脚底向
    基线压一半：同一条序列只改抬升量，配对 good>arc_grade
    与 arc_grade>arc_break 两级，教总分按弧线程度打分。
    """
    return _arc_scale(frames, 0.5)


def corrupt_arc_grade75(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 19（第十二轮备包，多级弧线·轻）：保留 75% 腾空。

    2026-12-20 审计：第十一轮弧线链只有 37 对相邻教学对
    （frames>arc_grade 19 + arc_grade>arc_break 18），占全部
    2555 对的 1.4%、跳跃对的 5.5%，而 frame/identity 两条链
    各有 194 对——弧线链薄 5 倍，且只有 1 个中间档。多级链
    frames > 0.75 > 0.5 > 0.25 > arc_break 给每个合格跳跃组
    4 对相邻对，教总分在细粒度抬升差上排序。轻档与原样的
    差异小，抽帧后相同则由守卫跳过（小抬升组自动落选）。
    """
    return _arc_scale(frames, 0.75)


def corrupt_arc_grade25(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 20（第十二轮备包，多级弧线·重）：保留 25% 腾空。

    与 arc_grade75 同批：多级链的第三档，介于减半与贴地
    之间。相邻对 arc_grade>arc_grade25 与
    arc_grade25>arc_break 让总分在低抬升区也必须按程度
    排序，而不是只分“有弧线/没弧线”。
    """
    return _arc_scale(frames, 0.25)


def corrupt_frame_grade(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 16（第十一轮，分级单帧·姿态）：中间帧轻微压扁 8%。

    G3-s0 的总分垫底是单帧事件：f2 条纹圆盘背景+手遮脸姿态
    让可读性从 92.7 塌到 14.0（去 f2 消融）。判官对单帧异常
    没有“程度”概念——训练里单帧破坏只有 frame_swap（整帧
    镜像，极端版），学到的是“一帧不对=整段灾难”。frame_grade
    只把中间帧垂直压扁 8%（脚底对齐）：姿态轻微不对的一帧。
    配对 good>frame_grade 与 frame_grade>frame_swap，教判官
    单帧缺陷按程度扣分，而不是一帧定生死。只动一帧，落点取
    抽样下标的中间值（sampled_indices 的中位）：长序列任意
    中间帧可能被 linspace 抽样漏掉（如 101 帧时下标 50 不在
    抽样集里），落点钉在抽样集上保证破坏抽帧后仍可见，
    identical_after_sampling 守卫再兜底复核。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mid = idx[len(idx) // 2]
    f = frames[mid]
    w, h = f.size
    squashed = f.resize((w, max(1, int(h * 0.92))), Image.NEAREST)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(squashed, (0, h - squashed.size[1]))
    out[mid] = canvas
    return out


def corrupt_identity_grade(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 17（第十一轮，分级单帧·身份）：中间帧轻微配色偏移。

    G4 身份崩坏（蓝围巾、白脸、灰夹克）只换来一致性 66.1/41.1，
    一致性头对身份程度不敏感：训练里身份破坏是整段版
    （palette_shift 全帧换色、identity_flicker 隔帧强偏移），
    没有“一帧轻微变色”的中间档。identity_grade 只对中间帧
    角色像素做小幅通道偏移（R*0.85、B*1.1），模拟生图最常见
    的单帧服装色漂移。配对 good>identity_grade 与
    identity_grade>identity_flicker，教一致性按漂移程度打分。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mid = idx[len(idx) // 2]
    a = np.array(frames[mid].convert("RGBA")).astype(int)
    m = a[:, :, 3] > 0
    a[m, 0] = np.clip(a[m, 0] * 0.85, 0, 255)
    a[m, 2] = np.clip(a[m, 2] * 1.1, 0, 255)
    out[mid] = Image.fromarray(a.astype(np.uint8))
    return out


def corrupt_torso_gap(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 18（用户试玩反馈 2026-12-19）：躯干透明长条。

    Game Jam 试玩中用户指出行走跨步帧"蓝色的衣服中间有个透明
    的长条"：后摆手臂与躯干之间留出一条透底缝。判官在
    walk-cand3 上给了高分却没检出这类缺陷——训练腐蚀里没有
    "局部透明缺口"这一型。此腐蚀在中间帧躯干区（高 30%-62%）
    切一条 4px 宽的垂直透明带，模拟透底缝；归一致性。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mids = idx[1:-1] if len(idx) > 2 else idx
    for i in mids:
        a = np.array(frames[i].convert("RGBA"))
        ys, xs = np.where(a[:, :, 3] > 0)
        if len(ys) == 0:
            continue
        top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        r0 = top + int((bot - top) * 0.30)
        r1 = top + int((bot - top) * 0.62)
        cx = left + int((right - left) * 0.38)
        a[r0:r1, cx:cx + 4, :] = 0
        out[i] = Image.fromarray(a)
    return out


def corrupt_limb_recolor(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 19（用户试玩反馈 2026-12-19）：肢体异色条纹。

    Game Jam 试玩中用户指出跳跃举手帧"手上有棕色的条纹"：
    袖子被染成发色。成因是生成/后处理把肢体像素归错了
    颜色族。此腐蚀把 bbox 两侧 25% 列、高 15%-55% 区域内
    的蓝色像素（B>R）改染为发色棕，模拟肢体串色；归一致性。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mids = idx[1:-1] if len(idx) > 2 else idx
    hair = np.array([95, 34, 24])
    for i in mids:
        a = np.array(frames[i].convert("RGBA")).astype(int)
        ys, xs = np.where(a[:, :, 3] > 0)
        if len(ys) == 0:
            continue
        top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        r0 = top + int((bot - top) * 0.15)
        r1 = top + int((bot - top) * 0.55)
        w = right - left
        side = np.zeros(a.shape[:2], bool)
        side[r0:r1, left:left + int(w * 0.25)] = True
        side[r0:r1, right - int(w * 0.25):right] = True
        m = side & (a[:, :, 3] > 0) & (a[:, :, 2] > a[:, :, 0])
        lum = (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2])
        ratio = np.clip((lum + 8) / 60.0, 0.5, 1.6)
        for c in range(3):
            a[:, :, c] = np.where(m, np.clip(hair[c] * ratio, 0, 255), a[:, :, c])
        out[i] = Image.fromarray(a.astype(np.uint8))
    return out


def corrupt_segment_bob(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 20（用户试玩反馈 2026-12-19 下午）：上身比例跳动。

    Game Jam 试玩中行走围巾下反复露出背景，前四次按"像素洞"
    填补均无效；逐帧量标记点找到根因：跨步帧躯干被压短
    （31-32px，通过帧 41-43px@128），头与围巾整段下沉约
    20px，动起来围巾下方反复透底。单帧看不出洞，缺陷只在
    帧间比例跳动里。此腐蚀把中间帧的上身段（bbox 高 0%-55%，
    头+围巾+躯干）以胯线为锚纵向压缩到 82%（头顶随之下降、
    腿部不动），隔帧施加制造 bob 闪烁；归一致性。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mids = idx[1:-1] if len(idx) > 2 else idx
    for k, i in enumerate(mids):
        if k % 2 == 1:
            continue
        a = np.array(frames[i].convert("RGBA"))
        ys, xs = np.where(a[:, :, 3] > 0)
        if len(ys) == 0:
            continue
        top, bot = int(ys.min()), int(ys.max())
        hip = top + int((bot - top) * 0.55)
        upper = frames[i].convert("RGBA").crop((0, top, a.shape[1], hip))
        nh = max(1, int(upper.height * 0.82))
        squashed = upper.resize((upper.width, nh), Image.NEAREST)
        canvas = frames[i].convert("RGBA").copy()
        canvas.paste(Image.new("RGBA", (a.shape[1], hip - top), (0, 0, 0, 0)),
                     (0, top))
        canvas.alpha_composite(squashed, (0, hip - nh))
        out[i] = canvas
    return out


def corrupt_appendage_streak(frames: list[Image.Image]) -> list[Image.Image]:
    """坏样本 21（用户试玩反馈 2026-12-19 下午）：手/头下方长条。

    用户原话："手部下面还有一个很长的东西，头部下面也是"。
    定位为两处：拳头下方肤色楔形条（拳头阴影被拉长，
    前拳肤色高 19px@128，正常 8px）与垂到腰部的围巾尾巴
    红色长条，动起来与手臂重叠。此腐蚀在中间帧同时模拟
    两者：把前拳肤色簇的底行向下延伸成渐窄楔形条（长约
    bbox 高 10%），并把胸口红色像素的最下行向下复制成
    竖直长条到 bbox 高 62% 处；归一致性。
    """
    if len(frames) < 4:
        return [f.copy() for f in frames]
    out = [f.copy() for f in frames]
    idx = sampled_indices(len(frames))
    mids = idx[1:-1] if len(idx) > 2 else idx
    skin = np.array([242, 194, 155])
    red = np.array([228, 87, 46])
    for i in mids:
        a = np.array(frames[i].convert("RGBA")).astype(int)
        op = a[:, :, 3] > 0
        ys, xs = np.where(op)
        if len(ys) == 0:
            continue
        top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        h = bot - top
        is_skin = op & (np.abs(a[:, :, :3] - skin).sum(axis=2) < 150)
        is_red = op & (np.abs(a[:, :, :3] - red).sum(axis=2) < 140)
        # 拳头楔形条：取 bbox 右半、35% 高以下肤色簇的底行
        # （前拳在躯干中部，y 约 40%-50% 高），逐列向下延伸，
        # 宽度逐行收窄。
        fy, fx = np.where(is_skin & (np.arange(a.shape[0])[:, None] >= top + int(h * 0.35))
                          & (np.arange(a.shape[1])[None, :] >= left + int((right - left) * 0.5)))
        if len(fy):
            yb = int(fy.max())
            cols = sorted(set(int(x) for y, x in zip(fy, fx) if y == yb))
            ext = max(2, int(h * 0.10))
            for d in range(1, ext + 1):
                yy = yb + d
                if yy >= a.shape[0]:
                    break
                shrink = int(len(cols) * d / (ext + 1) * 0.6)
                for x in cols[shrink:len(cols) - shrink or None]:
                    a[yy, x] = a[yb, x]
        # 围巾尾巴长条：取红色像素最下 4 行的列跨度向下复制
        # 到 62% 高（真实尾巴宽约 6px@128，只用最下行会太细）。
        ry, rx = np.where(is_red)
        if len(ry):
            yb = int(ry.max())
            target = top + int(h * 0.62)
            tail_cols = [int(x) for y, x in zip(ry, rx) if y >= yb - 3]
            c0, c1 = min(tail_cols), max(tail_cols)
            src_y = yb - 1
            for yy in range(yb + 1, min(target, a.shape[0])):
                for x in range(c0, c1 + 1):
                    a[yy, x] = a[src_y, x] if a[src_y, x, 3] > 0 else a[yb, c0]
        out[i] = Image.fromarray(a.astype(np.uint8))
    return out


CORRUPTIONS = {
    "scale_jitter": corrupt_scale_jitter,
    "palette_shift": corrupt_palette_shift,
    "foot_slide": corrupt_foot_slide,
    "shuffle": corrupt_shuffle,
    "loop_break": corrupt_loop_break,
    "segment_repeat": corrupt_segment_repeat,
    "half_cycle": corrupt_half_cycle,
    "static_pose": corrupt_static_pose,
    "arc_break": corrupt_arc_break,
    "arc_jitter": corrupt_arc_jitter,
    "loop_stutter": corrupt_loop_stutter,
    "proportion_drift": corrupt_proportion_drift,
    "frame_swap": corrupt_frame_swap,
    "identity_flicker": corrupt_identity_flicker,
    # 第十一轮（2026-12-19）：分级严重度三件套，配对链由
    # data/add_graded_pairs.py 生成（good>分级>极端版）。
    "arc_grade": corrupt_arc_grade,
    # 第十二轮备包（2026-12-20）：多级弧线链 0.75/0.25 两档，
    # 相邻对由 add_graded_pairs.py 的 ARC_LEVELS 生成。
    "arc_grade75": corrupt_arc_grade75,
    "arc_grade25": corrupt_arc_grade25,
    "frame_grade": corrupt_frame_grade,
    "identity_grade": corrupt_identity_grade,
    # 用户试玩反馈（2026-12-19）：躯干透明长条、肢体异色条纹。
    "torso_gap": corrupt_torso_gap,
    "limb_recolor": corrupt_limb_recolor,
    # 用户试玩反馈（2026-12-19 下午）：上身比例跳动、手/头下方长条。
    "segment_bob": corrupt_segment_bob,
    "appendage_streak": corrupt_appendage_streak,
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
    motion = mean_motion(frames)
    for name, fn in CORRUPTIONS.items():
        if name in MOTION_GATED and motion < MOTION_THRESHOLD:
            print(f"跳过 {name}：序列太静止（平均变化 {motion:.4%}），冻住也不算坏")
            continue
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
