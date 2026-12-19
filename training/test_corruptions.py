"""回归测试：破坏函数在抽帧后仍是真破坏（2026-12-13 的两个坑）。

坑 1：scale_jitter 只改第 2 帧，长序列抽帧到 16 帧后
坏样本与好样本逐像素相同（332 对里 6 对标签噪声，正好
对应第二轮 scale_jitter 的 63/69）。
坑 2：foot_slide 用 i*3 无上限漂移，长序列角色被推出
画布（Slash2 的 16 个抽样坏帧里 12 个角色基本消失）。

不需要 torch：直接测 data/m2-dataset.py 的破坏函数和
identical_after_sampling 守卫。跑法（仓库根目录）：
  py training/test_corruptions.py
"""
import importlib.util
from pathlib import Path

from PIL import Image


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROOT = Path(__file__).resolve().parent.parent
m2 = load("m2_dataset", ROOT / "data" / "m2-dataset.py")
combo = load("cut_combo", ROOT / "data" / "cut_combo.py")


def synth_frames(n: int) -> list[Image.Image]:
    """合成帧：一个方块每帧右移 1px、颜色微变，模拟真动画。"""
    frames = []
    for i in range(n):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        x = 20 + (i % 40)
        for px in range(x, x + 24):
            for py in range(60, 100):
                im.putpixel((px, py), (200, 80 + (i % 5) * 10, 60, 255))
        frames.append(im)
    return frames


def retention(good, bad) -> float:
    def nz(im):
        return sum(1 for p in im.convert("RGBA").getdata() if p[3] > 0)
    return min(nz(b) / max(nz(g), 1) for g, b in zip(good, bad))


def main() -> None:
    # 抽样下标复刻 torch.linspace(0, n-1, 16).long()
    assert m2.sampled_indices(51) == [0, 3, 6, 10, 13, 16, 20, 23,
                                      26, 30, 33, 36, 40, 43, 46, 50], \
        m2.sampled_indices(51)
    assert m2.sampled_indices(9) == list(range(9))

    for n in (4, 9, 16, 25, 34, 51, 101, 198):
        frames = synth_frames(n)
        for name in ("scale_jitter", "foot_slide", "palette_shift",
                     "shuffle", "loop_break"):
            bad = m2.CORRUPTIONS[name](frames)
            assert not m2.identical_after_sampling(frames, bad), \
                f"n={n} {name} 抽帧后与好样本相同"
        # foot_slide 不许把角色推出画布：抽样帧像素保留 > 50%
        bad = m2.CORRUPTIONS["foot_slide"](frames)
        idx = m2.sampled_indices(n)
        r = retention([frames[i] for i in idx], [bad[i] for i in idx])
        assert r > 0.5, f"n={n} foot_slide 最差帧保留 {r:.2f}"

    # 守卫本身：全静止序列倒放抽帧后相同，必须被抓住
    still = [synth_frames(1)[0].copy() for _ in range(51)]
    assert m2.identical_after_sampling(still, m2.CORRUPTIONS["shuffle"](still))

    # 退化动作破坏（2026-12-16）：中段冻结 / 半周期 / 整段静止
    for n in (9, 34, 101):
        frames = synth_frames(n)
        assert m2.mean_motion(frames) >= m2.MOTION_THRESHOLD
        for name in ("segment_repeat", "half_cycle", "static_pose"):
            bad = m2.CORRUPTIONS[name](frames)
            assert len(bad) == n
            assert not m2.identical_after_sampling(frames, bad), \
                f"n={n} {name} 抽帧后与好样本相同"
        rep = m2.CORRUPTIONS["segment_repeat"](frames)
        start, end = n // 4, max(n // 4 + 1, 3 * n // 4)
        assert all(rep[i].tobytes() == frames[start].tobytes()
                   for i in range(start, end)), "segment_repeat 中段没冻住"
    # 近静止序列必须被动作闸门挡下（冻住待机不算坏）
    assert m2.mean_motion(still) < m2.MOTION_THRESHOLD

    # arc_break：有腾空时脚底压平；没腾空时原样返回（守卫会跳过）
    jumpy = []
    for i, lift in enumerate((0, 0, 10, 25, 10, 0)):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        for px in range(50, 74):
            for py in range(80 - lift, 120 - lift):
                im.putpixel((px, py), (200, 80, 60, 255))
        jumpy.append(im)
    flat = m2.CORRUPTIONS["arc_break"](jumpy)
    bottoms = [f.getchannel("A").getbbox()[3] for f in flat]
    assert len(set(bottoms)) == 1, f"arc_break 脚底没压平：{bottoms}"
    assert not m2.identical_after_sampling(jumpy, flat)
    grounded = synth_frames(9)
    assert m2.identical_after_sampling(
        grounded, m2.CORRUPTIONS["arc_break"](grounded)), \
        "arc_break 对贴地序列应原样返回"

    # segment_shuffle：段序轮换 [1,2,3]->[3,1,2]，帧数不变
    segs = []
    for c, ln in (((255, 0, 0, 255), 3), ((0, 255, 0, 255), 2), ((0, 0, 255, 255), 4)):
        seg = []
        for _ in range(ln):
            im = Image.new("RGBA", (8, 8), c)
            seg.append(im)
        segs.append(seg)
    out = combo.corrupt_segment_shuffle(segs)
    colors = [f.getpixel((0, 0)) for f in out]
    assert colors == [(0, 0, 255, 255)] * 4 + [(255, 0, 0, 255)] * 3 + [(0, 255, 0, 255)] * 2, colors

    # 分级严重度（2026-12-19 第十一轮）：arc_grade 抬升减半、
    # frame_grade / identity_grade 只动抽样命中的一帧
    graded = m2.CORRUPTIONS["arc_grade"](jumpy)
    g_bottoms = [f.getchannel("A").getbbox()[3] for f in graded]
    g_lift = max(g_bottoms) - min(g_bottoms)
    assert 8 <= g_lift <= 16, f"arc_grade 抬升应减半（25->约12），实测 {g_lift}"
    assert not m2.identical_after_sampling(jumpy, graded)
    assert not m2.identical_after_sampling(graded, flat), \
        "分级链第二级 arc_grade>arc_break 抽帧后不能相同"
    assert m2.identical_after_sampling(
        grounded, m2.CORRUPTIONS["arc_grade"](grounded)), \
        "arc_grade 对贴地序列应原样返回"
    for n in (6, 9, 34, 101):
        frames = synth_frames(n)
        idx = m2.sampled_indices(n)
        mid = idx[len(idx) // 2]
        for name in ("frame_grade", "identity_grade"):
            bad = m2.CORRUPTIONS[name](frames)
            changed = [i for i in range(n) if bad[i].tobytes() != frames[i].tobytes()]
            assert changed == [mid], f"n={n} {name} 应只动抽样中间帧 {mid}，实测 {changed}"
            assert not m2.identical_after_sampling(frames, bad), \
                f"n={n} {name} 抽帧后与好样本相同"
        # 链第二级：分级版与极端版抽帧后也不能相同
        fg = m2.CORRUPTIONS["frame_grade"](frames)
        fs = m2.CORRUPTIONS["frame_swap"](frames)
        assert not m2.identical_after_sampling(fg, fs), f"n={n} frame_grade 与 frame_swap 相同"
        ig = m2.CORRUPTIONS["identity_grade"](frames)
        idf = m2.CORRUPTIONS["identity_flicker"](frames)
        assert not m2.identical_after_sampling(ig, idf), f"n={n} identity_grade 与 identity_flicker 相同"

    print("OK：破坏函数抽帧后仍有效，foot_slide 不出画布，守卫与段序轮换正确，分级链三档可分")


if __name__ == "__main__":
    main()
