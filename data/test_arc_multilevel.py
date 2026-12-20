"""多级弧线链回归测试（2026-12-20 第十二轮备包）。

不依赖 torch：本地环境没有 torch 时也能跑。覆盖三件事：
1. arc_grade75/arc_grade/arc_grade25 把脚底高度差压到
   目标比例（0.75/0.5/0.25，±1px 取整容差），且链单调；
2. 相邻档位抽帧后不相同（identical_after_sampling 守卫
   不误杀），平序列则原样返回、守卫能识别；
3. CORRUPTIONS 的每个破坏名都在 judge_model.py 的
   CORRUPTION_TO_DIM 里有映射（静态解析，不导入 torch）。

用法：python3 data/test_arc_multilevel.py
"""
import importlib.util
import re
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent


def load_m2():
    spec = importlib.util.spec_from_file_location(
        "m2_dataset", HERE / "m2-dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_jump(lifts, size=128, base=110, w=20, h=40):
    frames = []
    for lift in lifts:
        f = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        bottom = base - lift
        for y in range(bottom - h, bottom):
            for x in range(50, 50 + w):
                f.putpixel((x, y), (200, 60, 60, 255))
        frames.append(f)
    return frames


def lift_range(frames):
    bottoms = []
    for f in frames:
        bbox = f.getchannel("A").getbbox()
        bottoms.append(bbox[3] if bbox else f.size[1])
    return max(bottoms) - min(bottoms)


def main():
    m2 = load_m2()
    lifts = [0, 8, 16, 24, 32, 24, 12, 0]
    frames = make_jump(lifts)
    assert lift_range(frames) == 32, lift_range(frames)

    levels = [("arc_grade75", 24), ("arc_grade", 16), ("arc_grade25", 8)]
    graded = {}
    for name, target in levels:
        out = m2.CORRUPTIONS[name](frames)
        r = lift_range(out)
        assert abs(r - target) <= 1, f"{name} 高度差 {r}，目标 {target}"
        graded[name] = out

    # 链单调：原样 > 0.75 > 0.5 > 0.25 > 贴地
    ranges = [lift_range(frames)] + [lift_range(graded[n]) for n, _ in levels]
    ranges.append(lift_range(m2.CORRUPTIONS["arc_break"](frames)))
    assert ranges == sorted(ranges, reverse=True) and ranges[-1] == 0, ranges

    # 相邻档位抽帧后不相同
    chain = [frames, graded["arc_grade75"], graded["arc_grade"],
             graded["arc_grade25"], m2.CORRUPTIONS["arc_break"](frames)]
    for a, b in zip(chain, chain[1:]):
        assert not m2.identical_after_sampling(a, b), "相邻档位抽帧后相同"

    # 平序列：原样返回，守卫识别为相同
    flat = make_jump([0] * 8)
    out = m2.CORRUPTIONS["arc_grade75"](flat)
    assert m2.identical_after_sampling(flat, out)

    # 小抬升（8px）：0.75 档峰值差 2px，像素仍不同（守卫放行），
    # 但教学信号弱——生成侧靠守卫与审计计数兜底，这里只记录行为。
    small = make_jump([0, 2, 4, 6, 8, 6, 4, 0])
    out = m2.CORRUPTIONS["arc_grade75"](small)
    assert lift_range(out) == 6, lift_range(out)
    assert not m2.identical_after_sampling(small, out)

    # CORRUPTION_TO_DIM 静态覆盖检查
    jm = (HERE.parent / "training" / "judge_model.py").read_text(encoding="utf-8")
    block = jm.split("CORRUPTION_TO_DIM = {", 1)[1].split("\n}", 1)[0]
    mapped = set(re.findall(r'"(\w+)":', block))
    missing = set(m2.CORRUPTIONS) - mapped
    assert not missing, f"CORRUPTION_TO_DIM 缺破坏名：{missing}"

    print("test_arc_multilevel: ALL PASS "
          f"(ranges={ranges}, corruptions={len(m2.CORRUPTIONS)})")


if __name__ == "__main__":
    sys.exit(main())
