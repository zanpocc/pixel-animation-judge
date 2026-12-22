#!/usr/bin/env python3
"""--preserve-mode equal 量级回归测试（不依赖 torch）。

2026-12-22 审计发现：equal 分支曾把分项除以 100 再算 smooth L1，
但训练里分项是原始 logit 量级（约 -2.8..2.8，0-100 是打分时
sigmoid 校准的）。除以 100 后每维梯度比 hinge 弱 4400-27000 倍，
等于删掉保持项而非相等锚，第十三轮单变量归因会被污染。

本测试用解析梯度锁住量级：原始量级 smooth L1（beta=1，均值于
其余 4 维）在 diff=0.5 时每维梯度应与 hinge 同量级（比值 < 3），
且源码 equal 分支不得再出现除以 100。直接运行：
python3 test_preserve_equal.py
"""
import math
from pathlib import Path


def hinge_grad(diff):
    """坏样本其余分项低于好样本 diff（原始量级）时，
    ranking_loss(ob, og) 对 ob 每维的梯度幅值（均值于 4 维）。"""
    return 1.0 / (1.0 + math.exp(-diff)) / 4.0


def equal_grad(diff, scale=1.0):
    """smooth_l1(ob*scale, og*scale) 对 ob 每维的梯度幅值。"""
    x = diff * scale
    d = x if abs(x) < 1.0 else math.copysign(1.0, x)  # beta=1
    return abs(d) * scale / 4.0


def main():
    for diff in (0.2, 0.5, 1.0, 2.0):
        ratio = hinge_grad(diff) / equal_grad(diff)
        assert ratio < 3.0, (diff, ratio)
    # 旧写法（除以 100）必须被判为量级错误，证明测试有分辨力
    assert hinge_grad(0.5) / equal_grad(0.5, scale=0.01) > 1000.0
    src = Path(__file__).with_name("train_judge.py").read_text(encoding="utf-8")
    branch = src.split('preserve_mode == "equal"')[1].split("else:")[0]
    assert "/ 100" not in branch, "equal 分支又出现除以 100"
    print("test_preserve_equal: ALL PASS",
          {d: round(hinge_grad(d) / equal_grad(d), 2)
           for d in (0.2, 0.5, 1.0, 2.0)})


if __name__ == "__main__":
    main()
