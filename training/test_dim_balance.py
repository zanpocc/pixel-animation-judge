#!/usr/bin/env python3
"""--dim-balance 权重计算的回归测试（不依赖 torch）。

第十一轮 2555 对的维度分布实测：readability 1081、consistency 866、
physics 263、loop 191、style 154。逆频加权后每维度有效份额应相等，
且逐对权重均值为 1。直接运行：python3 test_dim_balance.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# train_judge 顶层 import torch，本机无 torch 时用桩模块顶替，
# 只测纯 Python 的权重函数。
import types


class _Stub(types.ModuleType):
    def __getattr__(self, item):
        return object


for name in ("torch", "torch.nn", "torch.nn.functional", "torch.utils",
             "torch.utils.data", "PIL", "PIL.Image"):
    sys.modules.setdefault(name, _Stub(name))
# 显式挂父子关系，否则桩的 __getattr__ 会让 import 拿到 object
sys.modules["torch"].nn = sys.modules["torch.nn"]
sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
sys.modules["torch"].utils = sys.modules["torch.utils"]
sys.modules["torch.utils"].data = sys.modules["torch.utils.data"]
sys.modules["PIL"].Image = sys.modules["PIL.Image"]

from judge_model import CORRUPTION_TO_DIM, DIMS  # noqa: E402
from train_judge import dim_balance_weights  # noqa: E402


def main():
    counts = {"readability": 1081, "consistency": 866, "physics": 263,
              "loop": 191, "style": 154}
    dim_to_corr = {}
    for corr, dim in CORRUPTION_TO_DIM.items():
        dim_to_corr.setdefault(dim, corr)
    meta = []
    for dim, n in counts.items():
        meta += [("g", "jump", dim_to_corr[dim])] * n
    w = dim_balance_weights(meta)
    assert set(w) == set(DIMS), w
    # 逐对权重均值 = 1
    mean_w = sum(w[CORRUPTION_TO_DIM[c]] for _, _, c in meta) / len(meta)
    assert abs(mean_w - 1.0) < 1e-9, mean_w
    # 每维度有效份额相等（各 20%）
    total = sum(w[d] * counts[d] for d in DIMS)
    for d in DIMS:
        share = w[d] * counts[d] / total
        assert abs(share - 0.2) < 1e-9, (d, share)
    # 稀有维度权重更高
    assert w["style"] > w["physics"] > w["readability"], w
    print("test_dim_balance: ALL PASS", {d: round(w[d], 3) for d in DIMS})


if __name__ == "__main__":
    main()
