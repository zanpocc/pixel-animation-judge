"""回归测试：分级配对链的加载与逐帧背景增广（2026-12-19 第十一轮）。

坑：PairDataset 此前把好样本写死为 frames/，pairs.json 的
good 字段不生效——分级链第二级（arc_grade > arc_break）
会被读成 good>arc_break 的重复对，分级信号静默丢失。
本测试在临时目录造一组最小数据，验证 good 字段被真正加载；
同时验证 bg_augment 逐帧模式下各帧背景互不相同、角色像素
不被改动，且 CORRUPTION_TO_DIM 覆盖全部破坏名。

需要 torch。跑法（仓库根目录）：
  py training/test_graded_pairs.py
"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from PIL import Image

from judge_model import CORRUPTION_TO_DIM, build_vocab
from train_judge import PairDataset, bg_augment

ROOT = Path(__file__).resolve().parent.parent


def make_frames(folder: Path, color, n=6, y0=60):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        for px in range(50 + i, 74 + i):
            for py in range(y0, y0 + 50):
                im.putpixel((px, py), color)
        im.save(folder / f"frame_{i}.png")


def main() -> None:
    # 破坏名映射完整：m2-dataset 的每个破坏在 CORRUPTION_TO_DIM 里都有维度
    import importlib.util
    spec = importlib.util.spec_from_file_location("m2_dataset", ROOT / "data" / "m2-dataset.py")
    m2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m2)
    missing = set(m2.CORRUPTIONS) - set(CORRUPTION_TO_DIM)
    assert not missing, f"CORRUPTION_TO_DIM 缺破坏名：{missing}"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        g = root / "jump-test-group"
        make_frames(g / "frames", (200, 80, 60, 255), y0=60)
        # arc_grade 与 frames 同色但整体下移 5px：像素可区分，
        # 才能断言链第二级的好方真的来自 arc_grade 目录。
        make_frames(g / "corrupted" / "arc_grade", (200, 80, 60, 255), y0=65)
        make_frames(g / "corrupted" / "arc_break", (60, 80, 200, 255), y0=70)
        (g / "meta.json").write_text(json.dumps({"action": "jump"}), encoding="utf-8")
        (g / "pairs.json").write_text(json.dumps([
            {"good": "frames", "bad": "corrupted/arc_grade",
             "corruption": "arc_grade", "n_frames": 6},
            {"good": "corrupted/arc_grade", "bad": "corrupted/arc_break",
             "corruption": "arc_break", "n_frames": 6},
        ]), encoding="utf-8")
        ds = PairDataset(root, build_vocab(), max_frames=16)
        assert len(ds) == 2, f"应加载 2 对，实测 {len(ds)}"
        # 链第二级的好方必须来自 arc_grade 目录：与第一对的好方
        # （frames）逐像素不同（下移 5px），且坏方为蓝色 arc_break。
        g1, b1, corr1, _ = ds.pairs[0]
        g2, b2, corr2, _ = ds.pairs[1]
        assert corr1 == "arc_grade" and corr2 == "arc_break"
        assert not torch.equal(g1, g2), "链第二级好方与 frames 相同，good 字段未生效"
        assert torch.equal(g2, b1), "链第二级好方应等于第一级的坏方（arc_grade）"
        # 通道均值只在角色像素上比（整帧均值被黑背景稀释到 0.04 量级）
        def char_chan(t, c):
            m = t.abs().sum(dim=1) > 0.01
            return t[:, c][m].mean()
        assert char_chan(b2, 2) > char_chan(g2, 2) + 0.2, "链第二级坏方不是 arc_break 目录"

    # bg_augment：角色像素不被改动；多次抽样应出现逐帧不同背景
    frames = torch.zeros(6, 3, 128, 128)
    frames[:, :, 60:110, 50:74] = torch.tensor([0.8, 0.3, 0.2]).view(1, 3, 1, 1)
    char_mask = frames.abs().sum(dim=1, keepdim=True) > 0.01
    saw_per_frame = False
    for seed in range(40):
        out = bg_augment(frames.clone(), random.Random(seed))
        assert torch.allclose(out[char_mask.expand_as(out)],
                              frames[char_mask.expand_as(out)]), \
            f"seed={seed} 角色像素被背景增广改动"
        bg0 = out[0][:, 0, 0]
        if any(not torch.allclose(out[i][:, 0, 0], bg0) for i in range(1, 6)):
            saw_per_frame = True
    assert saw_per_frame, "40 次抽样从未出现逐帧不同背景，逐帧模式没生效"

    print("OK：分级链 good 字段生效，破坏映射完整，逐帧背景增广不伤角色像素")


if __name__ == "__main__":
    main()
