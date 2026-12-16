"""回归测试：打分预处理必须和训练数据落盘的归一化一致。

2026-12-12 发现 score.py 的精灵条路径是 convert RGB 后直接
拉伸到 128x128：白底不去、非方形帧格被拉变形。训练帧全是
data/m2-dataset.py 的 normalize 产物（去底 + 等比补边），两边
不一致会让第一次生成测试的分数失真。本测试只依赖 PIL：
跑法：py training/test_frame_prep.py
"""
import importlib.util
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from frame_prep import normalize_frame


def load_m2():
    script = Path(__file__).parent.parent / "data" / "m2-dataset.py"
    spec = importlib.util.spec_from_file_location("m2_dataset", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_white_bg_frame() -> Image.Image:
    """70x80 白底帧：深色轮廓围住一块白肚皮，模拟生成图常见形态。"""
    im = Image.new("RGBA", (70, 80), (255, 255, 255, 255))
    px = im.load()
    for y in range(20, 60):
        for x in range(20, 50):
            px[x, y] = (30, 30, 30, 255)  # 角色身体（深色轮廓块）
    for y in range(30, 50):
        for x in range(28, 42):
            px[x, y] = (255, 255, 255, 255)  # 被轮廓围住的白肚皮
    return im


def main() -> None:
    m2 = load_m2()

    # 1) 白底非方形帧：角落去底、白肚皮保留、比例不拉伸
    out = normalize_frame(synthetic_white_bg_frame())
    assert out.size == (128, 128), out.size
    px = out.load()
    assert px[0, 0][3] == 0 and px[127, 127][3] == 0, "白底没去掉"
    bbox = out.getchannel("A").getbbox()
    assert bbox is not None
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # 原角色块 30x40（宽高比 0.75），等比缩放后应保持约 0.75，
    # 拉伸成方形会变成 1.0
    assert abs(bw / bh - 0.75) < 0.05, f"比例被拉伸了：{bw}x{bh}"
    cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
    assert px[cx, cy][:3] == (255, 255, 255) and px[cx, cy][3] == 255, \
        "被轮廓围住的白肚皮被误删了"

    # 2) 与训练侧 m2.normalize 逐像素一致（防两边改漂移）
    for frame in (synthetic_white_bg_frame(),
                  Image.new("RGBA", (64, 64), (0, 0, 0, 0)),
                  Image.new("RGBA", (96, 32), (255, 255, 255, 255))):
        a = normalize_frame(frame.copy()).tobytes()
        b = m2.normalize(frame.copy()).tobytes()
        assert a == b, "frame_prep 与 m2-dataset 的 normalize 不一致"

    # 3) 已归一化的 128 透明帧是恒等操作（训练数据不受影响）
    done = normalize_frame(synthetic_white_bg_frame())
    again = normalize_frame(done.copy())
    assert again.tobytes() == done.tobytes(), "对已归一化帧不是恒等操作"

    print("OK：去底保留白肚皮、比例不拉伸、与训练侧 normalize 逐像素一致")


if __name__ == "__main__":
    main()
