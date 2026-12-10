"""生成一份假的好样本，只用来验证训练流程能不能跑通，不代表真实质量。

画一个极简像素小人（方块头、身体、腿、红围巾），4 帧待机：
身体上下浮动 1 px，围巾尾巴轻微摆动，脚不动。
再调用 data/m2-dataset.py 的破坏函数生成 5 组坏样本和 pairs.json。

用法：py training/make_smoke_data.py
生成：data/samples/smoke-idle/
"""
import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
spec = importlib.util.spec_from_file_location("m2_dataset", ROOT / "data" / "m2-dataset.py")
m2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m2)

OUT = ROOT / "data" / "samples" / "smoke-idle"


def draw_frame(breathe: int, scarf_tip: int) -> Image.Image:
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # 头（棕发 + 脸）
    d.rectangle([24, 8 + breathe, 40, 24 + breathe], fill=(91, 58, 41, 255))
    d.rectangle([26, 16 + breathe, 40, 28 + breathe], fill=(242, 194, 155, 255))
    d.rectangle([36, 20 + breathe, 38, 22 + breathe], fill=(0, 0, 0, 255))
    # 围巾：绕颈 + 尾巴垂在胸前
    d.rectangle([24, 28 + breathe, 40, 32 + breathe], fill=(228, 87, 46, 255))
    d.rectangle([34, 32 + breathe, 38, 44 + breathe + scarf_tip], fill=(228, 87, 46, 255))
    # 身体（蓝外套）、腿、鞋
    d.rectangle([24, 32 + breathe, 40, 48 + breathe], fill=(46, 134, 222, 255))
    d.rectangle([26, 48, 32, 58], fill=(27, 58, 92, 255))
    d.rectangle([34, 48, 40, 58], fill=(27, 58, 92, 255))
    d.rectangle([24, 58, 32, 60], fill=(51, 51, 51, 255))
    d.rectangle([34, 58, 42, 60], fill=(51, 51, 51, 255))
    return im


def main():
    frames = [draw_frame(b, s) for b, s in [(0, 0), (1, 1), (0, 0), (1, -1)]]
    good = [m2.normalize(f) for f in frames]
    good_dir = OUT / "frames"
    good_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(good):
        f.save(good_dir / f"frame_{i}.png")
    pairs = []
    for name, fn in m2.CORRUPTIONS.items():
        bad = [m2.normalize(f) for f in fn(good)]
        bad_dir = OUT / "corrupted" / name
        bad_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(bad):
            f.save(bad_dir / f"frame_{i}.png")
        pairs.append({"good": "frames", "bad": f"corrupted/{name}",
                      "corruption": name, "n_frames": len(good)})
    (OUT / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"假样本已生成：{OUT}，1 组好样本对 5 组坏样本")


if __name__ == "__main__":
    main()
