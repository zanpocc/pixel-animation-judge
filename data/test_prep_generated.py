"""prep_generated 的合成测试：造一条假精灵条，验证切帧/对齐/吸附。

跑法：py data/test_prep_generated.py
"""
import importlib.util
import tempfile
from pathlib import Path

from PIL import Image

spec = importlib.util.spec_from_file_location(
    "prep_generated", Path(__file__).with_name("prep_generated.py"))
pg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pg)


def make_strip(path: Path) -> None:
    # 4 帧，每帧 128x128：角色方块脚底都在 y=110，颜色带一点噪声。
    strip = Image.new("RGBA", (512, 128), (0, 0, 0, 0))
    for i in range(4):
        x0 = i * 128 + 44
        for y in range(50, 110):
            for x in range(x0, x0 + 40):
                strip.putpixel((x, y), (47, 134, 220, 255))  # 接近 #2E86DE
        for y in range(40, 50):
            for x in range(x0 + 10, x0 + 30):
                strip.putpixel((x, y), (92, 58, 41, 255))  # 接近 #5B3A29
    strip.save(path)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        strip = Path(td) / "strip.png"
        make_strip(strip)
        out = Path(td) / "frames"
        report = pg.prep(strip, 4, out)
        assert len(report) == 4, report
        for i in range(4):
            f = Image.open(out / f"frame_{i}.png")
            assert f.size == (64, 64), f.size
            colors = {c for c in f.convert("RGBA").getdata() if c[3] == 255}
            assert colors <= {(*c, 255) for c in pg.PALETTE}, colors
        baselines = {r["baseline_y"] for r in report}
        assert len(baselines) == 1, f"脚底基线应一致，实际 {baselines}"
        try:
            pg.slice_strip(Image.new("RGBA", (501, 128)), 4)
            raise AssertionError("宽度不可整除时应报错")
        except SystemExit:
            pass
    print("OK：切帧 4 帧、64x64、颜色全吸附到调色板、脚底基线一致、不可整除时明确报错")


if __name__ == "__main__":
    main()
