"""回归测试：帧必须按数字排。跑法：py training/test_frame_order.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frame_order import frame_paths


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for i in range(101):  # Slash2 是 101 帧，覆盖三位数
            (folder / f"frame_{i}.png").touch()
        (folder / "notes.txt").touch()
        got = [p.name for p in frame_paths(folder)]
        want = [f"frame_{i}.png" for i in range(101)]
        assert got == want, f"顺序不对：{got[:15]}"
    print("OK：101 帧按数字顺序排列")


if __name__ == "__main__":
    main()
