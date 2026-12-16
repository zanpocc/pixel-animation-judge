"""帧文件排序：必须按 frame_<数字>.png 的数字排，不能按文件名排。

按文件名字典序排，frame_10 会排在 frame_2 前面，超过 10 帧的
序列顺序就全乱了（2026-12-12 发现：60 组里 35 组超过 10 帧，
包括 Knight 待机 51 帧、Slash2 101 帧）。训练和打分共用
load_frames，所以两边一起中招：模型学的是打乱的顺序，
score.py 报的"最差帧"编号也对不上真实帧。
"""
import re
from pathlib import Path

_FRAME_RE = re.compile(r"frame_(\d+)\.png$")


def frame_paths(folder: Path) -> list:
    """folder 下 frame_*.png 按帧号数字升序返回。"""
    paths = [p for p in folder.glob("frame_*.png") if _FRAME_RE.search(p.name)]
    return sorted(paths, key=lambda p: int(_FRAME_RE.search(p.name).group(1)))
