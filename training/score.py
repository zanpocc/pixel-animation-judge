"""给一组候选动画打分：Judge v1 的推理脚本。

用法：
  py training/score.py --model training/judge_v1.pt --frames <帧目录> --action walk
  py training/score.py --model training/judge_v1.pt --strip <横条图> --n-frames 8 --action walk

帧目录里放 frame_*.png（比如切好的候选动画）；横条图是一张横向
拼好的精灵条，会按帧数等分切开。动作名必须是 ACTION_SPECS 里
有的（idle / walk / jump / run），说明文本存在检查点里。

输出四样东西：总分（0-100）、5 个分项分、最差帧、一句话诊断。
总分是现在最可信的；分项归因还不太准（见下），诊断文本只作参考。

注意：分项分目前的监督很弱——每对样本只约束了被破坏的那一项，
其他项没有约束，所以坏样本上经常是 physics 最低，不管真正被
破坏的是哪一项。想让诊断说准原因，需要再加一项“未被破坏的分项
不应该变差”的约束，那是下一步的改进，不是现在这版能给的。
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from judge_model import DIM_ZH, Judge, diagnose, to_score, tokenize_spec
from train_judge import load_frames


def load_candidate(frames_dir: Path = None, strip: Path = None,
                   n_frames: int = 0) -> torch.Tensor:
    """候选动画 -> (T, 3, 128, 128)，与训练时同一套归一化。"""
    if frames_dir is not None:
        return load_frames(frames_dir)
    im = Image.open(strip).convert("RGB")
    w, h = im.size
    fw = w // n_frames
    arr = []
    for i in range(n_frames):
        f = im.crop((i * fw, 0, (i + 1) * fw, h)).resize((128, 128), Image.NEAREST)
        arr.append(torch.from_numpy(__import__("numpy").array(f)).permute(2, 0, 1).float() / 255.0)
    return torch.stack(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="training/judge_v1.pt")
    ap.add_argument("--frames", help="帧目录，里面是 frame_*.png")
    ap.add_argument("--strip", help="横向精灵条图片，与 --n-frames 合用")
    ap.add_argument("--n-frames", type=int, default=0)
    ap.add_argument("--action", required=True, help="idle / walk / jump / run")
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()

    if bool(args.frames) == bool(args.strip):
        raise SystemExit("二选一：--frames 帧目录，或 --strip 精灵条 + --n-frames。")

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    specs = ckpt["specs"]
    vocab = ckpt["vocab"]
    if args.action not in specs:
        raise SystemExit(f"动作 {args.action!r} 不在检查点里，可选：{sorted(specs)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Judge(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    frames = load_candidate(
        Path(args.frames) if args.frames else None,
        Path(args.strip) if args.strip else None, args.n_frames)
    spec_ids = tokenize_spec(specs[args.action], vocab).unsqueeze(0)
    spec_mask = spec_ids != 0
    mask = torch.ones(1, frames.shape[0], dtype=torch.bool)
    fps = torch.tensor([args.fps])

    with torch.no_grad():
        out = model(frames.unsqueeze(0).to(device), mask.to(device),
                    spec_ids.to(device), spec_mask.to(device), fps.to(device))
    total = float(to_score(out["total"])[0])
    dims = {d: float(v) for d, v in zip(ckpt["dims"], to_score(out["dims"][0]))}
    wf, wd, text = diagnose(out)[0]

    print(f"动作：{args.action}（{specs[args.action]}）  帧数：{frames.shape[0]}")
    print(f"总分：{total:.1f} / 100")
    for d in ckpt["dims"]:
        print(f"  {DIM_ZH[d]:6s} {dims[d]:.1f}")
    print(f"最差帧：第 {wf + 1} 帧（{DIM_ZH[wd]}最低）")
    print(f"诊断：{text}")


if __name__ == "__main__":
    main()
