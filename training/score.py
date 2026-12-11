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


def load_judge(model_path: str):
    """加载检查点，返回 (model, ckpt, device)。供 score_test.py 复用。"""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Judge(vocab_size=len(ckpt["vocab"])).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt, device


def calibrated_total(raw: float, ckpt: dict, calib=None) -> float:
    """原始分 -> 校准后的 0-100 分。calib 是 (好均值, 坏均值)，
    来自检查点里的 "calib" 或 --calib 参数。没有校准参数时退回
    普通 sigmoid。校准后好样本约 90 分、坏样本约 10 分。
    之所以需要校准：排序损失不管绝对值，原始分整体漂移很正常，
    这轮好 -19.59、坏 -40.88，不校准的话 sigmoid 全压成 0.0。"""
    if calib is None:
        calib = ckpt.get("calib")
    if calib is None:
        return float(to_score(torch.tensor([raw]))[0])
    g, b = calib["good_raw"], calib["bad_raw"]
    mid, scale = (g + b) / 2, max((g - b) / 4.4, 1e-6)
    return float(torch.sigmoid(torch.tensor((raw - mid) / scale))) * 100


def score_frames(model, ckpt, device, frames: torch.Tensor,
                 action: str, fps: float = 8.0, calib=None) -> dict:
    """给一组帧打分。frames: (T, 3, 128, 128)。返回总分/分项/最差帧/诊断。"""
    specs = ckpt["specs"]
    spec_ids = tokenize_spec(specs[action], ckpt["vocab"]).unsqueeze(0)
    spec_mask = spec_ids != 0
    mask = torch.ones(1, frames.shape[0], dtype=torch.bool)
    fps_t = torch.tensor([fps])
    with torch.no_grad():
        out = model(frames.unsqueeze(0).to(device), mask.to(device),
                    spec_ids.to(device), spec_mask.to(device), fps_t.to(device))
    total_raw = float(out["total"][0])
    total = calibrated_total(total_raw, ckpt, calib)
    dims = {d: float(v) for d, v in zip(ckpt["dims"], to_score(out["dims"][0]))}
    wf, wd, text = diagnose(out)[0]
    return {"total": total, "total_raw": total_raw, "dims": dims,
            "worst_frame": wf, "worst_dim": wd, "diagnosis": text}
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
    ap.add_argument("--action", required=True, help="idle / walk / jump / run / attack")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--calib", help="手动校准参数，好坏原始分均值，形如 -19.59,-40.88。"
                    "检查点里没有 calib 时用；训练时自查打印的两个数就是。")
    args = ap.parse_args()

    if bool(args.frames) == bool(args.strip):
        raise SystemExit("二选一：--frames 帧目录，或 --strip 精灵条 + --n-frames。")

    model, ckpt, device = load_judge(args.model)
    specs = ckpt["specs"]
    if args.action not in specs:
        raise SystemExit(f"动作 {args.action!r} 不在检查点里，可选：{sorted(specs)}")

    frames = load_candidate(
        Path(args.frames) if args.frames else None,
        Path(args.strip) if args.strip else None, args.n_frames)
    calib = None
    if args.calib:
        g, b = args.calib.split(",")
        calib = {"good_raw": float(g), "bad_raw": float(b)}
    r = score_frames(model, ckpt, device, frames, args.action, args.fps, calib)

    print(f"动作：{args.action}（{specs[args.action]}）  帧数：{frames.shape[0]}")
    print(f"总分：{r['total']:.1f} / 100（原始分 {r['total_raw']:.2f}，未见过的数据上总分常被压到 0 或 100，原始分更能看出差距）")
    for d in ckpt["dims"]:
        print(f"  {DIM_ZH[d]:6s} {r['dims'][d]:.1f}")
    print(f"最差帧：第 {r['worst_frame'] + 1} 帧（{DIM_ZH[r['worst_dim']]}最低）")
    print(f"诊断：{r['diagnosis']}")


if __name__ == "__main__":
    main()
