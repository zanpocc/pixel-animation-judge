"""训练 Judge v1：成对排序。

数据格式：--data-dir 下有若干组，每组一个目录，里面是
  frames/frame_*.png            好样本
  corrupted/<破坏类型>/frame_*.png   坏样本
  pairs.json                    由 data/m2-dataset.py 生成

损失：Bradley-Terry 成对排序。好样本总分要高于坏样本；
同时坏样本的破坏类型对应的分项也要排在好样本之后。
（比如 scale_jitter 那组，consistency 分项好 > 坏。）

用法（先用 m2-dataset.py 从好样本生成坏样本）：
  py training/train_judge.py --data-dir data/samples --epochs 20 --batch-size 8
  py training/train_judge.py --data-dir data/samples --smoke   # 只跑 1 个 batch 验证流程
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from judge_model import CORRUPTION_TO_DIM, DIMS, Judge

ACTIONS = {"idle": 0, "walk": 1, "jump": 2}


def load_frames(folder: Path) -> torch.Tensor:
    imgs = sorted(folder.glob("frame_*.png"))
    arr = []
    for p in imgs:
        im = Image.open(p).convert("RGB").resize((128, 128), Image.NEAREST)
        t = torch.from_numpy(__import__("numpy").array(im)).permute(2, 0, 1).float() / 255.0
        arr.append(t)
    return torch.stack(arr)  # (T, 3, 128, 128)


class PairDataset(Dataset):
    def __init__(self, root: Path):
        self.pairs = []
        for group in sorted(root.iterdir()):
            if not group.is_dir():
                continue
            pj = group / "pairs.json"
            if not pj.exists():
                continue
            good = load_frames(group / "frames")
            action = ACTIONS.get(group.name.split("-")[0], 0)
            for pair in json.loads(pj.read_text(encoding="utf-8")):
                bad = load_frames(group / pair["bad"])
                self.pairs.append((good, bad, pair["corruption"], action))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def collate(batch):
    t_max = max(max(g.shape[0], b.shape[0]) for g, b, _, _ in batch)
    def pad(frames):
        t = frames.shape[0]
        out = torch.zeros(t_max, 3, 128, 128)
        out[:t] = frames
        mask = torch.zeros(t_max, dtype=torch.bool)
        mask[:t] = True
        return out, mask
    goods, bads, corrs, acts = zip(*batch)
    g, gm = zip(*[pad(x) for x in goods])
    b, bm = zip(*[pad(x) for x in bads])
    return (torch.stack(g), torch.stack(gm), torch.stack(b), torch.stack(bm),
            list(corrs), torch.tensor(acts))


def ranking_loss(good: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    return F.softplus(-(good - bad)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="training/judge_v1.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = PairDataset(Path(args.data_dir))
    if len(ds) == 0:
        raise SystemExit(f"{args.data_dir} 里没有成对数据，先用 data/m2-dataset.py 生成。")
    print(f"成对样本：{len(ds)} 组，设备：{device}")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model = Judge().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    for ep in range(args.epochs):
        model.train()
        # 注意：这里打印的是每批的平均 loss（总分项 + 分项），不是全 epoch 的和。
        # 随机水平大约是 3.5/批（总分 0.69 + 每样本 0.5×0.69 的分项，共 8 个样本）。
        tot = tot_total = tot_dim = n_batches = 0
        for g, gm, b, bm, corrs, acts in dl:
            g, gm, b, bm, acts = g.to(device), gm.to(device), b.to(device), bm.to(device), acts.to(device)
            fps = torch.full((g.shape[0],), args.fps, device=device)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                og = model(g, gm, acts, fps)
                ob = model(b, bm, acts, fps)
                loss_total = ranking_loss(og["total"], ob["total"])
                loss_dim = torch.zeros((), device=device)
                for i, c in enumerate(corrs):
                    d = DIMS.index(CORRUPTION_TO_DIM[c])
                    loss_dim = loss_dim + 0.5 * ranking_loss(og["dims"][i, d], ob["dims"][i, d])
                loss = loss_total + loss_dim
            opt.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot += loss.item()
            tot_total += loss_total.item()
            tot_dim += loss_dim.item()
            n_batches += 1
            if args.smoke:
                break
        print(f"epoch {ep + 1}/{args.epochs}  loss {tot / n_batches:.3f} "
              f"(总分 {tot_total / n_batches:.3f} + 分项 {tot_dim / n_batches:.3f})")
        if args.smoke:
            break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "dims": DIMS}, args.out)
    print(f"已保存：{args.out}")

    # 快速自查：好样本总分应高于坏样本。按破坏类型逐组打印，
    # 这样能看出哪种破坏被识破了、哪种没分开。
    # 注意：排序损失只管好坏相对大小，不管绝对值，所以原始分整体漂移
    # 很正常；必须用原始分比大小。0-100 的分是 sigmoid(原始分)，原始分
    # 一旦漂到 -10 以下就全压成 0.0，看不出区别，只作参考。
    model.eval()
    with torch.no_grad():
        g, gm, b, bm, corrs, acts = next(iter(dl))
        fps = torch.full((g.shape[0],), args.fps, device=device)
        og = model(g.to(device), gm.to(device), acts.to(device), fps)
        ob = model(b.to(device), bm.to(device), acts.to(device), fps)
        from judge_model import to_score
        good_raw = [float(x) for x in og["total"]]
        bad_raw = [float(x) for x in ob["total"]]
        good_s = [round(float(x), 1) for x in to_score(og["total"])]
        bad_s = [round(float(x), 1) for x in to_score(ob["total"])]
        correct = sum(1 for a, b in zip(good_raw, bad_raw) if a > b)
        import statistics
        print(f"成对准确率（按原始分）：{correct}/{len(good_raw)} 组好样本分高于坏样本")
        print(f"原始分均值：好 {statistics.fmean(good_raw):.2f}，坏 {statistics.fmean(bad_raw):.2f}")
        for c, a, b, sa, sb in zip(corrs, good_raw, bad_raw, good_s, bad_s):
            print(f"  {c:14s} 好 {a:6.2f}（{sa:5.1f}）  坏 {b:6.2f}（{sb:5.1f}）  {'分开' if a > b else '没分开'}")


if __name__ == "__main__":
    main()
