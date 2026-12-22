"""训练 Judge v1：成对排序。

数据格式：--data-dir 下有若干组，每组一个目录，里面是
  frames/frame_*.png            好样本
  corrupted/<破坏类型>/frame_*.png   坏样本
  pairs.json                    由 data/m2-dataset.py 生成

损失：Bradley-Terry 成对排序。好样本总分要高于坏样本；
同时坏样本的破坏类型对应的分项也要排在好样本之后。
（比如 scale_jitter 那组，consistency 分项好 > 坏。）
另外还有一项“保持”损失：没被破坏的分项，坏样本不该比好样本
更差——只约束被破坏的那一项时，其他分项自由漂移，诊断时
“物理合理”会变成万能背锅项（实测：5 种破坏的最差分项全是
physics）。保持项用 hinge，只罚“变差”，不罚“变好”，也不用
均方误差硬拉相等（比如 shuffle 也可能轻微影响 loop）。

动作条件是文本：每组从 meta.json（没有就从文件夹名前缀）
读动作名，到 judge_model.py 的 ACTION_SPECS 里取一句中文说明，
字级编码后喂给模型。新动作只要在 ACTION_SPECS 里加一句说明，
数据组名用 <动作>-来源-角色，就能一起训练。

用法（先用 m2-dataset.py 从好样本生成坏样本）：
  py training/train_judge.py --data-dir data/samples --epochs 20 --batch-size 16
  py training/train_judge.py --data-dir data/samples --smoke   # 只跑 1 个 batch 验证流程
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from frame_order import frame_paths
from frame_prep import normalize_frame
from judge_model import (ACTION_SPECS, CORRUPTION_TO_DIM, DIMS, Judge,
                         build_vocab, tokenize_spec)


def load_frames(folder: Path, max_frames: int = 0) -> torch.Tensor:
    # 按帧号数字排，不能按文件名排：字典序下 frame_10 在 frame_2 前面，
    # 超过 10 帧的序列顺序会全乱（见 frame_order.py）。
    imgs = frame_paths(folder)
    if not imgs:
        raise SystemExit(f"{folder} 里没有 frame_<数字>.png，帧目录是不是指错了？")
    arr = []
    for p in imgs:
        # 与训练数据落盘同一套归一化（去纯色底 + 等比补边，见
        # frame_prep.py）。训练帧已是 128x128 透明底，归一化是恒等
        # 操作；候选帧是白底或非方形时，这里把它们拉回训练分布，
        # 不让预处理差异冒充动画缺陷。
        im = normalize_frame(Image.open(p)).convert("RGB")
        t = torch.from_numpy(__import__("numpy").array(im)).permute(2, 0, 1).float() / 255.0
        arr.append(t)
    frames = torch.stack(arr)  # (T, 3, 128, 128)
    # 长序列均匀抽帧：Knight 待机 51 帧、Benchmoth 待机 25 帧，
    # 不抽的话一个 batch 会被垫到 51 帧，全是无效计算。
    # 抽到 16 帧仍覆盖完整循环；好坏样本用同一套下标抽，破坏对齐。
    if max_frames and frames.shape[0] > max_frames:
        idx = torch.linspace(0, frames.shape[0] - 1, max_frames).long()
        frames = frames[idx]
    return frames


class PairDataset(Dataset):
    def __init__(self, root: Path, vocab, max_frames: int = 0):
        self.pairs = []
        # 与 pairs 同序的 (组名, 动作, 破坏) 元信息，自查时按
        # 动作拆分准确率用（全量 0.97 看不出哪个动作在拖后腿）。
        self.pair_meta = []
        for group in sorted(root.iterdir()):
            if not group.is_dir():
                continue
            pj = group / "pairs.json"
            if not pj.exists():
                continue
            # 动作写在各组 meta.json 里（切帧脚本写）；meta.json 缺失或
            # 没写 action 时退回文件夹名前缀，比如 walk-benchmoth-alien -> walk。
            meta = group / "meta.json"
            action = None
            if meta.exists():
                action = json.loads(meta.read_text(encoding="utf-8")).get("action")
            if not action:
                action = group.name.split("-")[0]
            if action not in ACTION_SPECS:
                print(f"跳过 {group.name}：动作 {action!r} 没有写说明，"
                      f"先在 judge_model.py 的 ACTION_SPECS 里加一句。")
                continue
            spec_ids = tokenize_spec(ACTION_SPECS[action], vocab)
            # 第十一轮：分级配对链的“好”方可以是分级破坏目录
            # （如 arc_grade > arc_break），pairs.json 的 good 字段
            # 必须生效。此前这里写死 frames，分级链会被读成
            # good>arc_break 的重复对。按路径缓存帧张量，避免
            # 同一目录被多对重复加载。
            cache = {}
            def load_cached(rel):
                if rel not in cache:
                    cache[rel] = load_frames(group / rel, max_frames)
                return cache[rel]
            for pair in json.loads(pj.read_text(encoding="utf-8")):
                good = load_cached(pair.get("good", "frames"))
                bad = load_cached(pair["bad"])
                self.pairs.append((good, bad, pair["corruption"], spec_ids))
                self.pair_meta.append((group.name, action, pair["corruption"]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def scale_augment(frames: torch.Tensor, scale: float) -> torch.Tensor:
    """把整段帧等比缩小再贴回 128 画布（底部对齐，保脚底基线）。

    第六轮：gpt 候选的角色在画布里普遍更小，尺度成了域线索；
    随机 0.75–1.0 缩放抹掉这条线索。好坏样本用同一尺度，
    与抽帧对齐原则一致（破坏的相对差异不被增广改动）。
    """
    if scale >= 0.999:
        return frames
    t, c, h, w = frames.shape
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    small = torch.nn.functional.interpolate(
        frames, size=(nh, nw), mode="nearest")
    out = torch.zeros_like(frames)
    x0 = (w - nw) // 2
    out[:, :, h - nh:, x0:x0 + nw] = small
    return out


def _rand_bg(h: int, w: int, rng) -> torch.Tensor:
    """一张随机背景 (3, h, w)：纯色/横带/矩形块/圆盘/棋盘格。"""
    style = rng.randrange(5)
    bg = torch.zeros(3, h, w)
    c1 = torch.tensor([rng.random(), rng.random(), rng.random()]).view(3, 1, 1)
    if style == 0:
        bg[:] = c1
    elif style == 1:
        nb = rng.choice([2, 3, 4, 6])
        for y in range(h):
            band = (y // max(h // nb, 1)) % 2
            bg[:, y, :] = 0.25 + 0.5 * band
        bg = bg * c1 * 2
    elif style == 2:
        bg[:] = c1
        for _ in range(rng.randrange(1, 4)):
            x0, y0 = rng.randrange(w), rng.randrange(h)
            x1, y1 = min(w, x0 + rng.randrange(8, 60)), min(h, y0 + rng.randrange(8, 60))
            bg[:, y0:y1, x0:x1] = torch.tensor(
                [rng.random(), rng.random(), rng.random()]).view(3, 1, 1)
    elif style == 3:
        # 圆盘/椭圆：弧线条里最常见的残留背景形态（角色身后的
        # 圆形框），纯色或横带两种。圆心在画面中部附近、半径
        # 覆盖角色量级，模拟“角色站在圆盘前”。
        bg[:] = c1
        cx, cy = w * rng.uniform(0.35, 0.65), h * rng.uniform(0.35, 0.6)
        rx, ry = w * rng.uniform(0.3, 0.5), h * rng.uniform(0.3, 0.5)
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                torch.arange(w, dtype=torch.float32), indexing="ij")
        disc = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        c2 = torch.tensor([rng.random(), rng.random(), rng.random()]).view(3, 1, 1)
        if rng.random() < 0.5:
            bg[:, disc] = c2.expand(3, h, w)[:, disc]
        else:
            nb = rng.choice([3, 4, 5])
            band = ((yy / max(h / nb, 1)).long() % 2).float()
            disc_bg = c2 * (0.4 + 0.6 * band.unsqueeze(0))
            bg[:, disc] = disc_bg[:, disc]
    else:
        # 棋盘格：高频纹理，教判官忽略背景高频成分。
        cell = rng.choice([8, 16, 32])
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        chk = (((xx // cell) + (yy // cell)) % 2).float().unsqueeze(0)
        c2 = torch.tensor([rng.random(), rng.random(), rng.random()]).view(3, 1, 1)
        bg = c1 * chk + c2 * (1 - chk)
    return bg


def bg_augment(frames: torch.Tensor, rng) -> torch.Tensor:
    """背景增广：把黑色背景像素换成随机背景。

    第八轮：语料条的背景剥离不干净（B-walk-s2 的平台/百叶/
    白板残留），判官把背景残留当内容惩罚，留出条被误杀。
    训练时随机换背景教判官背景不变性。只动黑色像素（角色
    像素 alpha 归零约定），破坏的相对差异不受影响。

    第十一轮（2026-12-19）：弧线先导批暴露两个缺口——
    (1) 旧增广整段同一背景，但生成条的背景逐帧变化
    （G3-s0 六帧里圆盘、草地、百叶窗各出现一次），判官从没
    学过“背景可以逐帧变”；(2) 样式里没有圆盘/棋盘格，
    G3-s0 f2 的条纹圆盘让可读性单帧塌陷（14.0，去该帧后
    92.7）。现在一半概率整段同一背景、一半逐帧独立背景，
    样式扩到纯色/横带/矩形块/圆盘（纯色或横带）/棋盘格。
    好坏样本仍各自独立抽背景（背景与标签不相关，教不变性）。
    """
    if rng.random() > 0.6:
        return frames
    t, c, h, w = frames.shape
    mask = (frames.abs().sum(dim=1, keepdim=True) > 0.01).float()
    if rng.random() < 0.5:
        bg = _rand_bg(h, w, rng).unsqueeze(0).expand_as(frames)
    else:
        bg = torch.stack([_rand_bg(h, w, rng) for _ in range(t)])
    return frames * mask + bg * (1 - mask)


def collate_train(batch):
    """训练用 collate：每对随机尺度增广（好坏同尺度）+ 背景增广；评估不用。"""
    import random
    rng = random
    aug = []
    for g, b, corr, spec in batch:
        s = rng.uniform(0.75, 1.0)
        aug.append((bg_augment(scale_augment(g, s), rng),
                    bg_augment(scale_augment(b, s), rng), corr, spec))
    return collate(aug)


def collate(batch):
    t_max = max(max(g.shape[0], b.shape[0]) for g, b, _, _ in batch)
    def pad(frames):
        t = frames.shape[0]
        out = torch.zeros(t_max, 3, 128, 128)
        out[:t] = frames
        mask = torch.zeros(t_max, dtype=torch.bool)
        mask[:t] = True
        return out, mask
    goods, bads, corrs, specs = zip(*batch)
    g, gm = zip(*[pad(x) for x in goods])
    b, bm = zip(*[pad(x) for x in bads])
    # 动作说明文本：按本批最长的一条补 0，掩码标出真实字。
    s_max = max(s.shape[0] for s in specs)
    s_ids = torch.zeros(len(specs), s_max, dtype=torch.long)
    for i, s in enumerate(specs):
        s_ids[i, :s.shape[0]] = s
    s_mask = s_ids != 0
    return (torch.stack(g), torch.stack(gm), torch.stack(b), torch.stack(bm),
            list(corrs), s_ids, s_mask)


def ranking_loss(good: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    return F.softplus(-(good - bad)).mean()


def dim_balance_weights(pair_meta) -> dict:
    """按破坏映射维度的逆频权重，归一到逐对均值 1。

    pair_meta 是 (组名, 动作, 破坏名) 列表。第十一轮实测：
    readability 1081 对（42%）、physics 263 对（10%），总分
    排序损失不加权时梯度被可读性主导。逆频加权后每个维度
    的有效教学份额相等（各 20%）。
    """
    from collections import Counter
    cnt = Counter(CORRUPTION_TO_DIM[c] for _, _, c in pair_meta)
    n = len(pair_meta)
    inv = {d: n / (len(DIMS) * c) for d, c in cnt.items()}
    mean_w = sum(inv[CORRUPTION_TO_DIM[c]] for _, _, c in pair_meta) / n
    return {d: w / mean_w for d, w in inv.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--max-frames", type=int, default=16,
                    help="每条序列最多保留的帧数，超出的均匀抽帧（0=不抽）")
    ap.add_argument("--eval-every", type=int, default=5,
                    help="每隔多少轮做一次全量准确率评估")
    ap.add_argument("--preserve-weight", type=float, default=0.5,
                    help="保持项权重：未被破坏的分项，坏样本比好样本差时才罚")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="training/judge_v1.pt")
    ap.add_argument("--init", default="",
                    help="热启动权重路径（如上一轮 judge_v1.pt）；从零训练时"
                         "总分头初值近常数，成对梯度太弱，训练双稳态——"
                         "第五轮两次塌缩、第六轮一次塌缩都死在这里。"
                         "增量轮次应从上一轮权重续训。")
    ap.add_argument("--seed", type=int, default=0,
                    help="随机种子（0=不固定）；固定后可复现")
    ap.add_argument("--pool-mode", default="attn",
                    choices=["attn", "attn_mean"],
                    help="序列汇聚方式；attn_mean（第十二轮 A/B 候选）"
                         "拼接掩码均值汇聚，改变打分头输入维度，"
                         "热启动自动走部分加载并打印缺失/多余键")
    ap.add_argument("--dim-balance", action="store_true",
                    help="总分排序损失按破坏映射维度的逆频加权"
                         "（第十三轮候选，默认关）。第十一轮 2555 对里"
                         "readability 占 42%、physics 只占 10%，总分损失"
                         "梯度被可读性主导，弧线条上总分与可读性 Spearman"
                         "=+1.000、与抬升 -0.805。逆频加权让每个维度对"
                         "总分的教学量相等")
    ap.add_argument("--preserve-mode", default="hinge",
                    choices=["hinge", "equal"],
                    help="保持项形式（默认 hinge=旧行为）。hinge 把坏样本"
                         "的其余分项往上推到不低于好样本，系统性抬高"
                         "“像被破坏过”的样本的分项，第十一轮语料上"
                         "loop/physics/style 与总分 Spearman 约 -0.99"
                         "（分项排序反转）。equal 改为锚定好坏其余分项"
                         "相等（smooth L1，原始 logit 量级），只罚"
                         "偏离不抬升")
    args = ap.parse_args()

    if args.seed:
        # 第八轮：全固定种子（第七轮同种子两次结果差异大，
        # DataLoader 打乱与 collate 随机源未固定）。
        import random as _random
        _random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = build_vocab()
    ds = PairDataset(Path(args.data_dir), vocab, max_frames=args.max_frames)
    if len(ds) == 0:
        raise SystemExit(f"{args.data_dir} 里没有成对数据，先用 data/m2-dataset.py 生成。")
    print(f"成对样本：{len(ds)} 组，设备：{device}")
    # 维度逆频权重（--dim-balance 时用）：按破坏映射维度的
    # 全量对数取倒数并归一到均值 1，批次内逐对加权。
    dim_weight = {}
    if args.dim_balance:
        dim_weight = dim_balance_weights(ds.pair_meta)
        print(f"维度逆频权重：{ {d: round(w, 3) for d, w in dim_weight.items()} }")
    gen = torch.Generator().manual_seed(args.seed) if args.seed else None
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=collate_train, generator=gen)
    # 评估用不打乱的 loader：输出顺序与 ds.pair_meta 对齐，
    # 自查才能把每对的对错归到具体动作和组上。
    eval_dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    model = Judge(vocab_size=len(vocab), pool_mode=args.pool_mode).to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location=device)
        state = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt
        init_pool = ckpt.get("pool_mode", "attn") if isinstance(ckpt, dict) else "attn"
        if init_pool != args.pool_mode:
            # 汇聚结构切换：帧编码/时序/文本权重照常热启动，
            # 打分头输入维度变了只能重初始化——缺失/多余键必须
            # 打印出来，否则静默少加载会伪装成结构问题。
            res = model.load_state_dict(state, strict=False)
            print(f"热启动（部分加载，pool {init_pool} -> {args.pool_mode}）："
                  f"缺失 {res.missing_keys}，多余 {res.unexpected_keys}")
        else:
            model.load_state_dict(state)
            print(f"热启动：已加载 {args.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # 余弦退火：学习率随 epoch 衰减到 0，减少后期震荡发散。
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    def eval_accuracy() -> float:
        """全量成对准确率：好样本原始分高于坏样本的比例。"""
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for g, gm, b, bm, _, s_ids, s_mask in eval_dl:
                g, gm, b, bm = g.to(device), gm.to(device), b.to(device), bm.to(device)
                s_ids, s_mask = s_ids.to(device), s_mask.to(device)
                fps = torch.full((g.shape[0],), args.fps, device=device)
                og = model(g, gm, s_ids, s_mask, fps)
                ob = model(b, bm, s_ids, s_mask, fps)
                correct += int((og["total"] > ob["total"]).sum())
                total += g.shape[0]
        model.train()
        return correct / max(total, 1)

    best_acc, best_ep, best_state = -1.0, -1, None

    for ep in range(args.epochs):
        model.train()
        # 注意：这里打印的是每批的平均 loss（总分项 + 分项 + 保持项），
        # 不是全 epoch 的和。随机水平大约是 1.4/批
        # （总分 0.69 + 分项 0.5×0.69 + 保持 0.5×0.69）。
        # 分项损失是按样本平均的，不随 batch 变大而变大。
        tot = tot_total = tot_dim = tot_preserve = n_batches = 0
        for g, gm, b, bm, corrs, s_ids, s_mask in dl:
            g, gm, b, bm = g.to(device), gm.to(device), b.to(device), bm.to(device)
            s_ids, s_mask = s_ids.to(device), s_mask.to(device)
            fps = torch.full((g.shape[0],), args.fps, device=device)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                og = model(g, gm, s_ids, s_mask, fps)
                ob = model(b, bm, s_ids, s_mask, fps)
                if args.dim_balance:
                    w = torch.tensor(
                        [dim_weight[CORRUPTION_TO_DIM[c]] for c in corrs],
                        device=device)
                    per_pair = F.softplus(-(og["total"] - ob["total"]))
                    loss_total = (w * per_pair).sum() / w.sum()
                else:
                    loss_total = ranking_loss(og["total"], ob["total"])
                loss_dim = torch.zeros((), device=device)
                loss_preserve = torch.zeros((), device=device)
                for i, c in enumerate(corrs):
                    d = DIMS.index(CORRUPTION_TO_DIM[c])
                    loss_dim = loss_dim + 0.5 * ranking_loss(og["dims"][i, d], ob["dims"][i, d])
                    others = [j for j in range(len(DIMS)) if j != d]
                    if args.preserve_mode == "equal":
                        # 相等锚：其余分项好坏应相等，只罚偏离。
                        # 注意分项在训练里是原始 logit 量级（约
                        # -2.8..2.8，0-100 是打分时 sigmoid 校准的），
                        # 不能除以 100：2026-12-22 审计实测除以 100 后
                        # 梯度比 hinge 弱 4400-27000 倍，等于删掉保持项
                        # 而非相等锚。原始量级 smooth L1（beta=1）下
                        # diff=0.5 时每维梯度 0.125，与 hinge 同量级。
                        loss_preserve = loss_preserve + F.smooth_l1_loss(
                            ob["dims"][i, others],
                            og["dims"][i, others])
                    else:
                        # 保持项：其余 4 个分项，坏样本不该比好样本差。
                        # 把坏样本当“好”方、好样本当“坏”方排一次：
                        # 坏 >= 好时损失趋近 0，坏 < 好时才罚。
                        loss_preserve = loss_preserve + ranking_loss(
                            ob["dims"][i, others], og["dims"][i, others])
                loss_dim = loss_dim / len(corrs)
                loss_preserve = loss_preserve / len(corrs)
                # 一致性锚：总分不能偏离分项加权和太远（第四轮总分
                # 98.6 而分项近 0 的背离就死在这里）。
                loss_anchor = torch.nn.functional.mse_loss(
                    og["total"], og["dims_total"]) + torch.nn.functional.mse_loss(
                    ob["total"], ob["dims_total"])
                loss = (loss_total + loss_dim
                        + args.preserve_weight * loss_preserve
                        + 0.05 * loss_anchor)
            opt.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                # 梯度裁剪：防止某一步把权重冲垮（小数据上实测会突然发散）。
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item()
            tot_total += loss_total.item()
            tot_dim += loss_dim.item()
            tot_preserve += loss_preserve.item()
            n_batches += 1
            if args.smoke:
                break
        sched.step()
        # 每轮全量评估，保留准确率最高的权重，而不是最后一轮的。
        # 小数据训练后期容易发散崩回随机水平，最后一轮往往不是最好的。
        # 全量评估本身要把全部数据再跑一遍，数据量大了每轮都评很贵，
        # 所以默认每 5 轮评一次，最后一轮一定评。
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1 or args.smoke:
            acc = eval_accuracy()
            if acc > best_acc:
                best_acc, best_ep = acc, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # 第八轮：每刷新最佳就落盘部分检查点。Colab 会话
                # 中途被回收时，外部 watcher 能捞回最佳权重续跑
                # 打分，不必整轮重训。calib 在收尾时才算，部分
                # 检查点不带 calib（打分侧可后补）。
                try:
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"state": best_state, "dims": DIMS,
                                "specs": ACTION_SPECS, "vocab": vocab,
                                "pool_mode": args.pool_mode,
                                "best_acc": best_acc, "best_ep": best_ep},
                               Path(args.out).with_name("judge_partial.pt"))
                except Exception as e:
                    print(f"部分检查点保存失败（忽略）: {e}")
            print(f"epoch {ep + 1}/{args.epochs}  loss {tot / n_batches:.3f} "
                  f"(总分 {tot_total / n_batches:.3f} + 分项 {tot_dim / n_batches:.3f} "
                  f"+ 保持 {tot_preserve / n_batches:.3f})  "
                  f"全量准确率 {acc:.2f}（最佳 {best_acc:.2f} @ epoch {best_ep}）")
        else:
            best_txt = f"{best_acc:.2f} @ epoch {best_ep}" if best_ep > 0 else "暂无"
            print(f"epoch {ep + 1}/{args.epochs}  loss {tot / n_batches:.3f} "
                  f"(总分 {tot_total / n_batches:.3f} + 分项 {tot_dim / n_batches:.3f} "
                  f"+ 保持 {tot_preserve / n_batches:.3f})  "
                  f"（本轮未评估，最佳 {best_txt}）")
        if args.smoke:
            break

    # 恢复最佳权重再保存、再自查，避免把发散后崩掉的模型存下来。
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"已恢复最佳权重：epoch {best_ep}，全量准确率 {best_acc:.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "dims": DIMS,
                "specs": ACTION_SPECS, "vocab": vocab,
                "pool_mode": args.pool_mode}, args.out)
    print(f"已保存：{args.out}")

    # 快速自查：好样本总分应高于坏样本。按破坏类型逐组打印，
    # 这样能看出哪种破坏被识破了、哪种没分开。
    # 注意：排序损失只管好坏相对大小，不管绝对值，所以原始分整体漂移
    # 很正常；必须用原始分比大小。0-100 的分是 sigmoid(原始分)，原始分
    # 一旦漂到 -10 以下就全压成 0.0，看不出区别，只作参考。
    model.eval()
    with torch.no_grad():
        from judge_model import DIM_ZH, diagnose, to_score
        import statistics
        from collections import defaultdict
        per_corr = defaultdict(lambda: [0, 0])  # 破坏类型 -> [分开数, 总数]
        per_action = defaultdict(lambda: [0, 0])  # 动作 -> [分开数, 总数]
        attr = defaultdict(lambda: [0, 0])  # 破坏类型 -> [归因对数, 总数]
        examples = {}  # 破坏类型 -> 第一条坏样本的 (最差帧, 最差分项, 诊断文本)
        good_raw_all, bad_raw_all = [], []
        meta_offset = 0
        for g, gm, b, bm, corrs, s_ids, s_mask in eval_dl:
            batch_meta = ds.pair_meta[meta_offset:meta_offset + len(corrs)]
            meta_offset += len(corrs)
            fps = torch.full((g.shape[0],), args.fps, device=device)
            og = model(g.to(device), gm.to(device), s_ids.to(device), s_mask.to(device), fps)
            ob = model(b.to(device), bm.to(device), s_ids.to(device), s_mask.to(device), fps)
            good_raw = [float(x) for x in og["total"]]
            bad_raw = [float(x) for x in ob["total"]]
            good_raw_all += good_raw
            bad_raw_all += bad_raw
            for c, a, b in zip(corrs, good_raw, bad_raw):
                per_corr[c][1] += 1
                if a > b:
                    per_corr[c][0] += 1
            for (_, act, _), a, b in zip(batch_meta, good_raw, bad_raw):
                per_action[act][1] += 1
                if a > b:
                    per_action[act][0] += 1
            for c, dg in zip(corrs, diagnose(ob)):
                examples.setdefault(c, dg)
                # 归因：坏样本的最差分项等于该破坏对应的分项才算对。
                # 上一轮示例里 5 种破坏的最差分项全是 physics，
                # 只有 foot_slide 蒙对；保持项就是为了修这个，
                # 看这行数有没有涨上去。
                attr[c][1] += 1
                if dg[1] == CORRUPTION_TO_DIM[c]:
                    attr[c][0] += 1
        correct = sum(1 for a, b in zip(good_raw_all, bad_raw_all) if a > b)
        print(f"成对准确率（按原始分，全量）：{correct}/{len(good_raw_all)}")
        print(f"原始分均值：好 {statistics.fmean(good_raw_all):.2f}，坏 {statistics.fmean(bad_raw_all):.2f}")
        # 把好坏原始分均值写进检查点，供 score.py 校准 0-100 的分。
        # 排序损失不管绝对值，原始分整体漂移很正常（这轮好 -19.59、
        # 坏 -40.88，不校准的话 sigmoid 全压成 0.0）。校准后好样本
        # 约 90 分、坏样本约 10 分，0-100 才有意义。
        ckpt = {"state": model.state_dict(), "dims": DIMS,
                "specs": ACTION_SPECS, "vocab": vocab,
                "pool_mode": args.pool_mode,
                "calib": {"good_raw": statistics.fmean(good_raw_all),
                          "bad_raw": statistics.fmean(bad_raw_all)}}
        torch.save(ckpt, args.out)
        print(f"已写入校准参数：好 {ckpt['calib']['good_raw']:.2f}，"
              f"坏 {ckpt['calib']['bad_raw']:.2f}")
        for c in sorted(per_corr):
            ok, n = per_corr[c]
            print(f"  {c:14s} {ok}/{n} 分开")
        print("按动作拆分（哪个动作在拖后腿看这里）：")
        for act in sorted(per_action):
            ok, n = per_action[act]
            print(f"  {act:14s} {ok}/{n} 分开")
        print("诊断归因（最差分项 = 破坏对应的分项才算对）：")
        for c in sorted(attr):
            ok, n = attr[c]
            print(f"  {c:14s} {ok}/{n} 归因正确")
        print("坏样本诊断示例（每种破坏取第一条）：")
        for c in sorted(examples):
            wf, wd, text = examples[c]
            print(f"  {c:14s} 最差帧 {wf + 1}（{DIM_ZH[wd]}最低）：{text}")


if __name__ == "__main__":
    main()
