"""Judge v1：帧序列打分模型。

输入：一组帧（数量可变，128x128 RGB）+ 动作文本说明 + fps。
输出：总分（0-100）、5 个分项分、最差帧分布、一句话诊断文本。

结构：逐帧小 CNN 编码 -> 时序 Transformer（带 padding mask）->
注意力汇聚 -> 与动作文本向量融合 -> 多个打分头。

动作条件是文本，不是动作 id：每个动作配一句中文说明
（ACTION_SPECS），字级编码后取平均，得到 32 维条件向量。
新动作只要写一句说明就能加进来，说明里出现过的字
（比如“腾空”“循环”）共享同一份字向量，模型不用从零学。
想加动作：在 ACTION_SPECS 里加一行，数据组名用
<动作>-来源-角色，重新训练。

分项：readability（可读性）、consistency（一致性）、loop（循环）、
physics（物理合理）、style（风格统一）。

诊断文本不是语言模型自由生成的：它是把“最差分项 + 最差帧”
拼成模板句子，是对分数的解读。等数据多了再考虑学一个文本头。
"""
import math

import torch
import torch.nn as nn

DIMS = ["readability", "consistency", "loop", "physics", "style"]

# 每种自动破坏主要打击哪个分项：训练时这对样本的分项排序损失就用它
CORRUPTION_TO_DIM = {
    "scale_jitter": "consistency",
    "palette_shift": "style",
    "foot_slide": "physics",
    "shuffle": "readability",
    "loop_break": "loop",
    # 连招专属破坏：段落顺序打乱（第三段跑到第一段前面），
    # 打击的是动作可读性，和整段倒放同类。
    "segment_shuffle": "readability",
    # 退化动作破坏（2026-12-16 第三轮候选测试后加）：生图失败
    # 不是像素级粗破坏，而是动作退化——中段冻住、只做半个
    # 周期、整段静止、跳跃没弧线。Judge 没学过这些，把冻住
    # 的 walk 打了 97.6 分。
    "segment_repeat": "readability",
    "half_cycle": "readability",
    "static_pose": "readability",
    # 第七轮（2026-12-17）：proportion_drift 模拟 jump-cand3 的
    # 头身比逐帧漂移（一致性）；frame_swap 模拟 C-walk-s1 的
    # 单帧身份突变——第五轮重打分证明它打的是可读性（31.1）
    # 而非一致性（64.1）。
    "proportion_drift": "consistency",
    # 第八轮（2026-12-17）：identity_flicker 模拟 C-jump-s0 的
    # 隔帧身份闪烁，打击一致性。
    "identity_flicker": "consistency",
    "frame_swap": "readability",
    "arc_break": "physics",
    # 第五轮（2026-12-17）：arc_break 只有 4 对，物理维度样本
    # 太少；arc_jitter（脚底高度乱跳）覆盖走/跑的基线不稳。
    # loop_stutter 是比 loop_break 更细的循环相位错位。
    "arc_jitter": "physics",
    "loop_stutter": "loop",
    # 第十一轮（2026-12-19）：分级严重度。弧线先导批实测总分
    # 与抬升量反相关（-0.61）、与可读性同序（0.976），且
    # G3-s0 被单帧背景纹理一帧定生死——二值破坏教不出程度。
    # arc_grade（抬升减半）打物理，frame_grade（单帧轻压扁）
    # 打可读性，identity_grade（单帧轻配色偏移）打一致性；
    # 配对链 good>分级>极端版由 add_graded_pairs.py 生成。
    "arc_grade": "physics",
    # 第十二轮备包（2026-12-20）：多级弧线链的 0.75/0.25 两档，
    # 与 arc_grade 同打物理分项。
    "arc_grade75": "physics",
    "arc_grade25": "physics",
    "frame_grade": "readability",
    "identity_grade": "consistency",
    # 用户试玩反馈（2026-12-19）：躯干透底缝与肢体串色，
    # 都是局部一致性破坏，判官此前对 walk-cand3 的透底缝
    # 毫无检出（给了高分），补此二型。
    "torso_gap": "consistency",
    "limb_recolor": "consistency",
    # 2026-12-19 下午试玩反馈：上身比例跳动（跨步帧躯干压短、
    # 头/围巾下沉）与手/头下方长条（拳头肤色楔形条+围巾尾巴
    # 长条），均为帧间一致性缺陷。
    "segment_bob": "consistency",
    "appendage_streak": "consistency",
}


# 动作说明：每个动作一句中文，讲清楚这个动作应该长什么样。
# 加新动作就在这里加一行，说明尽量用已出现过的字词，
# 这样新动作能直接借用学过的字向量。
ACTION_SPECS = {
    "idle": "待机：原地站立不动，身体轻微上下起伏，双脚不动，可以眨眼，首尾相接成循环",
    "walk": "走：双腿交替向前迈步，身体平稳前进，双脚轮流着地不打滑，首尾相接成循环",
    "jump": "跳：先下蹲蓄力再起跳，腾空后下落，落地时下蹲缓冲，身体先升后落",
    "run": "跑：双腿大幅交替摆动，身体前倾，有腾空阶段，速度比走快，首尾相接成循环",
    "attack": "攻击：挥动武器进攻，身体随挥砍发力、转体、收势，动作有明显的起势和收势，不循环",
    "combo": "连招：连续挥砍进攻，一段接一段，段与段之间动作衔接连贯、发力不断档，最后收势，不循环",
}

PAD, UNK = "<pad>", "<unk>"


def build_vocab(specs=ACTION_SPECS):
    """从全部动作说明里收集字表，顺序固定，多机一致。"""
    chars = sorted({ch for s in specs.values() for ch in s})
    return [PAD, UNK] + chars


def tokenize_spec(text: str, vocab) -> torch.Tensor:
    """说明文本 -> 字 id 序列（字级编码，未登录字记为 <unk>）。"""
    idx = {ch: i for i, ch in enumerate(vocab)}
    return torch.tensor([idx.get(ch, 1) for ch in text], dtype=torch.long)


class TextEncoder(nn.Module):
    """动作说明文本 -> 32 维条件向量。字级编码 + 平均池化。"""

    def __init__(self, vocab_size: int, dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    def forward(self, ids, mask):
        # ids: (B, L)，mask: (B, L) True 表示真实字
        e = self.emb(ids)  # (B, L, dim)
        m = mask.unsqueeze(-1).float()
        pooled = (e * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.proj(pooled)


def sinusoidal_pos(length: int, dim: int) -> torch.Tensor:
    """正弦位置编码 (length, dim)：让时序 Transformer 看见帧的先后顺序。

    没有它，Transformer + 注意力汇聚对帧排列完全不敏感——
    打乱帧顺序的坏样本和好样本得分一模一样，模型永远学不会
    shuffle 这类破坏（实测：292 对数据上 shuffle 只分开 12/57）。
    正弦编码不需要训练参数，任意长度都能用。
    """
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class FrameEncoder(nn.Module):
    """每帧 3x128x128 -> 128 维向量。小 CNN，数据少时比 ViT 稳。"""

    def __init__(self, dim: int = 128):
        super().__init__()
        def block(cin, cout):
            # 注意：不要用 BatchNorm。数据少、batch 小时，模型会在训练模式下
            # 靠批次统计作弊式地分开好坏样本，换到推理模式分数就塌了
            # （实测：loss 降到 0.003，但 eval 下好坏样本都是 3.9 分）。
            # GroupNorm 不依赖 batch，训练和推理行为一致。
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
                nn.ReLU(inplace=True), nn.MaxPool2d(2),
            )
        self.net = nn.Sequential(
            block(3, 32),    # 64
            block(32, 64),   # 32
            block(64, 128),  # 16
            block(128, 128), # 8
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, dim), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Judge(nn.Module):
    def __init__(self, frame_dim: int = 128, vocab_size: int = None,
                 pool_mode: str = "attn"):
        super().__init__()
        # 汇聚方式（第十二轮 A/B 候选，2026-12-20 备好，默认 attn
        # 与第十一轮完全一致）：单查询注意力汇聚会被一帧陌生帧
        # 劫持（G3-s0 f2 去帧消融：原始分 -4.01 -> +5.04）。
        # attn_mean 把注意力汇聚与掩码均值汇聚拼接，均值路径对
        # 单帧的权重上限是 1/T，单帧摆动应被结构性压小。切换
        # pool_mode 会改变打分头输入维度，热启动需部分加载
        # （train_judge.py --pool-mode 配合 strict=False 并打印
        # 缺失/多余键），检查点保存 pool_mode 供 score.py 还原。
        assert pool_mode in ("attn", "attn_mean"), pool_mode
        self.pool_mode = pool_mode
        self.vocab = build_vocab()
        if vocab_size is None:
            vocab_size = len(self.vocab)
        self.frame_encoder = FrameEncoder(frame_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=frame_dim, nhead=4, dim_feedforward=256,
            batch_first=True, dropout=0.1,
        )
        self.temporal = nn.TransformerEncoder(enc, num_layers=2)
        self.attn = nn.MultiheadAttention(frame_dim, 4, batch_first=True)
        self.pool_query = nn.Parameter(torch.randn(1, 1, frame_dim))
        self.text_enc = TextEncoder(vocab_size)
        pooled_dim = frame_dim * 2 if pool_mode == "attn_mean" else frame_dim
        fused = pooled_dim + 32 + 1  # 序列向量 + 动作文本 + fps
        # Round-5: free total head kept, but anchored to the dims by a
        # consistency loss in train_judge.py. Pure total-from-dims
        # collapsed to action-only constants (preserve loss +
        # total-from-dims has a degenerate optimum); the round-4 free
        # head diverged on OOD candidates. Anchoring gets both:
        # total learns frame signal, but cannot drift away from dims.
        self.dim_weights = nn.Parameter(torch.zeros(len(DIMS)))
        self.total_head = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dim_head = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, len(DIMS)))
        self.frame_head = nn.Linear(frame_dim, 1)  # 每帧一个“坏程度”分数

    def forward(self, frames, mask, spec_ids, spec_mask, fps):
        """frames: (B, T, 3, 128, 128)；mask: (B, T) True 表示真实帧。
        spec_ids/spec_mask: 动作说明文本的字 id 与掩码。"""
        b, t = frames.shape[:2]
        feats = self.frame_encoder(frames.reshape(b * t, 3, 128, 128)).reshape(b, t, -1)
        # 位置编码：帧的顺序信息，没有它模型看不出帧被打乱过。
        feats = feats + sinusoidal_pos(t, feats.size(-1)).to(feats.device).unsqueeze(0)
        feats = self.temporal(feats, src_key_padding_mask=~mask)
        q = self.pool_query.expand(b, -1, -1)
        pooled, _ = self.attn(q, feats, feats, key_padding_mask=~mask)
        pooled = pooled[:, 0]
        if self.pool_mode == "attn_mean":
            m = mask.unsqueeze(-1).float()
            mean_pooled = (feats * m).sum(1) / m.sum(1).clamp(min=1.0)
            pooled = torch.cat([pooled, mean_pooled], dim=1)
        cond = torch.cat([self.text_enc(spec_ids, spec_mask),
                          fps.unsqueeze(1).float() / 30.0], dim=1)
        fused = torch.cat([pooled, cond], dim=1)
        dims = self.dim_head(fused)                          # (B, 5)
        total = self.total_head(fused).squeeze(-1)          # (B,)
        w = torch.softmax(self.dim_weights, dim=0)
        dims_total = (dims * w).sum(dim=1) * len(DIMS)      # anchor target
        # 注意：混合精度下 frame_head 输出是 float16，-1e9 会溢出，
        # 先转 float32 再填 -1e9。
        frame_bad = self.frame_head(feats).squeeze(-1).float()  # (B, T)
        frame_bad = frame_bad.masked_fill(~mask, -1e9)
        return {"total": total, "dims": dims, "frame_bad": frame_bad,
                "dims_total": dims_total}


def to_score(raw: torch.Tensor) -> torch.Tensor:
    """原始分 -> 0-100，方便人读。"""
    return torch.sigmoid(raw) * 100


DIM_ZH = {
    "readability": "可读性",
    "consistency": "一致性",
    "loop": "循环",
    "physics": "物理合理",
    "style": "风格统一",
}

# 最差分项 -> 一句话诊断模板，{f} 为最差帧（从 1 开始数）。
# loop 比较特殊：问题在首尾衔接，不在某一帧，所以模板不带帧号。
DIAGNOSIS = {
    "consistency": "第 {f} 帧比例/姿态突变，前后对不上",
    "loop": "首尾帧接不上，循环会跳一下",
    "physics": "第 {f} 帧脚步滑动/动作不合物理",
    "readability": "第 {f} 帧动作不清，看不出在干什么",
    "style": "第 {f} 帧配色/风格跟其他帧不一致",
}


def diagnose_one(dims: torch.Tensor, frame_bad: torch.Tensor):
    """单条样本的诊断。dims: (5,)，frame_bad: (T,)，填充帧已 mask 掉。

    最差帧 = frame_bad 最大的那帧；最差分项 = 分项分最低的那项。
    返回 (最差帧下标 0-based, 最差分项英文名, 诊断文本)。
    """
    worst_dim = DIMS[int(dims.argmin().item())]
    worst_frame = int(frame_bad.argmax().item())
    text = DIAGNOSIS[worst_dim].format(f=worst_frame + 1)
    return worst_frame, worst_dim, text


def diagnose(out):
    """forward() 的输出 -> 每条样本 (最差帧, 最差分项, 诊断文本) 的列表。"""
    dims, fb = out["dims"], out["frame_bad"]
    if dims.dim() == 1:
        return [diagnose_one(dims, fb)]
    return [diagnose_one(dims[i], fb[i]) for i in range(dims.shape[0])]
