"""Judge v1：帧序列打分模型。

输入：一组帧（数量可变，128x128 RGB）+ 动作 id + fps。
输出：总分（0-100）、5 个分项分、最差帧分布。

结构：逐帧小 CNN 编码 -> 时序 Transformer（带 padding mask）->
注意力汇聚 -> 与动作 embedding 融合 -> 多个打分头。

分项：readability（可读性）、consistency（一致性）、loop（循环）、
physics（物理合理）、style（风格统一）。
"""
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
}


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
    def __init__(self, frame_dim: int = 128, n_actions: int = 8):
        super().__init__()
        self.frame_encoder = FrameEncoder(frame_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=frame_dim, nhead=4, dim_feedforward=256,
            batch_first=True, dropout=0.1,
        )
        self.temporal = nn.TransformerEncoder(enc, num_layers=2)
        self.attn = nn.MultiheadAttention(frame_dim, 4, batch_first=True)
        self.pool_query = nn.Parameter(torch.randn(1, 1, frame_dim))
        self.action_emb = nn.Embedding(n_actions, 32)
        fused = frame_dim + 32 + 1  # 序列向量 + 动作 + fps
        self.total_head = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dim_head = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, len(DIMS)))
        self.frame_head = nn.Linear(frame_dim, 1)  # 每帧一个“坏程度”分数

    def forward(self, frames, mask, action_id, fps):
        """frames: (B, T, 3, 128, 128)；mask: (B, T) True 表示真实帧。"""
        b, t = frames.shape[:2]
        feats = self.frame_encoder(frames.reshape(b * t, 3, 128, 128)).reshape(b, t, -1)
        feats = self.temporal(feats, src_key_padding_mask=~mask)
        q = self.pool_query.expand(b, -1, -1)
        pooled, _ = self.attn(q, feats, feats, key_padding_mask=~mask)
        pooled = pooled[:, 0]
        cond = torch.cat([self.action_emb(action_id),
                          fps.unsqueeze(1).float() / 30.0], dim=1)
        fused = torch.cat([pooled, cond], dim=1)
        total = self.total_head(fused).squeeze(-1)          # (B,)
        dims = self.dim_head(fused)                          # (B, 5)
        # 注意：混合精度下 frame_head 输出是 float16，-1e9 会溢出，
        # 先转 float32 再填 -1e9。
        frame_bad = self.frame_head(feats).squeeze(-1).float()  # (B, T)
        frame_bad = frame_bad.masked_fill(~mask, -1e9)
        return {"total": total, "dims": dims, "frame_bad": frame_bad}


def to_score(raw: torch.Tensor) -> torch.Tensor:
    """原始分 -> 0-100，方便人读。"""
    return torch.sigmoid(raw) * 100
