"""
课题06 · 轻量特征嵌入模型 + 对比学习损失
============================================

为什么选轻量 CNN？
  - 17 件 × 42 张 = 714 张，数据量小，大模型会过拟合
  - CPU 也能跑（万一没 GPU）
  - ColorStream 专用：输入 RGB → 输出 128 维特征向量

作者：韩骐丞 C2
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ColorEmbedder(nn.Module):
    """
    轻量 CNN → 128 维特征向量。

    输入：(B, 3, H, W)，H=W=224
    输出：(B, 128) L2 归一化特征

    设计思路：
      - 3 层卷积 + 1 层全连接
      - BatchNorm 加速收敛
      - 最后的 Linear 输出 128 维，L2 normalize 后给对比学习用
    """

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 224 → 112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 112 → 56
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 56 → 28
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                    # 28 → 1
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        # L2 normalize → 余弦距离 = 欧氏距离
        z = F.normalize(z, p=2, dim=-1)
        return z


# ──────────────────────────────────────────────
# 对比学习损失（Cosine Embedding Loss）
# ──────────────────────────────────────────────

def cosine_embedding_loss(z_a: torch.Tensor, z_b: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    对比学习损失：
      正样本对 → 让 cosine 距离尽量小（拉近）
      负样本对 → 让 cosine 距离超过 margin（推远）

    z_a, z_b : (B, 128) L2 归一化特征
    labels   : (B,) 1=正样本, 0=负样本
    """
    # cosine similarity（L2 normalize 后 dot product 就是 cos）
    cos_sim = (z_a * z_b).sum(dim=-1)  # (B,)

    margin = 0.5
    # 正样本：loss = 1 - cos_sim（越接近 0 越好）
    pos_loss = (1 - cos_sim) * labels
    # 负样本：loss = max(0, cos_sim - margin)（推到 margin 以外就行）
    neg_loss = F.relu(cos_sim - margin) * (1 - labels)

    return (pos_loss + neg_loss).mean()


# ──────────────────────────────────────────────
# 分类头（训练完嵌入后接）
# ──────────────────────────────────────────────

class ColorClassifier(nn.Module):
    """
    把预训练好的 ColorEmbedder 冻结，上面加个 Linear 分类头。
    输出 num_classes 维 logits。
    """

    def __init__(self, embedder: ColorEmbedder, num_classes: int, freeze_backbone: bool = True):
        super().__init__()
        self.embedder = embedder
        self.classifier = nn.Linear(128, num_classes)

        if freeze_backbone:
            for p in self.embedder.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.embedder(x)
        return self.classifier(z)
