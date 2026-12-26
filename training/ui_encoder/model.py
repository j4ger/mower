"""MowerUIEncoder v1.0 模型定义与 Sub-Center ArcFace 损失（ADR-0003）。

设计要点：
- 输入为 `[B, 3, 224, 384]` 的 `[0, 1]` RGB，ImageNet 归一化固化在模型内部，消除导出/端侧预处理漂移；
- 首选主干 `mobilenetv4_conv_small`（BN 可折叠 + ReLU，对 Android ARM64 ORT XNNPACK 友好），
  同时支持 `convnext_atto_s3`（截断至 Stage 3）作为 Colab 消融对照；
- 汇聚层默认 `GAP + GeM`（`2C -> 256`），大幅降低 898 帧规模下的过拟合风险，并保留 L2-norm 嵌入；
- 双头输出：Head A (`embedding: [B, 256]`) + Head B (`flags: [B, 4]` 正交安全/结构标志)。
"""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM2d(nn.Module):
    """广义平均池化（Generalized Mean Pooling），比纯 GAP 更能突出局部 UI 锚点特征。"""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(p), (1, 1)).pow(1.0 / p)


class MowerUIEncoder(nn.Module):
    """生产导出形态：输入 `[B, 3, 224, 384]` (`[0, 1]` RGB)，输出 `(embedding, flags_logits)`。"""

    def __init__(
        self,
        backbone_name: str = "mobilenetv4_conv_small",
        embed_dim: int = 256,
        num_flags: int = 4,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        if backbone_name == "mobilenetv4_conv_small":
            self.backbone = timm.create_model(
                "mobilenetv4_conv_small.e2400_r224_in1k",
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )
            self._is_features_only = False
            feat_dim = self.backbone.num_features
        elif backbone_name == "convnext_atto_s3":
            # 截断至 Stage 3，砍掉 Stage 4 约 55% 参数冗余
            self.backbone = timm.create_model(
                "convnext_atto.d2_in1k",
                pretrained=pretrained,
                features_only=True,
                out_indices=(2,),
            )
            self._is_features_only = True
            feat_dim = self.backbone.feature_info.channels()[-1]
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        self.gem = GeM2d(p=3.0)
        in_dim = feat_dim * 2
        self.embed_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.flags_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_flags),
        )

    def extract_feat_map(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.img_mean) / self.img_std
        if self._is_features_only:
            return self.backbone(x)[-1]
        return self.backbone.forward_features(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.extract_feat_map(x)
        gap = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
        gem = self.gem(fmap).flatten(1)
        pooled = torch.cat([gap, gem], dim=1)
        emb = F.normalize(self.embed_head(pooled), p=2, dim=1, eps=1e-6)
        flags_logits = self.flags_head(pooled)
        return emb, flags_logits


class MowerUIEncoderOnnxWrapper(nn.Module):
    """ONNX 导出包装：直接输出 L2-norm `embedding` 与 sigmoid 后的 `flags` 概率。"""

    def __init__(self, core: MowerUIEncoder) -> None:
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb, flags_logits = self.core(x)
        return emb, torch.sigmoid(flags_logits)


class SubCenterArcFace(nn.Module):
    """仅训练期使用的 Sub-Center ArcFace（每类 K 个子中心，容忍主页多主题/多看板娘多模态聚类）。"""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        k_subcenters: int = 2,
        scale: float = 28.0,
        margin: float = 0.30,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.k = k_subcenters
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes * k_subcenters, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=1)
        cos_all = F.linear(emb, w).view(-1, self.num_classes, self.k)
        cosine, _ = cos_all.max(dim=2)
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt((1.0 - cosine * cosine).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return logits * self.scale
