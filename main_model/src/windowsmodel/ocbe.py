# -*- coding: utf-8 -*-
"""OCBE：One-Class Bottleneck Embedding（可訓練瓶頸）。

把教師三尺度特徵（T1/T2/T3）融合壓縮成單一 bottleneck [B, 2048, 16, 16]，
供學生解碼器重建之用。

對齊策略：
- T1 [B,256,64,64]：兩次 stride-2 卷積 -> 16×16
- T2 [B,512,32,32]：一次 stride-2 卷積 -> 16×16
- T3 [B,1024,16,16]：不變
三尺度沿通道拼接後，過兩層 3×3 conv（含 BN+ReLU），輸出 [B, 2048, 16, 16]。
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    """3×3 卷積 + BatchNorm + ReLU 的組合（依 stride 決定是否降採樣）。"""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class OCBE(nn.Module):
    """多尺度教師特徵融合瓶頸。"""

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (256, 512, 1024),
        out_channels: int = 2048,
    ):
        super().__init__()
        c1, c2, c3 = in_channels

        # T1：64×64 -> 32×32 -> 16×16（兩次 stride-2），通道維持 c1
        self.align1 = nn.Sequential(
            _conv_bn_relu(c1, c1, stride=2),
            _conv_bn_relu(c1, c1, stride=2),
        )
        # T2：32×32 -> 16×16（一次 stride-2），通道維持 c2
        self.align2 = _conv_bn_relu(c2, c2, stride=2)
        # T3：不變（identity），通道 c3

        fused_ch = c1 + c2 + c3  # 拼接後的通道數（256+512+1024 = 1792）

        # 拼接後兩層 3×3 conv（含 BN+ReLU），壓縮到 out_channels
        self.fuse = nn.Sequential(
            _conv_bn_relu(fused_ch, out_channels, stride=1),
            _conv_bn_relu(out_channels, out_channels, stride=1),
        )

        self.out_channels = out_channels

    def forward(
        self, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor
    ) -> torch.Tensor:
        """融合三尺度教師特徵 -> [B, out_channels, 16, 16]。"""
        a1 = self.align1(f1)  # [B, c1, 16, 16]
        a2 = self.align2(f2)  # [B, c2, 16, 16]
        a3 = f3               # [B, c3, 16, 16]
        fused = torch.cat([a1, a2, a3], dim=1)  # [B, c1+c2+c3, 16, 16]
        return self.fuse(fused)                 # [B, out_channels, 16, 16]
