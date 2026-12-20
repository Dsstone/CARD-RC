# -*- coding: utf-8 -*-
"""教師骨幹網路（凍結）。

採用 ImageNet 預訓練的 Wide-ResNet-50-2，取 layer1/2/3 的多尺度特徵：
- f1: [B, 256, 64, 64]  （stride 4）
- f2: [B, 512, 32, 32]  （stride 8）
- f3: [B, 1024, 16, 16] （stride 16）

教師全程凍結（requires_grad=False），且 BatchNorm 永遠保持 eval 模式，
避免在訓練中污染正常特徵的統計量。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

# ImageNet 正規化參數（教師為 ImageNet 預訓練，輸入須以此正規化）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedTeacher(nn.Module):
    """凍結的 Wide-ResNet-50-2 教師，輸出 layer1/2/3 三尺度特徵。"""

    # 三尺度輸出的通道數與相對輸入的 stride（介面契約，供下游對齊使用）
    OUT_CHANNELS = (256, 512, 1024)
    OUT_STRIDES = (4, 8, 16)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # 載入 wide_resnet50_2；沙箱無法下載權重時請改 pretrained=False（僅供流程測試）
        if pretrained:
            weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        else:
            weights = None
        net = torchvision.models.wide_resnet50_2(weights=weights)

        # 拆出 stem 與三個 stage（layer4 不使用）
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1  # -> [B, 256, 64, 64]
        self.layer2 = net.layer2  # -> [B, 512, 32, 32]
        self.layer3 = net.layer3  # -> [B, 1024, 16, 16]

        # 凍結所有教師參數
        for p in self.parameters():
            p.requires_grad_(False)

        # 強制進入 eval（凍結 BN 統計量）
        super().train(False)

    def train(self, mode: bool = True):  # noqa: D401
        """覆寫 train()：教師永遠維持 eval，無論外部呼叫 train() 與否。

        這樣即使整個 anomaly_model 呼叫 .train()，教師的 BN 仍保持 eval，
        不會更新 running statistics，避免污染正常特徵分佈。
        """
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        """回傳 (f1, f2, f3) 三尺度教師特徵；全程 no_grad。"""
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return f1, f2, f3
