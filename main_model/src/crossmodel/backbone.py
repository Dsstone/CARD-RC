"""
backbone.py
===========
凍結的預訓練教師（teacher encoder）。

在反向蒸餾（Reverse Distillation）框架下，教師全程凍結、不參與訓練。
我們取 wide_resnet50_2 的 layer1 / layer2 / layer3 三個尺度作為「多尺度
正常知識」，並要求學生 decoder 在這三個尺度上「重建」教師特徵。

對 256×256 輸入：
    layer1 → (B,  256, 64, 64)   stride  4
    layer2 → (B,  512, 32, 32)   stride  8
    layer3 → (B, 1024, 16, 16)   stride 16
"""
from typing import List, Tuple
import torch
import torch.nn as nn
import torchvision


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedTeacher(nn.Module):
    """凍結的 wide_resnet50_2，輸出 layer1 / layer2 / layer3 三個尺度特徵。"""

    OUT_CHANNELS: Tuple[int, int, int] = (256, 512, 1024)   # (layer1, layer2, layer3)
    OUT_STRIDES: Tuple[int, int, int] = (4, 8, 16)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.wide_resnet50_2(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # 永遠保持 eval 以凍結 BN 統計量
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)    # (B,  256, H/4,  W/4)
        f2 = self.layer2(f1)   # (B,  512, H/8,  W/8)
        f3 = self.layer3(f2)   # (B, 1024, H/16, W/16)
        return f1, f2, f3
