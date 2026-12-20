"""
ocbe.py
=======
One-Class Bottleneck Embedding (OCBE)，RD4AD 的關鍵模組。

把教師三尺度特徵 (layer1, layer2, layer3) 對齊到最深尺度的空間大小，
透過卷積壓縮成一個低維 bottleneck 表示，餵給學生 decoder。

物理意義：瓶頸只在「良品影像」上訓練，因此只學會「良品的多尺度共生模式」。
測試遇到異常時，異常特徵會被瓶頸壓掉，學生重建出的還是良品的樣子；
教師看到異常、學生重建良品 → 兩者差異變大 → 異常分數高。

這個資訊瓶頸是 RD 比 STPM 更強的關鍵：學生看不到原始影像，無法
「偷學」異常紋理。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn(in_ch: int, out_ch: int, stride: int = 1, ksize: int = 3) -> nn.Sequential:
    pad = ksize // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=ksize, stride=stride, padding=pad, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class OCBE(nn.Module):
    """將教師三尺度特徵融合並壓縮成 bottleneck。

    輸入: f1 (B,256,H/4,W/4), f2 (B,512,H/8,W/8), f3 (B,1024,H/16,W/16)
    輸出: bottleneck (B, out_ch, H/16, W/16)
    """

    def __init__(self, in_channels=(256, 512, 1024), out_channels: int = 2048):
        super().__init__()
        c1, c2, c3 = in_channels

        # 三尺度先用一個 3x3 conv 投影到統一中間維度，並 downsample 對齊到 stride=16
        self.proj1 = nn.Sequential(_conv_bn(c1, c1, stride=2),   # stride 4 -> 8
                                   _conv_bn(c1, c2, stride=2))   # stride 8 -> 16
        self.proj2 = _conv_bn(c2, c2, stride=2)                  # stride 8 -> 16
        self.proj3 = _conv_bn(c3, c2, stride=1)                  # stride 16

        fused_ch = c2 * 3   # 三個分支於 stride=16 拼接
        self.fuse = nn.Sequential(
            _conv_bn(fused_ch, out_channels, ksize=3),
            _conv_bn(out_channels, out_channels, ksize=3),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        p1 = self.proj1(f1)   # -> (B, c2, H/16, W/16)
        p2 = self.proj2(f2)   # -> (B, c2, H/16, W/16)
        p3 = self.proj3(f3)   # -> (B, c2, H/16, W/16)
        x = torch.cat([p1, p2, p3], dim=1)
        return self.fuse(x)   # (B, out_channels, H/16, W/16)
