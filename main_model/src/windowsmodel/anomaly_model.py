# -*- coding: utf-8 -*-
"""CARD 整合模型：反向蒸餾 + CrossViT-PEG。

資料流：
  x -> 教師(凍結) -> (T1,T2,T3)
                  -> OCBE -> bottleneck [B,2048,16,16]
                          -> 學生解碼器 -> (S1,S2,S3)
  異常分數 = 各尺度 cosine 距離 Dk = 1 - cos(Tk, Sk)
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import PretrainedTeacher
from .ocbe import OCBE
from .crossvit_peg_decoder import CrossViTPEGDecoder


class GaussianBlur2d(nn.Module):
    """固定參數的可分離高斯平滑（depthwise），用於平滑異常圖。"""

    def __init__(self, sigma: float = 2.0, channels: int = 1):
        super().__init__()
        self.sigma = sigma
        self.channels = channels
        radius = int(math.ceil(4.0 * sigma))  # 截斷半徑（scipy 預設 truncate=4）
        self.radius = radius
        coords = torch.arange(2 * radius + 1, dtype=torch.float32) - radius
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        # 註冊為 buffer，隨模型搬到對應 device/dtype
        self.register_buffer("kernel_x", g.view(1, 1, 1, -1).repeat(channels, 1, 1, 1))
        self.register_buffer("kernel_y", g.view(1, 1, -1, 1).repeat(channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.radius
        kx = self.kernel_x.to(dtype=x.dtype)
        ky = self.kernel_y.to(dtype=x.dtype)
        x = F.pad(x, (r, r, 0, 0), mode="reflect")
        x = F.conv2d(x, kx, groups=self.channels)
        x = F.pad(x, (0, 0, r, r), mode="reflect")
        x = F.conv2d(x, ky, groups=self.channels)
        return x


def cosine_distance_map(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """沿通道維度做 L2 normalize 後內積，回傳 D = 1 - cos，形狀 [B,1,H,W]。"""
    t = F.normalize(t, p=2, dim=1)
    s = F.normalize(s, p=2, dim=1)
    cos = (t * s).sum(dim=1, keepdim=True)  # [B,1,H,W]
    return 1.0 - cos


class CrossViTRDModel(nn.Module):
    """反向蒸餾異常偵測模型（CARD）。"""

    def __init__(
        self,
        img_size: int = 256,
        teacher_pretrained: bool = True,
        bottleneck_ch: int = 2048,
        embed_small: int = 384,
        embed_large: int = 512,
        depth: int = 3,
        heads_small: int = 6,
        heads_large: int = 8,
        gaussian_sigma: float = 2.0,
        scale_weights: Tuple[float, float, float] = (2, 1, 1),
        single_branch: bool = False,
        fusion: str = "cross",
        use_peg: bool = True,
        window_size: int = 8,
        top_k_ratio: float = 1e-3,
    ):
        super().__init__()
        self.img_size = img_size
        self.scale_weights = tuple(float(w) for w in scale_weights)
        self.top_k_ratio = top_k_ratio
        self.window_size = window_size  # 視窗式 cross-attention 的粗分支視窗大小

        # 教師（凍結）
        self.teacher = PretrainedTeacher(pretrained=teacher_pretrained)
        teacher_ch = self.teacher.OUT_CHANNELS  # (256, 512, 1024)

        # 瓶頸
        self.ocbe = OCBE(in_channels=teacher_ch, out_channels=bottleneck_ch)

        # 學生解碼器（重建頭通道對齊教師三尺度）
        self.decoder = CrossViTPEGDecoder(
            bottleneck_ch=bottleneck_ch,
            embed_small=embed_small,
            embed_large=embed_large,
            depth=depth,
            heads_small=heads_small,
            heads_large=heads_large,
            out_channels=teacher_ch,
            img_size=img_size,
            single_branch=single_branch,
            fusion=fusion,
            use_peg=use_peg,
            window_size=window_size,
        )

        self.blur = GaussianBlur2d(sigma=gaussian_sigma, channels=1)

    # ------------------------------------------------------------------ #
    def train(self, mode: bool = True):
        """切換訓練模式，但教師永遠維持 eval（凍結 BN）。"""
        super().train(mode)
        self.teacher.eval()  # 覆寫後的 train() 本身就強制 eval，這裡再確保一次
        return self

    # ------------------------------------------------------------------ #
    def _student_features(self, x: torch.Tensor):
        """教師 -> OCBE -> 學生，回傳 ((T1,T2,T3),(S1,S2,S3))。"""
        t1, t2, t3 = self.teacher(x)            # 已 detach（教師 no_grad）
        bottleneck = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bottleneck)
        return (t1, t2, t3), (s1, s2, s3)

    def _distance_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """回傳 [D1, D2, D3]，每個 [B,1,Hk,Wk]；可接受任意解析度輸入。"""
        (t1, t2, t3), (s1, s2, s3) = self._student_features(x)
        d1 = cosine_distance_map(t1, s1)
        d2 = cosine_distance_map(t2, s2)
        d3 = cosine_distance_map(t3, s3)
        return [d1, d2, d3]

    # ------------------------------------------------------------------ #
    def distillation_loss(
        self,
        x: torch.Tensor,
        rcl_weight: float = 0.0,
        rcl_scales: Tuple[int, ...] = (192, 320, 384),
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """加權蒸餾損失；rcl_weight>0 時加上 L_RCL（解析度不變性損失）。

        L = 2*mean(D1) + 1*mean(D2) + 1*mean(D3)（淺層 D1 加倍）。
        """
        w = self.scale_weights
        d_base = self._distance_maps(x)  # base 解析度
        loss = w[0] * d_base[0].mean() + w[1] * d_base[1].mean() + w[2] * d_base[2].mean()
        logs = {
            "d1": float(d_base[0].mean().item()),
            "d2": float(d_base[1].mean().item()),
            "d3": float(d_base[2].mean().item()),
        }

        if rcl_weight > 0:
            # 隨機抽一個替代解析度，做第二次 forward
            s = random.choice(list(rcl_scales))
            x_alt = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            d_alt = self._distance_maps(x_alt)
            rcl = x.new_zeros(())
            for k in range(3):
                target = d_base[k].detach()  # base 端 detach 當目標
                alt_resized = F.interpolate(
                    d_alt[k], size=target.shape[-2:],
                    mode="bilinear", align_corners=False)
                rcl = rcl + F.mse_loss(alt_resized, target)  # 梯度只從 D_alt 回流
            loss = loss + rcl_weight * rcl
            logs["rcl"] = float(rcl.item())
            logs["rcl_scale"] = float(s)

        logs["loss"] = float(loss.item())
        return loss, logs

    # ------------------------------------------------------------------ #
    def _anomaly_map(self, x: torch.Tensor) -> torch.Tensor:
        """三尺度距離圖 -> 上採樣 -> 加權正規化求和 -> 高斯平滑，固定輸出 [B,1,img_size,img_size]。"""
        d_maps = self._distance_maps(x)
        w = self.scale_weights
        size = (self.img_size, self.img_size)
        amap = x.new_zeros((x.shape[0], 1, *size))
        for k in range(3):
            up = F.interpolate(d_maps[k], size=size, mode="bilinear", align_corners=False)
            amap = amap + w[k] * up
        amap = amap / sum(w)             # 加權正規化求和 A = (2a1+a2+a3)/4
        amap = self.blur(amap)           # 高斯平滑 σ
        return amap

    def _image_score(self, amap: torch.Tensor) -> torch.Tensor:
        """影像級分數 = 異常圖 top-K 平均，K = ceil(ρ·H·W)。分數越高越異常。"""
        b, _, h, w = amap.shape
        k = max(1, int(math.ceil(self.top_k_ratio * h * w)))
        flat = amap.reshape(b, -1)
        topk = torch.topk(flat, k=k, dim=1).values
        return topk.mean(dim=1)  # [B]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """推論：回傳異常圖（固定 256×256）、影像分數與三尺度距離圖。"""
        d_maps = self._distance_maps(x)
        # 重新用 d_maps 組異常圖（避免重複跑網路）
        w = self.scale_weights
        size = (self.img_size, self.img_size)
        amap = x.new_zeros((x.shape[0], 1, *size))
        for k in range(3):
            up = F.interpolate(d_maps[k], size=size, mode="bilinear", align_corners=False)
            amap = amap + w[k] * up
        amap = amap / sum(w)
        amap = self.blur(amap)
        score = self._image_score(amap)
        return {
            "anomaly_map": amap,   # [B,1,256,256]
            "score": score,        # [B]
            "d1": d_maps[0],
            "d2": d_maps[1],
            "d3": d_maps[2],
        }


# --------------------------------------------------------------------------- #
def build_model(
    img_size: int = 256,
    teacher_pretrained: bool = True,
    lite: bool = False,
    **kwargs,
) -> CrossViTRDModel:
    """工廠函式。lite 模式用較小配置供快速流程測試（結果無意義）。"""
    if lite:
        config = dict(
            bottleneck_ch=512,
            embed_small=96,
            embed_large=128,
            depth=1,
            heads_small=3,
            heads_large=4,
            window_size=8,
        )
    else:
        config = dict(
            bottleneck_ch=2048,
            embed_small=384,
            embed_large=512,
            depth=3,
            heads_small=6,
            heads_large=8,
            window_size=8,
        )
    # kwargs 可覆寫任何配置（含消融旗標 single_branch / fusion / use_peg）
    kwargs.pop("pe_type", None)
    kwargs.pop("mscpe_dilations", None)
    config.update(kwargs)
    return CrossViTRDModel(
        img_size=img_size,
        teacher_pretrained=teacher_pretrained,
        **config,
    )
