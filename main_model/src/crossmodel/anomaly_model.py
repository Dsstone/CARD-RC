"""
anomaly_model.py
================
完整的影像瑕疵「非監督」異常檢測與定位模型（Reverse Distillation）。

教師：凍結的 wide_resnet50_2，提供 ImageNet 預訓練的多尺度正常知識。
瓶頸：OCBE 將教師三尺度特徵壓縮成單一表示，過濾異常資訊。
學生：CrossViT-PEG 解碼器，從瓶頸重建出多尺度特徵。

訓練（distillation_loss）：在良品影像上最小化各尺度 cosine 距離；真實 MVTec 遮罩不進訓練。
推論（forward）：聚合各尺度 cosine 距離 → 像素級異常圖；取最大值 → 影像級分數。
"""
import math
import random
from typing import Dict, List, Tuple ,Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import PretrainedTeacher
from .ocbe import OCBE
from .crossvit_peg_decoder import CrossViTPEGDecoder


def _gaussian_kernel(sigma: float) -> torch.Tensor:
    ksize = int(2 * round(3 * sigma) + 1)
    coords = torch.arange(ksize) - ksize // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g)
    return kernel.view(1, 1, ksize, ksize)


class CrossViTRDModel(nn.Module):
    """Reverse Distillation + CrossViT-PEG decoder。"""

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
        # ---- 消融開關（預設為完整 CARD，與 v2 一致）----
        single_branch: bool = False,
        fusion: str = "cross",
        use_peg: bool = True,
        pe_type: str = "peg",
        mscpe_dilations: Sequence[int] = (1, 2, 5),
        scale_weights=(2,1,1)#(1,2,4)#(4,2,1)
    ):
        super().__init__()
        self.img_size = img_size
        self.scale_weights = scale_weights
        self.pe_type = pe_type
        self.teacher = PretrainedTeacher(pretrained=teacher_pretrained)
        self.ocbe = OCBE(
            in_channels=self.teacher.OUT_CHANNELS,
            out_channels=bottleneck_ch,
        )
        self.decoder = CrossViTPEGDecoder(
            bottleneck_ch=bottleneck_ch,
            embed_small=embed_small,
            embed_large=embed_large,
            depth=depth,
            heads_small=heads_small,
            heads_large=heads_large,
            teacher_ch=self.teacher.OUT_CHANNELS,
            teacher_strides=self.teacher.OUT_STRIDES,
            img_size=img_size,
            single_branch=single_branch,
            fusion=fusion,
            use_peg=use_peg,
            pe_type=pe_type,
            mscpe_dilations=mscpe_dilations,
        )

        self.register_buffer("gauss", _gaussian_kernel(gaussian_sigma))

    # ---- 工具：逐尺度 cosine 距離圖 ----
    @staticmethod
    def _cos_distance(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        t = F.normalize(t, dim=1)
        s = F.normalize(s, dim=1)
        cos = (t * s).sum(dim=1, keepdim=True)
        return 1.0 - cos

    def _smooth(self, amap: torch.Tensor) -> torch.Tensor:
        pad = self.gauss.shape[-1] // 2
        return F.conv2d(amap, self.gauss, padding=pad)

    def _distance_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """回傳 [D1, D2, D3]，各為 (B,1,Hk,Wk)；可接受任意解析度輸入。"""
        t1, t2, t3 = self.teacher(x)
        bn = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bn)
        return [
            self._cos_distance(t1, s1),
            self._cos_distance(t2, s2),
            self._cos_distance(t3, s3),
        ]

    def rcl_loss(
        self,
        x: torch.Tensor,
        d_base: List[torch.Tensor],
        rcl_scales: Tuple[int, ...] = (224, 288, 320),
    ) -> Tuple[torch.Tensor, int]:
        """L_RCL：替代解析度距離圖對齊 base（base 端 detach，梯度只從 alt 回流）。"""
        s = random.choice(list(rcl_scales))
        x_alt = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        d_alt = self._distance_maps(x_alt)
        rcl = x.new_zeros(())
        for k in range(3):
            target = d_base[k].detach()
            alt_resized = F.interpolate(
                d_alt[k], size=target.shape[-2:],
                mode="bilinear", align_corners=False)
            rcl = rcl + F.smooth_l1_loss(alt_resized, target)
        return rcl, s

    # ---- 訓練：只在良品影像上 ----
    def distillation_loss(
        self,
        x: torch.Tensor,
        rcl_weight: float = 0.0,
        rcl_scales: Tuple[int, ...] = (224, 288, 320),
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w1, w2, w3 = self.scale_weights
        d_base = self._distance_maps(x)
        l1 = d_base[0].mean()
        l2 = d_base[1].mean()
        l3 = d_base[2].mean()
        distill = w1 * l1 + w2 * l2 + w3 * l3
        loss = distill
        logs: Dict[str, torch.Tensor] = {
            "distill": distill.detach(),
            "l1": l1.detach(), "l2": l2.detach(), "l3": l3.detach(),
        }

        if rcl_weight > 0:
            rcl, s = self.rcl_loss(x, d_base, rcl_scales)
            loss = loss + rcl_weight * rcl
            logs["rcl"] = rcl.detach()
            logs["rcl_scale"] = torch.tensor(float(s))

        return loss, logs

    # ---- 推論：產生異常圖與分數 ----
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        t1, t2, t3 = self.teacher(x)
        bn = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bn)

        w1, w2, w3 = self.scale_weights
        d1 = self._cos_distance(t1, s1)    # (B,1,64,64)
        d2 = self._cos_distance(t2, s2)    # (B,1,32,32)
        d3 = self._cos_distance(t3, s3)    # (B,1,16,16)

        H, W = x.shape[-2:]
        a1 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)
        a2 = F.interpolate(d2, size=(H, W), mode="bilinear", align_corners=False)
        a3 = F.interpolate(d3, size=(H, W), mode="bilinear", align_corners=False)

        w_sum = w1 + w2 + w3
        anomaly_map = self._smooth((w1*a1 + w2*a2 + w3*a3)/w_sum)              # (B,1,H,W) #原始為a1 + a2 + a3
        B, C, H, W = anomaly_map.shape
        K = max(1, int(H * W * 0.001))  # 256x256 * 0.001 約等於 65 個像素
        topk_values, _ = anomaly_map.flatten(1).topk(K, dim=1)
        score = topk_values.mean(dim=1)  # (B,)

        #  上下選一種寫法

        # anomaly_map = self._smooth(a1 + a2 + a3)              # (B,1,H,W)
        # score = anomaly_map.flatten(1).amax(dim=1)            # (B,)

        return {"anomaly_map": anomaly_map, "score": score,
                "d1": d1, "d2": d2, "d3": d3}

    # ---- 工具：取出可訓練參數（排除凍結教師） ----
    def trainable_parameters(self):
        for n, p in self.named_parameters():
            if p.requires_grad:
                yield p


def build_model(img_size: int = 256, teacher_pretrained: bool = True,
                lite: bool = False, **kwargs) -> CrossViTRDModel:
    """工廠函式。

    Args:
        img_size:           輸入影像邊長
        teacher_pretrained: 是否載入 ImageNet 預訓練教師（訓練/評估務必 True）
        lite:               啟用輕量配置 ── bottleneck 1024、embed 256/384、depth 2
                            參數量約 109M → 45M、速度約 2 倍，主要為快速 baseline 與消融用。
                            bottle 這類簡單類別效能影響極小；複雜類別會略降。
        kwargs:             顯式指定可覆蓋以上預設（如 bottleneck_ch=2048）
    """
    if lite:
        cfg = dict(bottleneck_ch=1024, embed_small=256, embed_large=384,
                   depth=2, heads_small=4, heads_large=6)
        cfg.update(kwargs)
        kwargs = cfg
    # window_size 僅 windowsmodel 使用；checkpoint 可能含此欄位，略過即可
    kwargs.pop("window_size", None)
    return CrossViTRDModel(img_size=img_size, teacher_pretrained=teacher_pretrained, **kwargs)
