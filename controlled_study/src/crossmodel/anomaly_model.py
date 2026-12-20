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


def _set_bn_eval(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def _set_bn_train(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()


def _gaussian_kernel(sigma: float, truncate: float = 4.0) -> torch.Tensor:
    """2-D 高斯核；truncate=4.0 與 scipy.ndimage.gaussian_filter 預設相同（半徑 = round(truncate·σ)）。"""
    ksize = int(2 * round(truncate * sigma) + 1)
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
        # ---- 凍結的推論／損失設定（2026-11-24 碩論重建）----
        # 一律採 RD4AD 官方預設，不得依測試集調整：各層等權、σ=4、
        # scipy 等效的 reflect 邊界高斯平滑、影像分數取異常圖最大值。
        # 舊版（期刊稿）為 train/infer 權重 (2,1,1)、σ=2 零填充、top-0.1% 平均，
        # 皆曾於 MVTec 測試集上挑選，已廢止；僅可透過參數顯式重現。
        gaussian_sigma: float = 4.0,
        gauss_pad: str = "reflect",          # "reflect"（scipy 等效）| "zero"（舊版）
        train_weights: Sequence[float] = (1.0, 1.0, 1.0),
        infer_weights: Sequence[float] = (1.0, 1.0, 1.0),
        score_mode: str = "max",             # "max" | "topk"（舊版）
        topk_ratio: float = 0.001,
        # ---- 消融開關（預設為完整 CARD）----
        single_branch: bool = False,
        fusion: str = "cross",
        use_peg: bool = True,
        pe_type: str = "peg",
        mscpe_dilations: Sequence[int] = (1, 2, 5),
        scale_weights: Sequence[float] = None,   # 舊介面：同時設定 train/infer 權重
    ):
        super().__init__()
        if scale_weights is not None:
            train_weights = infer_weights = tuple(scale_weights)
        assert score_mode in ("max", "topk"), score_mode
        assert gauss_pad in ("reflect", "zero"), gauss_pad
        self.img_size = img_size
        self.train_weights = tuple(float(w) for w in train_weights)
        self.infer_weights = tuple(float(w) for w in infer_weights)
        self.scale_weights = self.infer_weights   # 舊腳本相容
        self.gaussian_sigma = float(gaussian_sigma)
        self.gauss_pad = gauss_pad
        self.score_mode = score_mode
        self.topk_ratio = float(topk_ratio)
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

        # 非持久化：σ 屬於推論協定而非學到的權重，不可隨 checkpoint 覆寫
        self.register_buffer("gauss", _gaussian_kernel(gaussian_sigma), persistent=False)

    # ---- 工具：逐尺度 cosine 距離圖 ----
    @staticmethod
    def _cos_distance(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        t = F.normalize(t, dim=1)
        s = F.normalize(s, dim=1)
        cos = (t * s).sum(dim=1, keepdim=True)
        return 1.0 - cos

    def _smooth(self, amap: torch.Tensor) -> torch.Tensor:
        pad = self.gauss.shape[-1] // 2
        if self.gauss_pad == "zero":
            return F.conv2d(amap, self.gauss, padding=pad)
        # scipy 'reflect'（d c b a | a b c d，邊界像素重複）；torch 無此模式，以翻轉拼接實作
        x = amap
        x = torch.cat([x[..., :pad, :].flip(-2), x, x[..., -pad:, :].flip(-2)], dim=-2)
        x = torch.cat([x[..., :, :pad].flip(-1), x, x[..., :, -pad:].flip(-1)], dim=-1)
        return F.conv2d(x, self.gauss)

    def image_score(self, anomaly_map: torch.Tensor) -> torch.Tensor:
        """由平滑後異常圖 (B,1,H,W) 得影像級分數 (B,)。"""
        flat = anomaly_map.flatten(1)
        if self.score_mode == "max":
            return flat.amax(dim=1)
        k = max(1, int(round(flat.shape[1] * self.topk_ratio)))
        return flat.topk(k, dim=1).values.mean(dim=1)

    def protocol(self) -> Dict[str, object]:
        """推論／損失協定（寫入 checkpoint 與結果檔，評估端據此重建）。"""
        return {
            "train_weights": list(self.train_weights),
            "infer_weights": list(self.infer_weights),
            "gaussian_sigma": self.gaussian_sigma,
            "gauss_pad": self.gauss_pad,
            "gauss_truncate": 4.0,
            "score_mode": self.score_mode,
            "topk_ratio": self.topk_ratio,
        }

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
        rcl_loss_fn: str = "huber",
        bn_eval_alt: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """L_RCL：替代解析度距離圖對齊 base（base 端 detach，梯度只從 alt 回流）。

        rcl_loss_fn: "huber"（Smooth-L1, default）或 "mse"（L-a 消融用）
        bn_eval_alt: True 時替代尺度前向期間凍結所有 BN 的 running stats，
                     防止多尺度前向污染訓練集統計量。
        """
        s = random.choice(list(rcl_scales))
        x_alt = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        if bn_eval_alt:
            _set_bn_eval(self)
        d_alt = self._distance_maps(x_alt)
        if bn_eval_alt:
            _set_bn_train(self)
        rcl = x.new_zeros(())
        for k in range(3):
            target = d_base[k].detach()
            alt_resized = F.interpolate(
                d_alt[k], size=target.shape[-2:],
                mode="bilinear", align_corners=False)
            if rcl_loss_fn == "mse":
                rcl = rcl + F.mse_loss(alt_resized, target)
            else:
                rcl = rcl + F.smooth_l1_loss(alt_resized, target)
        return rcl, s

    # ---- 訓練：只在良品影像上 ----
    def distillation_loss(
        self,
        x: torch.Tensor,
        rcl_weight: float = 0.0,
        rcl_scales: Tuple[int, ...] = (224, 288, 320),
        rcl_loss_fn: str = "huber",
        bn_eval_alt: bool = False,
        exposure_only: bool = False,
        paired_distill: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w1, w2, w3 = self.train_weights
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

        if rcl_weight > 0 and paired_distill:
            # CMES R1 對照組 DO（成對視角純蒸餾）：與 L_RCL 相同的尺度取樣、相同排程權重，
            # 第二視角只算一般蒸餾損失（不與 base 距離圖比對、無 stop-gradient 目標）。
            s = random.choice(list(rcl_scales))
            x_alt = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            d_alt = self._distance_maps(x_alt)
            pd = w1 * d_alt[0].mean() + w2 * d_alt[1].mean() + w3 * d_alt[2].mean()
            loss = loss + rcl_weight * pd
            logs["rcl"] = pd.detach()          # 沿用 rcl 欄位記錄第二視角損失
            logs["rcl_scale"] = torch.tensor(float(s))
        elif rcl_weight > 0:
            rcl, s = self.rcl_loss(x, d_base, rcl_scales, rcl_loss_fn=rcl_loss_fn,
                                   bn_eval_alt=bn_eval_alt)
            loss = loss + rcl_weight * rcl
            logs["rcl"] = rcl.detach()
            logs["rcl_scale"] = torch.tensor(float(s))
        elif exposure_only:
            # E-6 C2: always execute alt-scale forward so BN running stats are updated,
            # but weight=0 so the Huber term does not affect the loss or gradients.
            _, s = self.rcl_loss(x, d_base, rcl_scales, rcl_loss_fn=rcl_loss_fn,
                                 bn_eval_alt=False)
            logs["rcl_scale"] = torch.tensor(float(s))

        return loss, logs

    def _features_and_distances(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """回傳 ([s1,s2,s3], [D1,D2,D3])；B4 FLC 使用。"""
        t1, t2, t3 = self.teacher(x)
        bn = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bn)
        dist = [
            self._cos_distance(t1, s1),
            self._cos_distance(t2, s2),
            self._cos_distance(t3, s3),
        ]
        return [s1, s2, s3], dist

    def flc_loss(
        self,
        x: torch.Tensor,
        s_base: List[torch.Tensor],
        flc_scales: Tuple[int, ...] = (224, 288, 320),
    ) -> Tuple[torch.Tensor, int]:
        """B4 特徵級一致性損失：學生特徵跨尺度對齊（base 端 stop-gradient）。"""
        s = random.choice(list(flc_scales))
        x_alt = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        t1, t2, t3 = self.teacher(x_alt)
        bn = self.ocbe(t1, t2, t3)
        s1_alt, s2_alt, s3_alt = self.decoder(bn)
        flc = x.new_zeros(())
        for s_alt, s_b in zip([s1_alt, s2_alt, s3_alt], s_base):
            target = s_b.detach()
            alt_r = F.interpolate(s_alt, size=target.shape[-2:],
                                  mode="bilinear", align_corners=False)
            flc = flc + F.smooth_l1_loss(alt_r, target)
        return flc, s

    @torch.no_grad()
    def anomaly_map_raw(self, x: torch.Tensor) -> torch.Tensor:
        """高斯平滑前的加權異常圖 (B,1,H,W)；供 B5 TTA 平均後再平滑。

        head1 使用 ConvTranspose2d(stride=2) 精確 2× 上採樣，在非 32 倍數解析度
        （如 280、360）下可能比教師特徵多 1 個像素，此處以 interpolate 對齊。
        """
        t1, t2, t3 = self.teacher(x)
        bn = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bn)
        # 對齊：當 stride-2 deconv 因奇數尺寸差 1 像素時補齊
        if s1.shape[-2:] != t1.shape[-2:]:
            s1 = F.interpolate(s1, t1.shape[-2:], mode="bilinear", align_corners=False)
        if s2.shape[-2:] != t2.shape[-2:]:
            s2 = F.interpolate(s2, t2.shape[-2:], mode="bilinear", align_corners=False)
        if s3.shape[-2:] != t3.shape[-2:]:
            s3 = F.interpolate(s3, t3.shape[-2:], mode="bilinear", align_corners=False)
        w1, w2, w3 = self.infer_weights
        H, W = x.shape[-2:]
        a1 = F.interpolate(self._cos_distance(t1, s1), (H, W), mode="bilinear", align_corners=False)
        a2 = F.interpolate(self._cos_distance(t2, s2), (H, W), mode="bilinear", align_corners=False)
        a3 = F.interpolate(self._cos_distance(t3, s3), (H, W), mode="bilinear", align_corners=False)
        return (w1 * a1 + w2 * a2 + w3 * a3) / (w1 + w2 + w3)

    # ---- 推論：產生異常圖與分數 ----
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        t1, t2, t3 = self.teacher(x)
        bn = self.ocbe(t1, t2, t3)
        s1, s2, s3 = self.decoder(bn)

        w1, w2, w3 = self.infer_weights
        d1 = self._cos_distance(t1, s1)    # (B,1,64,64)
        d2 = self._cos_distance(t2, s2)    # (B,1,32,32)
        d3 = self._cos_distance(t3, s3)    # (B,1,16,16)

        H, W = x.shape[-2:]
        a1 = F.interpolate(d1, size=(H, W), mode="bilinear", align_corners=False)
        a2 = F.interpolate(d2, size=(H, W), mode="bilinear", align_corners=False)
        a3 = F.interpolate(d3, size=(H, W), mode="bilinear", align_corners=False)

        w_sum = w1 + w2 + w3
        anomaly_map = self._smooth((w1 * a1 + w2 * a2 + w3 * a3) / w_sum)   # (B,1,H,W)
        score = self.image_score(anomaly_map)                               # (B,)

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
