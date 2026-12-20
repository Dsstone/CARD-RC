# -*- coding: utf-8 -*-
"""評估指標：Image-AUROC、Pixel-AUROC、AUPRO。

重要方向約定：label / mask 中「1 代表異常」，分數 / 異常圖「越高越異常」。
若方向反轉，AUROC 會變成 1−正確值（出現大量 <0.5）。
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from scipy.ndimage import label as _cc_label

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence]

# NumPy 2.0 起 np.trapz 改名為 np.trapezoid，這裡相容新舊版本
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _to_numpy(a: ArrayLike) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().float().numpy()
    return np.asarray(a)


def _squeeze_channel(a: np.ndarray) -> np.ndarray:
    """把 [N,1,H,W] 壓成 [N,H,W]；其餘形狀原樣回傳。"""
    if a.ndim == 4 and a.shape[1] == 1:
        return a[:, 0]
    return a


def image_auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """影像級 AUROC。labels 中 1=異常，scores 越高越異常。"""
    labels = _to_numpy(labels).reshape(-1).astype(np.int64)
    scores = _to_numpy(scores).reshape(-1).astype(np.float64)
    if labels.min() == labels.max():
        # 只有單一類別無法計算 AUROC
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: ArrayLike, score_maps: ArrayLike) -> float:
    """像素級 AUROC：所有像素攤平後計算。masks 中 1=異常像素。"""
    masks = _squeeze_channel(_to_numpy(masks))
    score_maps = _squeeze_channel(_to_numpy(score_maps))
    y = (masks.reshape(-1) > 0).astype(np.int64)
    s = score_maps.reshape(-1).astype(np.float64)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def aupro(
    masks: ArrayLike,
    score_maps: ArrayLike,
    fpr_limit: float = 0.3,
    num_thresholds: int = 512,
) -> float:
    """標準 AUPRO：每個連通的異常區域等權，積分 PRO–FPR 曲線到 FPR=fpr_limit 後正規化。

    - PRO（per-region overlap）：對每個 ground-truth 連通異常區域，
      計算門檻下被偵測到的比例，所有區域等權取平均。
    - FPR：以 ground-truth 正常像素（mask==0）為分母的偽陽率。
    """
    masks = _squeeze_channel(_to_numpy(masks)).astype(np.uint8)
    scores = _squeeze_channel(_to_numpy(score_maps)).astype(np.float64)
    n = masks.shape[0]

    structure = np.ones((3, 3), dtype=np.int32)  # 8-連通

    # 收集每個連通異常區域內的分數（1D）
    comp_scores_list = []
    for i in range(n):
        labeled, num = _cc_label(masks[i] > 0, structure)
        for c in range(1, num + 1):
            comp_scores_list.append(np.sort(scores[i][labeled == c]))

    if len(comp_scores_list) == 0:
        return float("nan")  # 測試集無任何異常區域

    # 正常像素的分數（用於 FPR）
    neg_scores = np.sort(scores[masks == 0])
    num_neg = neg_scores.size
    if num_neg == 0:
        return float("nan")

    thresholds = np.linspace(scores.min(), scores.max(), num_thresholds)

    # 以 searchsorted 向量化計算每個門檻的 PRO 與 FPR
    pro_curve = np.zeros(num_thresholds, dtype=np.float64)
    for cs in comp_scores_list:
        # 該區域中分數 >= t 的比例
        idx = np.searchsorted(cs, thresholds, side="left")
        pro_curve += (cs.size - idx) / cs.size
    pro_curve /= len(comp_scores_list)

    idx_neg = np.searchsorted(neg_scores, thresholds, side="left")
    fpr_curve = (num_neg - idx_neg) / num_neg

    # 依 FPR 升冪排序
    order = np.argsort(fpr_curve)
    fprs = fpr_curve[order]
    pros = pro_curve[order]

    # 取 FPR <= fpr_limit 的區段，並在 fpr_limit 處插值補上端點
    keep = fprs <= fpr_limit
    xs = fprs[keep]
    ys = pros[keep]
    if xs.size == 0:
        return float("nan")
    if xs[-1] < fpr_limit:
        y_end = float(np.interp(fpr_limit, fprs, pros))
        xs = np.append(xs, fpr_limit)
        ys = np.append(ys, y_end)
    # 確保從 0 起算
    if xs[0] > 0:
        y0 = float(np.interp(0.0, fprs, pros))
        xs = np.insert(xs, 0, 0.0)
        ys = np.insert(ys, 0, y0)

    area = _trapz(ys, xs)
    return float(area / fpr_limit)  # 正規化到 [0,1]
