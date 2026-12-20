# -*- coding: utf-8 -*-
"""CARD：工業影像非監督式異常偵測（反向蒸餾 + CrossViT-PEG）。

本套件以 MVTec AD 資料集為目標，採用反向蒸餾（Reverse Distillation）：
凍結的 ImageNet 教師網路提供多尺度正常特徵，可訓練的學生解碼器重建這些
特徵，師生特徵的 cosine 距離即為異常分數。只用良品影像訓練。
"""

__all__ = ["dataset", "metrics", "model"]
