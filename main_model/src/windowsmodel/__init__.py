# -*- coding: utf-8 -*-
"""CARD 模型子套件。

匯出：
- PretrainedTeacher：凍結的 Wide-ResNet-50-2 教師。
- OCBE：單一瓶頸（One-Class Bottleneck Embedding）。
- CrossViTPEGDecoder：雙分支多尺度 ViT 學生解碼器。
- CrossViTRDModel / build_model：整合反向蒸餾模型與工廠函式。
"""

from .backbone import (
    PretrainedTeacher,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from .ocbe import OCBE
from .crossvit_peg_decoder import CrossViTPEGDecoder
from .anomaly_model import CrossViTRDModel, build_model

__all__ = [
    "PretrainedTeacher",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "OCBE",
    "CrossViTPEGDecoder",
    "CrossViTRDModel",
    "build_model",
]
