# -*- coding: utf-8 -*-
"""CARD 實驗重建（4070 Ti 精簡版）。

反向蒸餾（Reverse Distillation）+ CrossViT-PEG 之工業影像非監督異常偵測。
本套件為 2026-07 重建版：所有數字自本次重建起重新確立，
每個 run 綁定唯一 run-id、git commit hash、config dump 與 checkpoint。
"""

__all__ = ["dataset", "metrics", "crossmodel", "repro", "train", "eval_full"]
