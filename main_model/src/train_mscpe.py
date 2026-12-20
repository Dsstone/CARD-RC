# -*- coding: utf-8 -*-
"""MS-CPE + L_RCL 訓練（多尺度條件位置編碼，搭配解析度一致性損失）。

預設 pe_type=mscpe、rcl_weight=1.0，其餘配方與 src/train.py 相同。
MS-CPE 與 L_RCL 互補：前者改位置編碼感受野，後者約束不同解析度距離圖一致。

階段一（三類小規模 A/B 對照）：
  python -m src.train_mscpe --data ./data --category bottle,cable,capsule `
    --epochs 200 --out ./runs/mscpe_test/with_rcl

  # B 組對照（PEG + L_RCL）仍用 train.py：
  python -m src.train --data ./data --category bottle,cable,capsule `
    --pe_type peg --rcl_weight 1.0 --epochs 200 --out ./runs/mscpe_test/peg_rcl

階段二（全 15 類）：
  python -m src.train_mscpe --data ./data --category all --epochs 200 `
    --out ./runs/mscpe_test/full
"""

from __future__ import annotations

from .dataset import MVTEC_CATEGORIES
from .train import build_arg_parser, train_one_category


def _parse_categories(text: str) -> list[str]:
    if text == "all":
        return list(MVTEC_CATEGORIES)
    return [c.strip() for c in text.split(",") if c.strip()]


def main() -> None:
    parser = build_arg_parser()
    parser.description = "MS-CPE + L_RCL 訓練 CARD 異常偵測模型"
    parser.set_defaults(
        pe_type="mscpe",
        mscpe_dilations=[1, 2, 5],
        rcl_weight=1.0,
        rcl_scales="224,288,320",
        rcl_warmup_epochs=50,
        rcl_ramp_epochs=30,
        model="cross",
    )
    args = parser.parse_args()

    categories = _parse_categories(args.category)
    for cat in categories:
        if cat not in MVTEC_CATEGORIES:
            print(f"警告：'{cat}' 不在標準 15 類中，仍嘗試訓練。")
        train_one_category(args, cat)


if __name__ == "__main__":
    main()
