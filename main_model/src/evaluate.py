# -*- coding: utf-8 -*-
"""逐類別評估 CARD 模型，輸出三指標 JSON。

用法：
  # MVTec AD
  python -m src.evaluate --dataset mvtec --data ./data --ckpt_dir ./runs/cross_mv/b_16_lr_1e-3 --category all --out ./runs/scoring/b_16_lr_1e-3.json
  # VisA
  python -m src.evaluate --dataset visa --visa_root ./visa --ckpt_dir ./runs/cross_visa/b_16_lr_5e-3 --category all --out ./runs/scoring/b_16_lr_5e-3.json --gaussian_sigma 2.0 --scale_weights "2,1,1"

注意（已知陷阱）：
- AUROC 方向：label 1=異常、分數越高越異常，請勿反轉。
- scale_weights 一致性：評估權重應與訓練損失權重一致（預設 2,1,1）。
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import MVTEC_CATEGORIES, VISA_CATEGORIES, MVTecTestDataset, VisADataset
from .metrics import image_auroc, pixel_auroc, aupro
from .crossmodel import build_model as build_cross_model
from .windowsmodel import build_model as build_windows_model


def _parse_weights(text: str) -> Tuple[float, ...]:
    return tuple(float(s) for s in text.split(",") if s.strip())


def _build_model_fn(model_type: str) -> Callable:
    """依 checkpoint 內 model 欄位選擇 cross / windows 工廠函式。"""
    return build_windows_model if model_type == "windows" else build_cross_model


def _infer_dataset_from_ckpt_dir(ckpt_dir: str) -> str | None:
    """從 ckpt_dir 內任一 .pth 的 dataset 欄位推斷資料集來源。"""
    for name in sorted(os.listdir(ckpt_dir)):
        if not name.endswith(".pth"):
            continue
        ckpt = torch.load(os.path.join(ckpt_dir, name), map_location="cpu")
        ds = ckpt.get("dataset")
        if ds in ("mvtec", "visa"):
            return ds
    return None


def _resolve_dataset(args, category: str, ckpt: dict) -> str:
    """決定單一類別評估時使用的資料集：mvtec 或 visa。"""
    if args.dataset != "auto":
        return args.dataset
    if ckpt.get("dataset") in ("mvtec", "visa"):
        return ckpt["dataset"]
    if category in VISA_CATEGORIES:
        return "visa"
    return "mvtec"


def _make_test_dataset(args, category: str, dataset: str, img_size: int):
    """依資料集來源建立測試 Dataset（皆回傳 4-tuple）。"""
    if dataset == "visa":
        return VisADataset(args.visa_root, category, split="test", img_size=img_size)
    return MVTecTestDataset(args.data, category, img_size=img_size)


@torch.no_grad()
def evaluate_one_category(args, category: str, scale_weights) -> dict:
    """載入 checkpoint、跑測試集、回傳該類別指標 dict。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(args.ckpt_dir, f"{category}.pth")
    if not os.path.exists(ckpt_path):
        return {"error": f"找不到 checkpoint：{ckpt_path}"}

    ckpt = torch.load(ckpt_path, map_location="cpu")
    img_size = ckpt.get("img_size", args.img_size)
    dataset = _resolve_dataset(args, category, ckpt)
    build_model = _build_model_fn(ckpt.get("model", "cross"))

    # 依 checkpoint 內的設定重建相同架構，再覆寫評估用的 sigma / scale_weights
    model = build_model(
        img_size=img_size,
        teacher_pretrained=args.teacher_pretrained,
        lite=ckpt.get("lite", False),
        single_branch=ckpt.get("single_branch", False),
        fusion=ckpt.get("fusion", "cross"),
        use_peg=ckpt.get("use_peg", True),
        pe_type=ckpt.get("pe_type", "peg"),
        mscpe_dilations=tuple(ckpt.get("mscpe_dilations", (1, 2, 5))),
        window_size=ckpt.get("window_size", 8),
        gaussian_sigma=args.gaussian_sigma,
        scale_weights=scale_weights,
    ).to(device)

    # 載入非教師權重（教師為 ImageNet 凍結權重，重建時已就位）
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    non_teacher_missing = [k for k in missing if not k.startswith("teacher.")]
    if non_teacher_missing:
        print(f"[{category}] 警告：缺少非教師權重 {non_teacher_missing[:5]} ...")
    if unexpected:
        print(f"[{category}] 警告：多餘權重 {unexpected[:5]} ...")
    model.eval()

    test_set = _make_test_dataset(args, category, dataset, img_size)
    loader = DataLoader(test_set, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=(device == "cuda"))

    labels, scores, masks_all, maps_all = [], [], [], []
    for imgs, masks, lbls, _paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs)  # forward 為 no_grad，固定輸出 256×256 異常圖
        scores.extend(out["score"].float().cpu().numpy().tolist())
        labels.extend([int(x) for x in lbls.numpy().tolist()])
        masks_all.append(masks[:, 0].numpy().astype(np.uint8))      # [B,H,W]
        maps_all.append(out["anomaly_map"][:, 0].float().cpu().numpy())  # [B,H,W]

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    masks_all = np.concatenate(masks_all, axis=0)
    maps_all = np.concatenate(maps_all, axis=0)

    result = {
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks_all, maps_all),
        "aupro": aupro(masks_all, maps_all, fpr_limit=args.fpr_limit),
        "num_test": int(len(labels)),
        "num_anomaly": int((labels == 1).sum()),
        "num_normal": int((labels == 0).sum()),
        "best_epoch": ckpt.get("best_epoch", -1),
    }
    print(f"[{category}] image-AUROC={result['image_auroc']:.4f}｜"
          f"pixel-AUROC={result['pixel_auroc']:.4f}｜"
          f"AUPRO={result['aupro']:.4f}｜n={result['num_test']}")
    return result


def _average(results: dict) -> dict:
    """對各類別的三指標取平均（忽略 NaN 與錯誤項）。"""
    keys = ["image_auroc", "pixel_auroc", "aupro"]
    avg = {}
    for k in keys:
        vals = [v[k] for v in results.values()
                if isinstance(v, dict) and k in v and v[k] == v[k]]  # 過濾 NaN
        avg[k] = float(np.mean(vals)) if vals else float("nan")
    avg["num_categories"] = sum(1 for v in results.values()
                                if isinstance(v, dict) and "image_auroc" in v)
    return avg


def _categories_for_args(args) -> list[str]:
    """依 --category 與 --dataset 決定要評估的類別清單。"""
    if args.category != "all":
        return [args.category]

    dataset = args.dataset
    if dataset == "auto":
        dataset = _infer_dataset_from_ckpt_dir(args.ckpt_dir) or "mvtec"
    return VISA_CATEGORIES if dataset == "visa" else MVTEC_CATEGORIES


def main():
    parser = argparse.ArgumentParser(description="評估 CARD 異常偵測模型")
    parser.add_argument("--dataset", default="auto", choices=["auto", "mvtec", "visa"],
                        help="資料集來源（auto=依 checkpoint 或類別名推斷）")
    parser.add_argument("--data", default="./data", help="MVTec AD 資料根目錄")
    parser.add_argument("--visa_root", default="./visa",
                        help="VisA 資料根目錄（原始官方格式，含 split_csv/1cls.csv）")
    parser.add_argument("--ckpt_dir", required=True, help="checkpoint 目錄")
    parser.add_argument("--category", default="all", help="類別名稱或 'all'")
    parser.add_argument("--out", default="results.json", help="輸出 JSON 路徑")
    parser.add_argument("--gaussian_sigma", type=float, default=2.0)
    parser.add_argument("--scale_weights", default="2,1,1",
                        help="異常圖加權，逗號分隔（須與訓練一致）")
    parser.add_argument("--fpr_limit", type=float, default=0.3, help="AUPRO 積分上限")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--teacher_pretrained", action="store_true", default=True)
    parser.add_argument("--no_teacher_pretrained", dest="teacher_pretrained",
                        action="store_false",
                        help="教師不載入預訓練（須與訓練時設定一致，否則無意義）")
    args = parser.parse_args()

    scale_weights = _parse_weights(args.scale_weights)
    categories = _categories_for_args(args)

    results = {}
    for cat in categories:
        try:
            results[cat] = evaluate_one_category(args, cat, scale_weights)
        except FileNotFoundError as e:
            results[cat] = {"error": str(e)}
            print(f"[{cat}] 略過：{e}")

    results["__average__"] = _average(results)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    avg = results["__average__"]
    print("\n===== 平均（共 {} 類） =====".format(avg.get("num_categories", 0)))
    print(f"Image-AUROC={avg['image_auroc']:.4f}｜"
          f"Pixel-AUROC={avg['pixel_auroc']:.4f}｜AUPRO={avg['aupro']:.4f}")
    print(f"已寫入 {args.out}")


if __name__ == "__main__":
    main()
