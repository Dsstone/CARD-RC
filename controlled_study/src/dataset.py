# -*- coding: utf-8 -*-
"""MVTec AD 資料集載入。

資料夾結構（標準 MVTec AD）：
  <data_root>/<category>/train/good/*.png
  <data_root>/<category>/test/<defect_type>/*.png
  <data_root>/<category>/ground_truth/<defect_type>/*_mask.png

訓練只用良品（train/good）。測試含 good 與各種缺陷。
影像以 ImageNet 均值/標準差正規化；mask 以最近鄰縮放。
"""

from __future__ import annotations

import glob
import os
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

import csv

from .crossmodel.backbone import IMAGENET_MEAN, IMAGENET_STD

# MVTec AD 的 15 個類別
MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

# VisA 的 12 個物件（原始官方格式，切分見 split_csv/1cls.csv）
VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]

_IMG_EXTS = ("*.png", "*.PNG", "*.jpg", "*.jpeg", "*.bmp")


def _list_images(folder: str) -> List[str]:
    """列出資料夾下所有支援副檔名的影像，並排序確保可重現。

    用 set 去重：Windows 檔案系統不分大小寫，*.png 與 *.PNG 會匹配到同一檔，
    若不去重會造成影像被重複計入（資料量加倍、num_test 翻倍）。
    """
    files = set()
    for ext in _IMG_EXTS:
        files.update(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def _build_image_transform(img_size: int, hflip: bool = False) -> T.Compose:
    """影像前處理：resize -> (optional flip) -> ToTensor -> ImageNet 正規化。"""
    steps = [T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR)]
    if hflip:
        steps.append(T.RandomHorizontalFlip())
    steps += [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return T.Compose(steps)


class MVTecTrainDataset(Dataset):
    """訓練集：僅載入 <root>/<category>/train/good/ 的良品影像。"""

    def __init__(self, data_root: str, category: str, img_size: int = 256,
                 hflip: bool = False):
        super().__init__()
        self.category = category
        self.img_size = img_size
        good_dir = os.path.join(data_root, category, "train", "good")
        self.paths = _list_images(good_dir)
        if len(self.paths) == 0:
            raise FileNotFoundError(f"找不到訓練良品影像：{good_dir}")
        self.transform = _build_image_transform(img_size, hflip=hflip)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)  # 單張正規化後影像 [3, H, W]


class MVTecTestDataset(Dataset):
    """測試集：載入測試影像與對應 ground-truth mask。

    `__getitem__` 回傳 4 個值：(img, mask, label, path)
      - img:   正規化後影像張量 [3, H, W]
      - mask:  ground-truth 二值遮罩 [1, H, W]（good 影像為全零）
      - label: 0=正常、1=異常（AUROC 方向：1 代表異常，不可反）
      - path:  影像路徑（字串）
    """

    def __init__(self, data_root: str, category: str, img_size: int = 256):
        super().__init__()
        self.category = category
        self.img_size = img_size
        self.transform = _build_image_transform(img_size)

        test_dir = os.path.join(data_root, category, "test")
        gt_dir = os.path.join(data_root, category, "ground_truth")
        if not os.path.isdir(test_dir):
            raise FileNotFoundError(f"找不到測試資料夾：{test_dir}")

        self.samples: List[Tuple[str, str, int]] = []  # (img_path, mask_path 或 "", label)
        for defect_type in sorted(os.listdir(test_dir)):
            defect_dir = os.path.join(test_dir, defect_type)
            if not os.path.isdir(defect_dir):
                continue
            for img_path in _list_images(defect_dir):
                if defect_type == "good":
                    self.samples.append((img_path, "", 0))  # 正常：無 mask
                else:
                    # 缺陷影像對應 ground_truth/<defect_type>/<name>_mask.png
                    name = os.path.splitext(os.path.basename(img_path))[0]
                    mask_path = os.path.join(gt_dir, defect_type, f"{name}_mask.png")
                    if not os.path.exists(mask_path):
                        # 某些版本命名無 _mask 後綴，退而求其次
                        alt = os.path.join(gt_dir, defect_type, f"{name}.png")
                        if not os.path.exists(alt):
                            # 缺遮罩不可靜默補零（會使 P-AUROC/AUPRO 失真）
                            raise FileNotFoundError(f"異常影像缺少遮罩：{img_path}")
                        mask_path = alt
                    self.samples.append((img_path, mask_path, 1))

        if len(self.samples) == 0:
            raise FileNotFoundError(f"測試集為空：{test_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_mask(self, mask_path: str, label: int) -> torch.Tensor:
        """載入並以最近鄰縮放 mask；good 或缺檔時回傳全零。"""
        if label == 0 or not mask_path or not os.path.exists(mask_path):
            return torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)
        m = Image.open(mask_path).convert("L")
        m = m.resize((self.img_size, self.img_size), resample=Image.NEAREST)
        arr = np.asarray(m, dtype=np.float32)
        arr = (arr > 0).astype(np.float32)  # 二值化：>0 視為異常像素
        return torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]

    def __getitem__(self, idx: int):
        img_path, mask_path, label = self.samples[idx]
        img = self.transform(Image.open(img_path).convert("RGB"))
        mask = self._load_mask(mask_path, label)
        return img, mask, label, img_path


def _load_binary_mask(mask_path: str, label: int, img_size: int) -> torch.Tensor:
    """載入並以最近鄰縮放 mask 後二值化；normal 或缺檔回傳全零 [1,H,W]。"""
    if label == 0 or not mask_path or not os.path.exists(mask_path):
        return torch.zeros(1, img_size, img_size, dtype=torch.float32)
    m = Image.open(mask_path).convert("L")
    m = m.resize((img_size, img_size), resample=Image.NEAREST)
    arr = (np.asarray(m, dtype=np.float32) > 0).astype(np.float32)  # >0 視為異常像素
    return torch.from_numpy(arr).unsqueeze(0)


class ManifestDataset(Dataset):
    """以 CSV 清單定義的資料集（MIAD 汙染實驗等）。

    CSV 欄位：image, mask, label[, defect_type, is_contaminated]；路徑相對於 root。
    split="train"：回傳影像張量（與 MVTecTrainDataset 相同；汙染影像照樣當成良品訓練）。
    split="test" ：回傳 (img, mask, label, path)，與 MVTecTestDataset 相同。
    """

    def __init__(self, root: str, manifest: str, split: str = "test", img_size: int = 256):
        super().__init__()
        if split not in ("train", "test"):
            raise ValueError(split)
        self.split = split
        self.img_size = img_size
        self.transform = _build_image_transform(img_size)
        self.samples: List[Tuple[str, str, int]] = []
        with open(manifest, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                img = os.path.normpath(os.path.join(root, row["image"]))
                mask = row.get("mask", "").strip()
                mask = os.path.normpath(os.path.join(root, mask)) if mask else ""
                label = int(row["label"])
                if split == "test" and label == 1 and not os.path.exists(mask):
                    raise FileNotFoundError(f"異常影像缺少遮罩：{img}")
                self.samples.append((img, mask, label))
        if not self.samples:
            raise FileNotFoundError(f"清單為空：{manifest}")
        missing = [s[0] for s in self.samples[:50] if not os.path.exists(s[0])]
        if missing:
            raise FileNotFoundError(f"找不到影像（root={root}）：{missing[0]}")
        self.paths = [s[0] for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path, label = self.samples[idx]
        img = self.transform(Image.open(img_path).convert("RGB"))
        if self.split == "train":
            return img
        return img, _load_binary_mask(mask_path, label, self.img_size), label, img_path


class VisADataset(Dataset):
    """VisA 資料集（原始官方格式），依 split_csv/1cls.csv 切分。

    與提示詞宣稱不同：VisA 並未轉成 MVTec 格式，實際結構為
      <visa_root>/<object>/Data/Images/Normal/*.JPG    （正常）
      <visa_root>/<object>/Data/Images/Anomaly/*.JPG   （異常）
      <visa_root>/<object>/Data/Masks/Anomaly/*.png    （異常 mask）
    train/test 切分與影像/遮罩相對路徑記在 <visa_root>/split_csv/1cls.csv
    （欄位：object, split, label, image, mask）。

    `__getitem__` 回傳與 MVTecTestDataset 相同的 4-tuple：(img, mask, label, path)
      - label：0=normal、1=anomaly（AUROC 方向：1 代表異常，不可反）
      - mask：[1,H,W]，normal 或無 mask 時全零

    參數 split 取 "test"（預設，供評估）或 "train"（全為正常，供訓練取 img）。
    """

    def __init__(self, visa_root: str, category: str, split: str = "test",
                 img_size: int = 256, csv_path: str = None):
        super().__init__()
        if category not in VISA_CATEGORIES:
            print(f"警告：'{category}' 不在標準 VisA 12 物件中，仍嘗試載入。")
        self.category = category
        self.split = split
        self.img_size = img_size
        self.transform = _build_image_transform(img_size)

        csv_path = csv_path or os.path.join(visa_root, "split_csv", "1cls.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到 VisA 切分檔：{csv_path}")

        # (img_path, mask_path 或 ""，label)
        self.samples: List[Tuple[str, str, int]] = []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["object"] != category or row["split"] != split:
                    continue
                label = 1 if row["label"].strip().lower() == "anomaly" else 0
                img_path = os.path.normpath(os.path.join(visa_root, row["image"]))
                mask_rel = row.get("mask", "").strip()
                mask_path = os.path.normpath(os.path.join(visa_root, mask_rel)) if mask_rel else ""
                self.samples.append((img_path, mask_path, label))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"VisA 切分為空：object={category}, split={split}（檢查 {csv_path}）")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path, label = self.samples[idx]
        img = self.transform(Image.open(img_path).convert("RGB"))
        mask = _load_binary_mask(mask_path, label, self.img_size)
        return img, mask, label, img_path
