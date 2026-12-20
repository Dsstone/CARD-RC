# -*- coding: utf-8 -*-
"""完整評估：載入 run 目錄的 ckpt_best.pth，輸出三指標並寫入 master_results.csv。

checkpoint 身分一律以「載入後跑完整評估」認定（總則 3）：
E3 的身分確認即「以 256 重評 → 與 master_results.csv 記錄比對一致」，
本腳本的 --verify 模式實作此流程。

用法：
  python -m src.eval_full --run_dir runs/E1_bottle_20260717-1200
  python -m src.eval_full --run_dir runs/E1_bottle_20260717-1200 --resolution 512
  python -m src.eval_full --run_dir runs/E1_bottle_20260717-1200 --verify   # 身分確認
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import ManifestDataset, MVTecTestDataset, VisADataset
from .metrics import image_auroc, pixel_auroc, aupro
from .crossmodel import build_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MASTER_CSV_FIELDS = ["exp_id", "category", "seed", "commit_hash",
                     "i_auroc", "p_auroc", "aupro",
                     "eval_resolution", "ckpt_path", "timestamp"]


def load_model_from_ckpt(ckpt_path: str, device: str):
    """依 checkpoint 內欄位重建相同架構並載入非教師權重。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    protocol = ckpt.get("protocol")
    if protocol is None:
        raise RuntimeError(
            f"{ckpt_path} 沒有 protocol 欄位（碩論重建前的舊 checkpoint），"
            "其推論設定曾以測試集挑選，不得與新結果混用。")
    model = build_model(
        img_size=ckpt.get("img_size", 256),
        teacher_pretrained=True,
        single_branch=ckpt.get("single_branch", False),
        fusion=ckpt.get("fusion", "cross"),
        use_peg=ckpt.get("use_peg", True),
        pe_type=ckpt.get("pe_type", "peg"),
        train_weights=protocol["train_weights"],
        infer_weights=protocol["infer_weights"],
        gaussian_sigma=protocol["gaussian_sigma"],
        gauss_pad=protocol["gauss_pad"],
        score_mode=protocol["score_mode"],
        topk_ratio=protocol["topk_ratio"],
    ).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    non_teacher_missing = [k for k in missing if not k.startswith("teacher.")
                           and not k.endswith("gauss")]
    if non_teacher_missing:
        raise RuntimeError(f"缺少非教師權重（身分不明，中止）：{non_teacher_missing[:5]}")
    if unexpected:
        raise RuntimeError(f"多餘權重（身分不明，中止）：{unexpected[:5]}")
    model.eval()
    return model, ckpt


def manifest_test_set(config: dict, resolution: int):
    """依訓練時記錄的清單重建測試集，並核對 sha256（清單被改過即中止）。"""
    from .repro import file_sha256
    path = config["test_manifest"]
    if file_sha256(path) != config["test_manifest_sha256"]:
        raise RuntimeError(f"{path} 與訓練時記錄的 sha256 不符")
    return ManifestDataset(config["manifest_root"], path, split="test", img_size=resolution)


@torch.no_grad()
def isolated_forward(model, x, mode: str, base: int = 256):
    """CMES R1-3／R4-3 教師隔離（P4）。x 為解析度 r 的影像。
    target256：距離的「目標」取自教師看 256 的特徵（上採樣到 r 網格），解碼器輸入仍來自教師看 r；
    input256 ：解碼器輸入來自教師看 256（輸出上採樣到 r 網格），目標仍為教師看 r。
    其餘（加權、平滑、影像分數）與 forward 相同。"""
    import torch.nn.functional as F
    up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    x_b = F.interpolate(x, size=(base, base), mode="bilinear", align_corners=False)
    t_r = list(model.teacher(x))
    t_b = list(model.teacher(x_b))
    if mode == "target256":
        s = list(model.decoder(model.ocbe(*t_r)))
        tgt = [up(tb, tr) for tb, tr in zip(t_b, t_r)]
    elif mode == "input256":
        s = list(model.decoder(model.ocbe(*t_b)))
        tgt = t_r
    else:
        raise ValueError(mode)
    s = [up(si, ti) if si.shape[-2:] != ti.shape[-2:] else si for si, ti in zip(s, tgt)]
    w = model.infer_weights
    H, W = x.shape[-2:]
    amap = sum(wk * F.interpolate(model._cos_distance(tk, sk), (H, W), mode="bilinear",
                                  align_corners=False) for wk, tk, sk in zip(w, tgt, s)) / sum(w)
    amap = model._smooth(amap)
    return {"anomaly_map": amap, "score": model.image_score(amap)}


def evaluate_ckpt(ckpt_path: str, resolution: int, data_root: str,
                  visa_root: str, batch: int = 8, workers: int = 4,
                  sigma_scale: bool = False, resize_back: int = 0,
                  digital_enlarge: int = 0, isolate: str = "") -> dict:
    """單一 checkpoint 於指定解析度的三指標。

    sigma_scale：高斯 σ 依解析度等比放大（σ·r/256），檢查衰退有多少來自固定寬度的後處理（CMES R1-7）。
    resize_back：影像先縮放到 resolution，再縮回 resize_back 後推論；異常圖與遮罩都在 resize_back
                 計算（CMES R1-8「縮回訓練解析度」對照）。
    """
    import torch.nn.functional as F
    from .crossmodel.anomaly_model import _gaussian_kernel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model_from_ckpt(ckpt_path, device)
    sigma_used = float(ckpt["protocol"]["gaussian_sigma"])
    if sigma_scale:
        sigma_used = sigma_used * resolution / 256.0
        model.gauss = _gaussian_kernel(sigma_used).to(device)
    category = ckpt["category"]
    dataset = ckpt.get("dataset", "mvtec")

    if dataset == "manifest":
        test_set = manifest_test_set(ckpt["config"], resolution)
    elif dataset == "visa":
        test_set = VisADataset(visa_root, category, split="test", img_size=resolution)
    else:
        test_set = MVTecTestDataset(data_root, category, img_size=resolution)
    loader = DataLoader(test_set, batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=(device == "cuda"))

    labels, scores, masks_all, maps_all, paths_all = [], [], [], [], []
    for imgs, masks, lbls, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        if resize_back:
            imgs = F.interpolate(imgs, size=(resize_back, resize_back), mode="bilinear",
                                 align_corners=False)
            masks = F.interpolate(masks.float(), size=(resize_back, resize_back), mode="nearest")
        if digital_enlarge:
            # CMES R1-5（P1）：先縮到 digital_enlarge（例如 256）再放大回 resolution，模擬「數位放大」
            small = F.interpolate(imgs, size=(digital_enlarge, digital_enlarge), mode="bilinear",
                                  align_corners=False, antialias=True)
            imgs = F.interpolate(small, size=imgs.shape[-2:], mode="bilinear", align_corners=False)
        with torch.no_grad():
            out = isolated_forward(model, imgs, isolate) if isolate else model(imgs)
        scores.extend(out["score"].float().cpu().numpy().tolist())
        labels.extend([int(x) for x in lbls.numpy().tolist()])
        paths_all.extend(list(paths))
        masks_all.append(masks[:, 0].numpy().astype(np.uint8))
        maps_all.append(out["anomaly_map"][:, 0].float().cpu().numpy())

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    masks_all = np.concatenate(masks_all, axis=0)
    maps_all = np.concatenate(maps_all, axis=0)
    # 逐影像異常圖統計（CMES R1-4：檢查異常圖是否被壓平）
    map_var = maps_all.reshape(len(maps_all), -1).var(axis=1)
    map_mean = maps_all.reshape(len(maps_all), -1).mean(axis=1)

    result = {
        "exp_id": ckpt.get("exp_id", ""),
        "run_id": ckpt.get("run_id", ""),
        "category": category,
        "dataset": dataset,
        "seed": ckpt.get("seed", -1),
        "commit_hash": ckpt.get("git_commit", ""),
        "eval_resolution": resolution,
        "i_auroc": image_auroc(labels, scores),
        "p_auroc": pixel_auroc(masks_all, maps_all),
        "aupro": aupro(masks_all, maps_all),
        "num_test": int(len(labels)),
        "num_anomaly": int((labels == 1).sum()),
        "best_epoch": int(ckpt.get("best_epoch", -1)) + 1,
        "ckpt_select": ckpt.get("ckpt_select", ""),
        "protocol": ckpt["protocol"],
        "aupro_method": "exact (all thresholds)",
        "ckpt_path": ckpt_path,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        # 逐影像分數：供成對 bootstrap／跨 seed 檢定使用
        "per_image": [{"path": p, "label": int(l), "score": float(s),
                       "map_var": float(v), "map_mean": float(m)}
                      for p, l, s, v, m in zip(paths_all, labels.tolist(), scores.tolist(),
                                               map_var.tolist(), map_mean.tolist())],
        "sigma_used": sigma_used,
        "sigma_scale": bool(sigma_scale),
        "resize_back": int(resize_back),
        "digital_enlarge": int(digital_enlarge),
        "isolate": isolate,
    }
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def append_master_csv(master_csv: str, result: dict,
                      retries: int = 20, wait_s: float = 3.0) -> None:
    """逐 run 一列，增量寫入（崩潰不失全局）。

    Windows 上防毒/索引服務可能短暫鎖住 CSV（曾致 E2/leather 寫入失敗），
    遇 PermissionError 重試最多 retries 次，每次間隔 wait_s 秒。
    """
    os.makedirs(os.path.dirname(os.path.abspath(master_csv)), exist_ok=True)
    last_err = None
    for attempt in range(retries):
        try:
            exists = os.path.exists(master_csv)
            with open(master_csv, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=MASTER_CSV_FIELDS,
                                   extrasaction="ignore")
                if not exists:
                    w.writeheader()
                w.writerow({k: result.get(k, "") for k in MASTER_CSV_FIELDS})
            return
        except PermissionError as e:
            last_err = e
            print(f"master csv 被鎖定（第 {attempt + 1}/{retries} 次），"
                  f"{wait_s}s 後重試：{e}", flush=True)
            time.sleep(wait_s)
    raise last_err


def find_master_row(master_csv: str, exp_id: str, category: str,
                    resolution: int) -> dict | None:
    if not os.path.exists(master_csv):
        return None
    with open(master_csv, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["exp_id"] == exp_id and r["category"] == category
                and int(r["eval_resolution"]) == resolution]
    return rows[-1] if rows else None


def main() -> None:
    ap = argparse.ArgumentParser(description="完整評估 CARD checkpoint")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--visa_root", default="./visa")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    # 碩論重建結果寫入獨立 csv，絕不與舊 results/master_results.csv（舊協定）混用
    ap.add_argument("--master_csv", default="./results/thesis/master_results.csv")
    ap.add_argument("--no_csv", action="store_true", help="只評估，不寫 master csv")
    ap.add_argument("--verify", action="store_true",
                    help="身分確認：與 master csv 既有 256 記錄比對（容差 5e-4）")
    ap.add_argument("--sigma_scale", action="store_true",
                    help="高斯 σ 依解析度等比放大（σ·r/256）；CMES R1-7 對照")
    ap.add_argument("--resize_back", type=int, default=0,
                    help="先縮到 --resolution 再縮回此尺寸推論（例如 256）；CMES R1-8 對照")
    ap.add_argument("--digital_enlarge", type=int, default=0,
                    help="先縮到此尺寸再放大回 --resolution（數位放大，CMES R1-5 P1）")
    ap.add_argument("--isolate", default="", choices=["", "target256", "input256"],
                    help="教師隔離（CMES R1-3／R4-3 P4）")
    ap.add_argument("--out_name", default=None,
                    help="輸出 JSON 檔名（預設 eval_full.json 或 eval_res{R}.json）")
    args = ap.parse_args()

    ckpt_path = os.path.join(args.run_dir, "ckpt_best.pth")
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"找不到 {ckpt_path}")

    if (args.sigma_scale or args.resize_back or args.digital_enlarge or args.isolate) and (not args.no_csv or not args.out_name):
        raise SystemExit("--sigma_scale／--resize_back 是對照評估，必須加 --no_csv 與 --out_name，"
                         "避免寫進 master csv 與主結果混在一起")
    result = evaluate_ckpt(ckpt_path, args.resolution, args.data,
                           args.visa_root, args.batch, args.workers,
                           sigma_scale=args.sigma_scale, resize_back=args.resize_back,
                           digital_enlarge=args.digital_enlarge, isolate=args.isolate)

    if args.verify:
        ref = find_master_row(args.master_csv, result["exp_id"],
                              result["category"], args.resolution)
        if ref is None:
            raise SystemExit("verify 失敗：master csv 無對應記錄，身分無法確認。")
        diffs = {k: abs(float(ref[k]) - result[k])
                 for k in ("i_auroc", "p_auroc", "aupro")}
        ok = all(d <= 5e-4 for d in diffs.values())
        result["identity_verified"] = ok
        result["identity_diffs"] = diffs
        print(f"[verify] {result['exp_id']}/{result['category']}｜diffs={diffs}｜"
              f"{'一致，身分確認' if ok else '不一致！身分存疑'}")
        if not ok:
            raise SystemExit("verify 失敗：重評結果與 master csv 記錄不一致。")

    out_name = args.out_name or (
        "eval_full.json" if args.resolution == 256 else f"eval_res{args.resolution}.json")
    out_path = os.path.join(args.run_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if not args.no_csv and not args.verify:
        append_master_csv(args.master_csv, result)

    print(f"[{result['exp_id']}/{result['category']}@{args.resolution}] "
          f"I-AUROC={result['i_auroc']:.4f}｜P-AUROC={result['p_auroc']:.4f}｜"
          f"AUPRO={result['aupro']:.4f}｜n={result['num_test']}｜已寫入 {out_path}")


if __name__ == "__main__":
    main()
