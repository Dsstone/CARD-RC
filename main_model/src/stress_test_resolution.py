"""
stress_test_resolution.py
=========================
壓力測試二：動態解析度擾動測試（Dynamic Resolution Perturbation Test）

協議（老師指定）：
  1. 模型在 256×256 訓練。
  2. 測試時直接把測試影像縮放到不同尺寸（256/320/384/448/512）餵進網路。
  3. 記錄整體 MVTec AD 平均 Image-AUROC 隨解析度上升的衰退幅度。

賣點：PEG / MS-CPE 的解析度彈性 → 換解析度不需重訓、不會崩。
對照：絕對位置編碼（--use_peg False 訓練的模型）在非 256 解析度會直接 crash，
      正好反證 PEG 的價值。

輸出：
  - 一個矩陣（res × image-AUROC），可直接填 Table V
  - 折線圖 fig_resolution_curve.png（Figure 7）
  - JSON 結果檔

用法：
  python -m src.stress_test_resolution --data ./data --ckpt_dir ./checkpoints --resolutions 256 320 384 448 512 
  # 只測結構類別（給壓力測試一用）
  python -m src.stress_test_resolution --data ./data --ckpt_dir ./checkpoints --categories transistor cable metal_nut

python -m src.stress_test_resolution `
    --data ./data `
    --ckpt_dir ./runs/mscpe_test/mscpe_rcl `
    --categories bottle cable capsule `
    --resolutions 256 320 384 448 512 `
    --out res_mscpe.json `
    --fig fig_mscpe.png

python -m src.stress_test_resolution `
    --data ./data `
    --ckpt_dir ./runs/rcl_test/with_rcl `
    --categories transistor `
    --resolutions 256 320 384 448 512 `
    --out ./T/T_res_mscpe.json `
    --fig ./T/T_fig_mscpe.png



python -m src.stress_test_resolution --data ./data `
    --ckpt_dir ./runs/rcl_test/with_rcl/1 `
    --resolutions 256 320 384 448 512 `
    --out ./runs\scoring\windows/res_full_rcl.json --fig ./runs\scoring\windows/fig_full_rcl.png



"""
import argparse
import json
from pathlib import Path
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from .dataset import MVTecTestDataset, MVTEC_CATEGORIES
from .crossmodel import build_model


@torch.no_grad()
def _load_model(ckpt_path, device):
    """載入單一類別的 checkpoint。"""
    state = torch.load(ckpt_path, map_location=device)
    lite = bool(state.get("lite", False))
    build_kwargs = {}
    for k in ("bottleneck_ch", "depth"):
        if k in state:
            build_kwargs[k] = state[k]
    model = build_model(img_size=256, teacher_pretrained=True, lite=lite, **build_kwargs).to(device)
    msd = {k: v for k, v in state["model_state"].items() if not k.endswith("gauss")}
    model.load_state_dict(msd, strict=False)
    model.eval()
    return model


@torch.no_grad()
def _scores_at_resolution(model, data_root, category, res, device, score_mode="topk", batch_size=8, num_workers=4):
    """在指定解析度下，回傳該類別所有測試影像的 (labels, scores)。

    關鍵：用 img_size=res 建 dataset，影像會被載入並縮放到 res×res，
    直接餵進模型（模型用 PEG，支援變解析度）。
    """
    ds = MVTecTestDataset(data_root=data_root, category=category, img_size=res)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    labels, scores = [], []
    for img, _mask, label, _path in loader:        # 你的 dataset 回傳 4 個值
        img = img.to(device, non_blocking=True)
        out = model(img)                            # anomaly_map 固定 (B,1,256,256)
        if score_mode == "topk":
            s = out["score"].cpu().numpy()          # top-K mean（與論文一致）
        else:
            am = out["anomaly_map"]
            s = am.flatten(1).amax(dim=1).cpu().numpy()  # 全域最大（老師原本寫法）
        scores.extend(s.tolist())
        labels.extend(label.numpy().tolist())
    return np.array(labels), np.array(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--ckpt_dir", default="./checkpoints")
    ap.add_argument("--categories", nargs="+", default=None,
                    help="預設全 15 類（壓力測試二）；指定子集可做結構靶向")
    ap.add_argument("--resolutions", type=int, nargs="+", default=[256, 320, 384, 448, 512])
    ap.add_argument("--score_mode", choices=["topk", "max"], default="topk",
                    help="topk=top-K mean（論文用）；max=全域最大（老師原碼）")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="./runs/runP2/res_resolution.json")
    ap.add_argument("--fig", default="./runs/runP2/fig_resolution_curve.png")
    args = ap.parse_args()

    cats = args.categories if args.categories else MVTEC_CATEGORIES
    print(f"類別（{len(cats)}）：{cats}")
    print(f"解析度階梯：{args.resolutions}\n")

    # 結果矩陣：res -> {category -> auroc, '__avg__' -> 平均}
    matrix = {}
    per_cat = {res: {} for res in args.resolutions}

    for res in args.resolutions:
        all_labels, all_scores = [], []
        print(f"====== 解析度 {res}x{res} ======")
        for cat in cats:
            ckpt = Path(args.ckpt_dir) / f"{cat}.pth"
            if not ckpt.exists():
                print(f"  [{cat}] 找不到 {ckpt}，跳過")
                continue
            model = _load_model(str(ckpt), args.device)
            labels, scores = _scores_at_resolution(
                model, args.data, cat, res, args.device, args.score_mode, args.batch, args.num_workers)
            if len(np.unique(labels)) > 1:
                auroc = roc_auc_score(labels, scores) * 100
                per_cat[res][cat] = auroc
                print(f"  [{cat:12s}] image-AUROC = {auroc:.2f}")
            else:
                print(f"  [{cat:12s}] 標籤單一，跳過")
            all_labels.extend(labels.tolist()); all_scores.extend(scores.tolist())
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
        # 整體平均（所有類別影像合併算，或各類別 AUROC 取平均 → 用後者，較公平）
        cat_aurocs = list(per_cat[res].values())
        avg = float(np.mean(cat_aurocs)) if cat_aurocs else float("nan")
        matrix[res] = avg
        print(f"  >>> 解析度 {res} 平均 image-AUROC = {avg:.2f}\n")

    # ---- 輸出 Table V 矩陣 ----
    print("\n====== Table V：解析度 vs 平均 image-AUROC ======")
    base = matrix[args.resolutions[0]]
    print(f"{'Resolution':>12} | {'Image-AUROC':>12} | {'Δ vs 256':>10}")
    for res in args.resolutions:
        d = matrix[res] - base
        print(f"{f'{res}x{res}':>12} | {matrix[res]:>11.2f}% | {d:>+9.2f}")

    # ---- 存 JSON ----
    out = {"avg_auroc_by_res": matrix, "per_category_by_res": per_cat,
           "resolutions": args.resolutions, "score_mode": args.score_mode}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n已存 {args.out}")

    # ---- 畫折線圖 Figure 7 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = args.resolutions
        ys = [matrix[r] for r in xs]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker="o", linewidth=2, color="#185FA5", label="CARD (ours, PEG)")
        plt.xlabel("Test resolution (px)")
        plt.ylabel("Average Image-AUROC (%)")
        plt.title("Resolution robustness on MVTec AD")
        plt.grid(True, alpha=0.3)
        plt.xticks(xs, [f"{r}" for r in xs])
        for x, y in zip(xs, ys):
            plt.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.fig, dpi=300)
        print(f"已存折線圖 {args.fig}")
    except Exception as e:
        print(f"（畫圖略過：{e}）")


if __name__ == "__main__":
    main()
