"""CMES R1 Fig. 4：細結構瑕疵在 512 px 的異常圖，固定 σ（4 px）與依尺寸縮放 σ（8 px），A 與 C（seed 0）。
色階：每張影像、每個模型以固定 σ 圖的最大值為上限。輸出 results/r1/fig4_thin_defects.png。"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT)
from src.eval_full import load_model_from_ckpt  # noqa: E402
from src.crossmodel.anomaly_model import _gaussian_kernel  # noqa: E402
from src.dataset import _build_image_transform  # noqa: E402
from analysis.common import finished_run, DATA, MAIN  # noqa: E402

PICKS = [("transistor", "cut_lead"), ("cable", "cut_inner_insulation"), ("grid", "broken"), ("screw", "scratch_neck")]
R = 512
dev = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    rows = []
    for cat, dt in PICKS:
        d = os.path.join(DATA, cat, "test", dt); f = sorted(os.listdir(d))[0]
        rows.append((cat, dt, os.path.join(d, f),
                     os.path.join(DATA, cat, "ground_truth", dt, os.path.splitext(f)[0] + "_mask.png")))
    cols = ["Image + GT", "A, σ 4 px", "A, σ 8 px", "C, σ 4 px", "C, σ 8 px"]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(len(cols) * 2.0, len(rows) * 2.0))
    for i, (cat, dt, p, mk) in enumerate(rows):
        img = np.asarray(Image.open(p).convert("RGB").resize((R, R)))
        gt = np.asarray(Image.open(mk).convert("L").resize((R, R), Image.NEAREST)) > 0
        ax[i, 0].imshow(img); ax[i, 0].contour(gt, levels=[0.5], colors="#1f6feb", linewidths=0.8)
        ax[i, 0].set_ylabel(f"{cat}\n{dt}", fontsize=8)
        x = _build_image_transform(R)(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        for j, exp in enumerate(["CARD", "CARD-RCL"]):
            model, ck = load_model_from_ckpt(os.path.join(finished_run(exp, cat, 0), "ckpt_best.pth"), dev)
            s0 = float(ck["protocol"]["gaussian_sigma"]); ms = []
            for sg in (s0, s0 * R / 256):
                model.gauss = _gaussian_kernel(sg).to(dev)
                with torch.no_grad():
                    ms.append(model(x)["anomaly_map"][0, 0].float().cpu().numpy())
            vmax = ms[0].max()
            for k, m in enumerate(ms):
                a = ax[i, 1 + 2 * j + k]
                a.imshow(img); a.imshow(m, cmap="magma", vmin=0, vmax=vmax, alpha=0.6)
                a.contour(gt, levels=[0.5], colors="#1f6feb", linewidths=0.6)
            del model; torch.cuda.empty_cache()
    for j, c in enumerate(cols):
        ax[0, j].set_title(c, fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Thin defects at 512 px with fixed and input-scaled smoothing (seed 0; colour scale per model and image)", fontsize=8)
    fig.tight_layout()
    out = os.path.join(MAIN, "results", "r1", "fig4_thin_defects.png"); fig.savefig(out, dpi=200); print(out)


if __name__ == "__main__":
    main()
