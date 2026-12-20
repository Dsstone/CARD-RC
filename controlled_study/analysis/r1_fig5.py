"""CMES R1 Fig. 5：10 種瑕疵 × 3 種輸入尺寸的異常圖（A＝CARD 與 C＝Full RC，seed 0）。
色階：每個模型、每張影像，以該模型在 256 px 下此影像異常圖的最大值為上限（三個尺寸共用），
所以背景在 384／512 變亮，代表正常區域分數上升。輸出 results/r1/fig5_examples.png。"""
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
from src.dataset import _build_image_transform  # noqa: E402
from analysis.common import finished_run, DATA, MAIN  # noqa: E402

PICKS = [("screw", "thread_top"), ("grid", "broken"), ("capsule", "crack"), ("carpet", "thread"),
         ("zipper", "split_teeth"), ("cable", "cut_inner_insulation"), ("tile", "crack"),
         ("wood", "scratch"), ("pill", "crack"), ("metal_nut", "scratch")]
RES = [256, 384, 512]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def amap(model, path, r):
    x = _build_image_transform(r)(Image.open(path).convert("RGB")).unsqueeze(0).to(dev)
    with torch.no_grad():
        m = model(x)["anomaly_map"]
    return F.interpolate(m, size=(256, 256), mode="bilinear", align_corners=False)[0, 0].float().cpu().numpy()


def annot(rd, r, path):
    """影像分數在該類正常測試影像中的百分位，以及該類在此尺寸的 I-AUROC（%）。"""
    import json
    d = json.load(open(os.path.join(rd, f"eval_r1_res{r}.json"), encoding="utf-8"))
    norm = np.array([x["score"] for x in d["per_image"] if x["label"] == 0])
    me = [x["score"] for x in d["per_image"] if os.path.normcase(x["path"]) == os.path.normcase(path)][0]
    return 100.0 * (norm < me).mean(), 100.0 * d["i_auroc"]


def main():
    rows = []
    for cat, dt in PICKS:
        d = os.path.join(DATA, cat, "test", dt)
        f = sorted(os.listdir(d))[0]
        mk = os.path.join(DATA, cat, "ground_truth", dt, os.path.splitext(f)[0] + "_mask.png")
        rows.append((cat, dt, os.path.join(d, f), mk))
    maps = {}
    for exp in ["CARD", "CARD-RCL"]:
        for cat in sorted({r[0] for r in rows}):
            model, _ = load_model_from_ckpt(os.path.join(finished_run(exp, cat, 0), "ckpt_best.pth"), dev)
            for c, dt, p, _m in rows:
                if c == cat:
                    maps[(exp, c)] = [amap(model, p, r) for r in RES]
            del model; torch.cuda.empty_cache()
    cols = ["Image + GT"] + [f"A {r}" for r in RES] + [f"C {r}" for r in RES]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(len(cols) * 1.6, len(rows) * 1.6))
    for i, (cat, dt, p, mk) in enumerate(rows):
        img = np.asarray(Image.open(p).convert("RGB").resize((256, 256)))
        gt = np.asarray(Image.open(mk).convert("L").resize((256, 256), Image.NEAREST)) > 0
        ax[i, 0].imshow(img); ax[i, 0].contour(gt, levels=[0.5], colors="#1f6feb", linewidths=0.8)
        ax[i, 0].set_ylabel(f"{cat}\n{dt}", fontsize=7)
        for j, exp in enumerate(["CARD", "CARD-RCL"]):
            ms = maps[(exp, cat)]; vmax = ms[0].max()
            rd = finished_run(exp, cat, 0)
            for k, m in enumerate(ms):
                a = ax[i, 1 + j * 3 + k]
                pc, au = annot(rd, RES[k], p)
                a.text(3, 250, f"P{pc:.0f} | {au:.1f}", fontsize=5.5, color="white",
                       va="bottom", bbox=dict(facecolor="black", alpha=0.55, pad=1, linewidth=0))
                a.imshow(img); a.imshow(m, cmap="magma", vmin=0, vmax=vmax, alpha=0.6)
                a.contour(gt, levels=[0.5], colors="#1f6feb", linewidths=0.6)
    for j, c in enumerate(cols):
        ax[0, j].set_title(c, fontsize=8)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Anomaly maps at three input sizes (seed 0; colour scale fixed per model and image at its 256 px maximum).\n"
                 "Label: percentile of the image score among the normal test images of the category | category I-AUROC (%) at that size", fontsize=7)
    fig.tight_layout()
    out = os.path.join(MAIN, "results", "r1", "fig5_examples.png")
    fig.savefig(out, dpi=200); print(out)


if __name__ == "__main__":
    main()
