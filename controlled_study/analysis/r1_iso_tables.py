"""CMES R1：教師隔離（P4）與數位放大（P1）彙整。輸出 results/r1/iso_de.md。"""
import json, os, sys
import numpy as np
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT)
from analysis.common import finished_run, MAIN  # noqa: E402
from src.dataset import MVTEC_CATEGORIES  # noqa: E402

EXPS = [("CARD", "A"), ("CARD-DO", "B"), ("CARD-RCL", "C"), ("CARD-RRA", "RRA")]
MODES = [("base", None), ("isoT", "eval_r1_isoT_res{r}.json"), ("isoI", "eval_r1_isoI_res{r}.json"),
         ("de", "eval_r1_de_res{r}.json"), ("rb", "eval_r1_rb_res{r}.json")]
METRICS = ["i_auroc", "p_auroc", "aupro"]


def load(rd, name):
    p = os.path.join(rd, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def cell(rd, mode, fn, r):
    if mode == "base":
        return load(rd, f"eval_res{r}.json") or load(rd, f"eval_r1_res{r}.json")
    return load(rd, fn.format(r=r))


def main():
    out = ["# 教師隔離（P4）與數位放大（P1）", "",
           "base＝一般推論（原圖縮放到 r）；isoT＝距離目標改用教師看 256 的特徵；isoI＝解碼器輸入改用教師看 256 的特徵；",
           "de＝數位放大（先縮到 256 再放大到 r）；rb＝縮回 256 推論。數值為 15 類中各條件都有結果的類別平均（%），",
           "seed 間為平均 ± 標準差；括號內為相對同一模型 256 px 的變化。", ""]
    for r in (384, 512):
        for met in METRICS:
            out += [f"## {met} @ {r} px", "", "| 條件 | seeds | 256 | " + " | ".join(m for m, _ in MODES) + " |",
                    "|---|---|---|" + "---|" * len(MODES)]
            for exp, lab in EXPS:
                per_seed = {m: [] for m, _ in MODES}; ref = []; ns = 0
                for seed in (0, 1, 2):
                    rows = {m: [] for m, _ in MODES}; r256 = []
                    for cat in MVTEC_CATEGORIES:
                        rd = finished_run(exp, cat, seed)
                        if rd is None:
                            continue
                        vals = {m: cell(rd, m, fn, r) for m, fn in MODES}
                        b = load(rd, "eval_full.json")
                        if any(v is None for k, v in vals.items() if k in ("base", "isoT", "isoI", "de")) or b is None:
                            continue
                        r256.append(b[met])
                        for m in rows:
                            rows[m].append(vals[m][met] if vals[m] else np.nan)
                    if not r256:
                        continue
                    ns += 1; ref.append(np.mean(r256) * 100)
                    for m in rows:
                        per_seed[m].append(np.nanmean(rows[m]) * 100 if not np.all(np.isnan(rows[m])) else np.nan)
                if not ns:
                    continue
                f = lambda a: "—" if np.all(np.isnan(a)) else (f"{np.nanmean(a):.2f}" + (f" ± {np.nanstd(a, ddof=1):.2f}" if np.sum(~np.isnan(a)) > 1 else ""))
                refm = np.mean(ref)
                cells = []
                for m, _ in MODES:
                    a = np.array(per_seed[m]); txt = f(a)
                    if txt != "—":
                        txt += f"（{np.nanmean(a) - refm:+.2f}）"
                    cells.append(txt)
                out.append(f"| {lab} | {ns} | {f(np.array(ref))} | " + " | ".join(cells) + " |")
            out.append("")
    p = os.path.join(MAIN, "results", "r1", "iso_de.md")
    open(p, "w", encoding="utf-8").write("\n".join(out)); print(p)


if __name__ == "__main__":
    main()
