# -*- coding: utf-8 -*-
"""CMES 97559 R1：修訂稿新增表格（Tables 6–10、12、14、15、17）與 Fig. 3 的 LaTeX／PDF。

數字與回覆信同源：沿用 tools/r1_letter_numbers.py 的載入與配對統計（seed 層級平均、樣本標準差、
95% t 區間、同號 seed 數、類別層級 Wilcoxon），另加入 RRA（CARD-RRA）。
每張表輸出成完整的 table 環境，開頭放 \\revcolor（修訂標色開關，定義在 main_revised.tex）。

輸出：docs/r1/manuscript_tex/tables/tab*.tex、docs/r1/manuscript_tex/figures/fig3_controlled.pdf
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT)
import analysis.r1_letter_numbers as L  # noqa: E402

L.COND = {"CARD": "A", "CARD-DO": "B", "CARD-RCL": "C", "CARD-RRA": "RRA", "RD4AD": "RD4AD"}
from analysis.r1_iso_tables import cell as iso_cell, load as iso_load  # noqa: E402
from analysis.common import finished_run, MAIN  # noqa: E402
from src.dataset import MVTEC_CATEGORIES  # noqa: E402

TEX = os.path.join(MAIN, "results", "tex")
TDIR = os.path.join(TEX, "tables")
RES = [256, 320, 384, 448, 512]
NAME = {"A": "A, base-only", "B": "B, paired-view distillation", "C": "C, full RC",
        "RRA": "Random-scale aug.", "RD4AD": "RD4AD (convolutional)"}
SHORT = {"A": "A", "B": "B", "C": "C", "RRA": "RSA", "RD4AD": "RD4AD"}
EXP = {"A": "CARD", "B": "CARD-DO", "C": "CARD-RCL", "RRA": "CARD-RRA"}


def pm(x, d=2):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "--"
    m = x.mean()
    ms_ = f"$-${abs(m):.{d}f}" if m < -0.5 * 10 ** -d else f"{abs(m) if abs(m) < 0.5 * 10 ** -d else m:.{d}f}"
    return f"{ms_} $\\pm$ {x.std(ddof=1):.{d}f}" if len(x) > 1 else ms_


def sgn(v):
    return f"$-${abs(v):.2f}" if v < 0 else f"{v:.2f}"


def table(label, caption, colspec, head, rows, size="\\small", note=None):
    out = ["\\begin{table}[H]", "\\revcolor", "\\centering", f"\\tablesize{{{size}}}",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\setlength{\\tabcolsep}{4pt}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
           head + "\\\\", "\\midrule"]
    out += [r if r.startswith("\\") else r + "\\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    if note:
        out += ["\\par\\vspace{2pt}", f"\\begin{{minipage}}{{\\linewidth}}\\footnotesize {note}\\end{{minipage}}"]
    out += ["\\end{table}", ""]
    return "\n".join(out)


def write(name, s):
    os.makedirs(TDIR, exist_ok=True)
    open(os.path.join(TDIR, name), "w", encoding="utf-8").write(s)
    print("wrote", name)


def main():
    base = L.load(lambda b: not b.startswith("eval_r1"))
    mv = base[base.ds == "mvtec"]
    piv = mv.pivot_table(index=["c", "cat", "seed"], columns="res", values=["i", "p", "pro"])
    per_seed = mv.groupby(["c", "seed", "res"])[["i", "p", "pro"]].mean()
    nruns = mv[mv.res == 256].groupby("c").size()

    # ---------- Table 6 ----------
    order = ["A", "B", "C", "RRA", "RD4AD"]
    G = {c: per_seed.loc[c].i.unstack("res") for c in order}
    rows = [f"{r} & " + " & ".join(pm(G[c][r]) for c in order) for r in RES]
    rows.append("\\midrule")
    for r in (384, 512):
        rows.append(f"$\\Delta({r})$ & " + " & ".join(pm(G[c][r] - G[c][256]) for c in order))
    write("tab06_controlled.tex", table(
        "tab:tab-6",
        "Controlled study on MVTec AD: I-AUROC (\\%) at each input size $r$ (px) and the declines $\\Delta(384)$ and "
        "$\\Delta(512)$ (points), mean $\\pm$ sample standard deviation over the seeds $\\{0, 1, 2\\}$ of the "
        "15-category means. A: base-only; B: paired-view distillation; C: full RC; RSA: random-scale augmentation "
        "(Section~\\ref{sect:s3dot6}); RD4AD: convolutional RD4AD. All conditions are trained at 256\\px{} with the "
        "protocol of \\tabref{tab:tab-1}; the test images are resampled from the original images (protocol P3, "
        "Section~\\ref{sect:s4dot4}). Completed runs out of 15 categories $\\times$ 3 seeds: A, C and RD4AD "
        f"{nruns['A']}, B {nruns['B']}, RSA {nruns['RRA']}; diverged runs were stopped and not repeated (B: hazelnut "
        "and pill in all seeds, screw in seed 1; RSA: hazelnut in seeds 0 and 2), so the means of these two "
        "conditions cover fewer categories. Paired comparisons on common categories are given in \\tabref{tab:tab-7}.",
        "lccccc", "\\textbf{\\textit{r}} & \\textbf{A} & \\textbf{B} & \\textbf{C} & \\textbf{RSA} & \\textbf{RD4AD}",
        rows, size="\\scriptsize"))

    # ---------- Table 7 ----------
    rows = []
    comps = [("A", "B", ""), ("B", "C", ""), ("A", "C", ""), ("A", "RRA", ""), ("C", "RRA", ""), ("RD4AD", "A", "")]
    SH = {"A": "A", "B": "B", "C": "C", "RRA": "RSA", "RD4AD": "RD4AD"}
    for a, b, lab in comps:
        for k, r in enumerate((384, 512)):
            sd, cd, common = L.paired(piv, a, b, r)
            x = sd.values
            m, s = x.mean(), x.std(ddof=1)
            h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
            same = int((np.sign(x) == np.sign(m)).sum())
            w = stats.wilcoxon(cd.values).pvalue
            first = f"{SH[b]} $-$ {SH[a]}" if k == 0 else " "
            rows.append(f"{first} & {r} & {sgn(m)} $\\pm$ {s:.2f} & [{sgn(m - h)}, {sgn(m + h)}] & {same}/{len(x)} & "
                        f"{(cd > 0).sum()}/{(cd < 0).sum()} & {w:.4f} ({len(cd)})")
        rows.append("\\midrule" if (a, b) != comps[-1][:2] else "")
    rows = [r for r in rows if r][:-1] if rows[-1] == "\\midrule" else [r for r in rows if r]
    write("tab07_paired.tex", table(
        "tab:tab-7",
        "Paired differences of the I-AUROC decline $\\Delta(r)$ between conditions (points; a positive value means "
        "that the second-named condition declines less). Differences are formed per category and seed on the "
        "categories completed by both conditions, averaged over categories for each seed, and summarized by the mean "
        "$\\pm$ standard deviation over seeds, the 95\\% $t$-interval and the number of seeds with the sign of the "
        "mean. B $-$ A: effect of exposure to the additional scale; C $-$ B: effect of the consistency term; C $-$ A: "
        "full RC recipe; RSA: random-scale augmentation; A $-$ RD4AD: dual-branch decoder versus the convolutional "
        "RD4AD. ``Cat.\\ $+$/$-$'': categories (seed-averaged) with a positive/negative difference; $p$: two-sided "
        "Wilcoxon signed-rank test over categories ($n$ in parentheses).",
        "lcccccc", "\\textbf{Difference} & \\textbf{\\textit{r}} & \\textbf{Mean $\\pm$ sd} & "
        "\\textbf{95\\% interval} & \\textbf{Seeds} & \\textbf{Cat.\\ $+$/$-$} & \\textbf{$p$ ($n$)}",
        rows, size="\\scriptsize"))

    # ---------- Table 8 ----------
    sig = L.load(lambda b: b.startswith("eval_r1_sig_res"))
    sig = sig[sig.ds == "mvtec"]
    sps = sig.groupby(["c", "seed", "res"])[["i", "p", "pro"]].mean()
    rows = []
    for r, lab in [(256, "4"), (384, "4"), (384, "6"), (512, "4"), (512, "8")]:
        cells = []
        for c in ["A", "C"]:
            src = per_seed if lab == "4" else sps
            g = src.loc[c].xs(r, level="res")
            cells += [pm(g[m]) for m in ("i", "p", "pro")]
        rows.append(f"{r} & {lab} & " + " & ".join(cells))
    write("tab08_pixel.tex", table(
        "tab:tab-8",
        "Image- and pixel-level accuracy (\\%) of the base-only (A) and full RC (C) conditions with the fixed "
        "smoothing width of the controlled study ($\\sigma = 4$\\px) and with a width scaled to the input size "
        "($\\sigma = 4r/256$\\px), mean $\\pm$ standard deviation over three seeds. Ground-truth masks are resized "
        "to the input size with nearest-neighbour interpolation.",
        "cccccccc", "\\textbf{\\textit{r}} & $\\boldsymbol{\\sigma}$ \\textbf{(px)} & \\multicolumn{3}{c}{\\textbf{A, base-only}} & "
        "\\multicolumn{3}{c}{\\textbf{C, full RC}}\\\\\n & & \\textbf{I-AUROC} & \\textbf{P-AUROC} & \\textbf{AUPRO} & "
        "\\textbf{I-AUROC} & \\textbf{P-AUROC} & \\textbf{AUPRO}",
        rows, size="\\scriptsize"))

    # ---------- Table 9 ----------
    cat = mv[mv.res.isin([256, 384])].pivot_table(index=["cat", "seed"], columns=["c", "res"], values="i")
    d = {c: (cat[(c, 384)] - cat[(c, 256)]) for c in ["A", "B", "C"]}
    ca = d["C"] - d["A"]
    rows = []
    for k in MVTEC_CATEGORIES:
        f = lambda s: pm(s.xs(k, level="cat").dropna().values) if s.xs(k, level="cat").notna().any() else "--"
        rows.append(f"{k.replace('_', chr(92) + '_')} & {f(d['A'])} & {f(d['B'])} & {f(d['C'])} & {f(ca)} & "
                    f"{f(cat[('C', 384)])}")
    g384 = per_seed.xs(384, level="res").i
    rows.append("\\midrule")
    rows.append(f"Mean (15 categories) & {pm(d['A'].groupby('seed').mean())} & -- & {pm(d['C'].groupby('seed').mean())} & "
                f"{pm(ca.groupby('seed').mean())} & {pm(g384.loc['C'])}")
    write("tab09_cat384.tex", table(
        "tab:tab-9",
        "Per-category change of I-AUROC from 256 to 384\\px{} (points) for conditions A, B and C, the paired "
        "difference C $-$ A, and the I-AUROC of C at 384\\px{} (\\%), mean $\\pm$ standard deviation over three "
        "seeds (B: completed seeds only; ``--'': diverged in all seeds). The mean of C lies above 95\\% in every seed "
        "(95.74, 95.69 and 95.90\\%).",
        "lccccc", "\\textbf{Category} & $\\boldsymbol{\\Delta(384)}$ \\textbf{A} & $\\boldsymbol{\\Delta(384)}$ \\textbf{B} & "
        "$\\boldsymbol{\\Delta(384)}$ \\textbf{C} & \\textbf{C $-$ A} & \\textbf{C at 384\\px}",
        rows, size="\\scriptsize"))

    # ---------- Table 10 / Table 15 (isolation, digital enlargement) ----------
    def iso_stats(exp, r, met):
        out = {m: [] for m in ("ref", "base", "isoT", "isoI", "de")}
        for seed in (0, 1, 2):
            acc = {m: [] for m in out}
            for c in MVTEC_CATEGORIES:
                rd = finished_run(exp, c, seed)
                if rd is None:
                    continue
                v = {m: iso_cell(rd, m, f"eval_r1_{m}_res{{r}}.json", r) for m in ("base", "isoT", "isoI", "de")}
                b = iso_load(rd, "eval_full.json")
                if b is None or any(x is None for x in v.values()):
                    continue
                acc["ref"].append(b[met])
                for m in v:
                    acc[m].append(v[m][met])
            if acc["ref"]:
                for m in out:
                    out[m].append(np.mean(acc[m]) * 100)
        return {m: np.array(v) for m, v in out.items()}

    rows10, rows15 = [], []
    for c in ["A", "B", "C", "RRA"]:
        si, sp = iso_stats(EXP[c], 512, "i_auroc"), iso_stats(EXP[c], 512, "aupro")
        rows10.append(f"{SHORT[c]} & " + " & ".join(pm(si[m]) for m in ("base", "isoT", "isoI")) + " & "
                      + " & ".join(pm(sp[m]) for m in ("base", "isoT", "isoI")))
        rows15.append(f"{SHORT[c]} & {pm(si['base'])} & {pm(si['de'])} & {pm(si['base'] - si['ref'])} & "
                      f"{pm(si['de'] - si['ref'])} & {pm(sp['base'])} & {pm(sp['de'])}")
    write("tab10_isolation.tex", table(
        "tab:tab-10",
        "Teacher-isolation test at 512\\px{} (\\%, mean $\\pm$ standard deviation over three seeds). ``Presented'': "
        "ordinary inference at the presented size. ``Targets at 256'': the distance targets are computed from the "
        "teacher at 256\\px{} and resized to the feature grid of the 512\\px{} input, while the decoder receives the "
        "teacher features of the 512\\px{} input. ``Decoder input at 256'': the decoder receives the teacher features "
        "at 256\\px{} and the targets come from the 512\\px{} input. In all variants the map is computed and scored "
        "at the presented size. A: base-only; B: paired-view distillation; C: full RC; RSA: random-scale augmentation.",
        "lcccccc", "& \\multicolumn{3}{c}{\\textbf{I-AUROC}} & \\multicolumn{3}{c}{\\textbf{AUPRO}}\\\\\n"
        "\\textbf{Condition} & \\textbf{Presented} & \\shortstack{\\textbf{Targets}\\\\\\textbf{at 256}} & "
        "\\shortstack{\\textbf{Decoder}\\\\\\textbf{input at 256}} & \\textbf{Presented} & "
        "\\shortstack{\\textbf{Targets}\\\\\\textbf{at 256}} & \\shortstack{\\textbf{Decoder}\\\\\\textbf{input at 256}}",
        rows10, size="\\scriptsize"))
    write("tab15_digital.tex", table(
        "tab:tab-15",
        "Native-source resampling (P3, main protocol) versus pure digital enlargement (P1: resampled to 256\\px, then "
        "enlarged) at 512\\px{} (\\%; declines in points relative to the 256\\px{} value of the same model; mean "
        "$\\pm$ standard deviation over three seeds). A: base-only; B: paired-view distillation; C: full RC; RSA: "
        "random-scale augmentation.",
        "lcccccc", "& \\multicolumn{2}{c}{\\textbf{I-AUROC}} & \\multicolumn{2}{c}{$\\boldsymbol{\\Delta(512)}$} & "
        "\\multicolumn{2}{c}{\\textbf{AUPRO}}\\\\\n\\textbf{Condition} & \\textbf{P3} & \\textbf{P1} & \\textbf{P3} & "
        "\\textbf{P1} & \\textbf{P3} & \\textbf{P1}",
        rows15, size="\\scriptsize"))

    # ---------- Table 12 (VisA) ----------
    vi = base[base.ds == "visa"]
    vp = vi.pivot_table(index=["c", "cat", "seed"], columns="res", values="i")
    A, C = vp.loc["A"].dropna(), vp.loc["C"].dropna()
    common = A.index.intersection(C.index)
    rows = []
    for c, X in (("A", A), ("C", C)):
        g = X.loc[common].groupby("seed").mean()
        rows.append(f"{NAME[c]} & " + " & ".join(pm(g[r]) for r in RES) + f" & {pm(g[512] - g[256])}")
    dd = ((C.loc[common][512] - C.loc[common][256]) - (A.loc[common][512] - A.loc[common][256]))
    cats = sorted(set(common.get_level_values("cat")))
    write("tab12_visa.tex", table(
        "tab:tab-12",
        "VisA: I-AUROC (\\%) of conditions A and C across input sizes (protocol P3), mean $\\pm$ standard deviation "
        f"over seeds, computed on the {len(common)} (category, seed) pairs in which both conditions completed "
        f"({len(cats)} categories: {', '.join(x.replace('_', chr(92) + '_') for x in cats)}). In pcb1--pcb4, training "
        "diverged for at least one condition in most seeds. Paired difference of $\\Delta(512)$, C $-$ A: "
        f"{dd.groupby('seed').mean().mean():.2f} $\\pm$ {dd.groupby('seed').mean().std(ddof=1):.2f} points.",
        "lcccccc", "\\textbf{Condition} & \\textbf{256} & \\textbf{320} & \\textbf{384} & \\textbf{448} & \\textbf{512} & "
        "$\\boldsymbol{\\Delta(512)}$", rows, size="\\scriptsize"))

    # ---------- Table 14 (presented vs resize-back) ----------
    rb = L.load(lambda b: b.startswith("eval_r1_rb_res"))
    rb = rb[rb.ds == "mvtec"]
    rbs = rb.groupby(["c", "seed", "res"])[["i", "p", "pro"]].mean()
    lat = json.load(open(os.path.join(L.OUT, "latency_v2.json"), encoding="utf-8"))
    lt = {(x["resolution"], x["mode"]): x for x in lat["rows"] if x["batch"] == 1 and x["dtype"] == "fp32"}
    rows = []
    for r in (384, 512):
        for mode, src, key in (("Presented size", per_seed, "native"), ("Resized to 256\\px", rbs, "resize_back")):
            cells = []
            for c in ["A", "C"]:
                g = src.loc[c].xs(r, level="res")
                cells += [pm(g["i"]), pm(g["pro"])]
            x = lt[(r, key)]
            rows.append(f"{r} & {mode} & " + " & ".join(cells) + f" & {x['median_ms']:.1f} & {x['peak_mem_mb']:.0f}")
    x = lt[(256, "native")]
    write("tab14_resizeback.tex", table(
        "tab:tab-14",
        "Inference at the presented size versus resizing the same input back to 256\\px{} (\\%, mean $\\pm$ standard "
        "deviation over three seeds), with single-image latency (batch 1, FP32, resize included) and peak memory, measured "
        "with the protocol of \\tabref{tab:tab-13} (256\\px{} without resizing: "
        f"{x['median_ms']:.1f} ms, {x['peak_mem_mb']:.0f} MB).",
        "llcccccc", "& & \\multicolumn{2}{c}{\\textbf{A, base-only}} & \\multicolumn{2}{c}{\\textbf{C, full RC}} & & \\\\\n"
        "\\textbf{\\textit{r}} & \\textbf{Inference} & \\textbf{I-AUROC} & \\textbf{AUPRO} & \\textbf{I-AUROC} & "
        "\\textbf{AUPRO} & \\textbf{ms} & \\textbf{MB}", rows, size="\\scriptsize"))

    # ---------- Table 17 (fixed operating point) ----------
    rows = []
    for c in ["A", "C"]:
        for r in (256, 384, 512):
            s = mv[(mv.c == c) & (mv.res == r)]
            rec, fpr, t1, t5 = [], [], [], []
            for _, row in s.iterrows():
                a, b = L.recall_split(row.labels, row.scores, row.seed)
                rec.append((row.seed, a)), fpr.append((row.seed, b))
                neg, pos = row.scores[row.labels == 0], row.scores[row.labels == 1]
                t1.append((row.seed, (pos > np.quantile(neg, 0.99, method="higher")).mean() * 100))
                t5.append((row.seed, (pos > np.quantile(neg, 0.95, method="higher")).mean() * 100))
            agg = [pm(pd.DataFrame(v, columns=["s", "x"]).groupby("s").x.mean().values) for v in (rec, fpr, t1, t5)]
            rows.append(f"{NAME[c] if r == 256 else ''} & {r} & " + " & ".join(agg))
        if c == "A":
            rows.append("\\midrule")
    write("tab17_operating.tex", table(
        "tab:tab-17",
        "Decisions at fixed operating points (\\%, 15-category means, mean $\\pm$ standard deviation over three "
        "seeds). Calibrated threshold: for each category and seed, the defect-free test images are split at random "
        "into two halves, and the threshold is the 99th percentile of the scores of the first half at the same input "
        "size; recall is measured on the defective images and the false-positive rate (FPR) on the second half. "
        "Sensitivity (TPR) at 1\\% and 5\\% FPR is computed from all defect-free test images.",
        "lcccccc"[:-1], "\\textbf{Condition} & \\textbf{\\textit{r}} & \\textbf{Recall (calibrated)} & \\textbf{FPR (held-out)} & "
        "\\textbf{TPR at 1\\% FPR} & \\textbf{TPR at 5\\% FPR}", rows, size="\\scriptsize"))

    # ---------- Fig. 3 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    col = {"A": "#2a6ebb", "B": "#e3872d", "C": "#c0392b", "RRA": "#3a9a5b", "RD4AD": "#7f7f7f"}
    mk = {"A": "o", "B": "s", "C": "D", "RRA": "^", "RD4AD": "v"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for c in ["A", "B", "C", "RRA", "RD4AD"]:
        g = per_seed.loc[c].i.unstack("res")
        for k, Y in enumerate((g, g.sub(g[256], axis=0))):
            ax[k].errorbar(RES, Y.mean(), yerr=Y.std(ddof=1), color=col[c], marker=mk[c], ms=4, lw=1.4, capsize=3,
                           label=NAME[c])
    ax[0].set_ylabel("I-AUROC (%)"); ax[1].set_ylabel(r"$\Delta(r)$ (points)")
    ax[1].axhline(0, color="#999", lw=0.8)
    for k, t in enumerate("ab"):
        ax[k].set_xlabel("Input size r (px)"); ax[k].set_xticks(RES); ax[k].grid(alpha=0.25, lw=0.5)
        ax[k].set_title(f"({t})", loc="left", fontsize=9, fontweight="bold")
        ax[k].axvspan(224, 320, color="#000", alpha=0.04, lw=0)
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    p = os.path.join(TEX, "figures", "fig3_controlled.pdf")
    fig.savefig(p); print("wrote", p)


if __name__ == "__main__":
    main()
