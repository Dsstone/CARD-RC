# -*- coding: utf-8 -*-
"""CMES 97559 修稿用表格（只用 CPU；讀 runs/thesis/*/eval_*.json 的既有結果與逐張分數）。

產出（results/r1/）：
  config_table.md   設定總表（R1-1、R1-2、R1-6、R4-2）
  res_table.csv/md  各配置 × 解析度 × I-AUROC/P-AUROC/AUPRO，seed 平均 ± 標準差（R1-4、R1-7、R4-4、R4-5）
  decay_paired.md   256→r 衰退、同 seed 配對差異、以類別為單位的 Wilcoxon（R1-1、R1-3、R4-3、R4-4）
  cat384.md         各類別 384 px I-AUROC（R1-4「384 px 是否穩定」）
  tpr_fpr.md        固定 FPR（1%、5%）下的 TPR（R1-8、R4-7）
  separation.md     正常／異常影像分數分離（Cohen's d）（R1-4）
  visa_avail.md     VisA 解析度曲線目前的完成度（R4-6）
  fig2_errorbars.png  Fig. 2 加誤差棒

注意：重建模型的推論協定（權重 1,1,1、σ=4、max 分數）與期刊稿不同，不可與稿中舊數字混表。
用法：python tools/r1_tables.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analysis.common import MAIN  # noqa: E402
OUT = os.path.join(MAIN, "results", "r1")
RES = [256, 320, 384, 448, 512]
EXPS = ["CARD", "CARD-RRA", "CARD-RCL", "CARD-DO", "CARD-C2", "RD4AD"]
NAME = {"CARD": "Baseline (no RC)", "CARD-RRA": "Random-scale aug. (B2/RRA)", "CARD-RCL": "RC loss (Full RC)",
        "CARD-DO": "Paired-view distillation (DO)", "CARD-C2": "Exposure-only (C2)", "RD4AD": "RD4AD (conv.)"}


def load():
    rows = []
    for f in glob.glob(os.path.join(MAIN, "runs", "thesis", "*", "eval_*.json")):
        b = os.path.basename(f)
        if b.startswith("eval_r1"):
            continue
        d = json.load(open(f, encoding="utf-8"))
        if d.get("exp_id") not in EXPS:
            continue
        pi = d.get("per_image") or []
        rows.append(dict(exp=d["exp_id"], ds=d.get("dataset", "mvtec"), cat=d["category"], seed=int(d["seed"]),
                         res=int(d["eval_resolution"]), i=d["i_auroc"] * 100, p=d["p_auroc"] * 100,
                         pro=d["aupro"] * 100, ts=d.get("timestamp", ""), run=os.path.dirname(f),
                         labels=np.array([x["label"] for x in pi]), scores=np.array([x["score"] for x in pi])))
    df = pd.DataFrame(rows).sort_values("ts")
    return df.drop_duplicates(["exp", "ds", "cat", "seed", "res"], keep="last")


def tpr_at(labels, scores, fpr):
    neg, pos = scores[labels == 0], scores[labels == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    thr = np.quantile(neg, 1 - fpr, method="higher")       # 誤報率不超過 fpr 的最低門檻
    return float((pos > thr).mean() * 100)


def cohen_d(labels, scores):
    a, b = scores[labels == 1], scores[labels == 0]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def ms(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "—"
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    mv = df[df.ds == "mvtec"].copy()
    mv["tpr1"] = [tpr_at(l, s, 0.01) for l, s in zip(mv.labels, mv.scores)]
    mv["tpr5"] = [tpr_at(l, s, 0.05) for l, s in zip(mv.labels, mv.scores)]
    mv["d"] = [cohen_d(l, s) for l, s in zip(mv.labels, mv.scores)]
    exps = [e for e in EXPS if e in set(mv.exp)]
    ncat = mv.groupby(["exp", "seed"]).cat.nunique().unstack()

    # ---- 1. 各解析度三指標（seed 先在類別間平均，再對 seed 取平均 ± 標準差）
    per_seed = mv.groupby(["exp", "seed", "res"])[["i", "p", "pro", "tpr1", "tpr5", "d"]].mean()
    md = ["# 各解析度結果（MVTec AD，15 類平均；seed 平均 ± 標準差）\n",
          "重建協定：200 epoch、batch 16、FP32、RTX 4070 Ti；推論權重 (1,1,1)、σ=4、影像分數＝最大值。\n",
          f"每個配置的 seed 數與類別數：\n\n{ncat.to_markdown()}\n",
          "CARD-RRA 的 hazelnut 在 seed 0、2 發散（依事前規則不重跑），這兩個 seed 的平均只含 14 類。\n"]
    for m, lab in (("i", "I-AUROC"), ("p", "P-AUROC"), ("pro", "AUPRO (FPR≤0.3)")):
        t = pd.DataFrame({NAME[e]: [ms(per_seed.loc[e][m].xs(r, level="res")) if (e in per_seed.index.get_level_values(0)) else "—"
                                    for r in RES] for e in exps}, index=[f"{r} px" for r in RES]).T
        md.append(f"\n## {lab}\n\n{t.to_markdown()}\n")
    open(os.path.join(OUT, "res_table.md"), "w", encoding="utf-8").write("\n".join(md))
    per_seed.reset_index().to_csv(os.path.join(OUT, "res_table.csv"), index=False)

    # ---- 2. 衰退與配對差異
    piv = mv.pivot_table(index=["exp", "cat", "seed"], columns="res", values=["i", "p", "pro"])
    lines = ["# 256→r 衰退與配對比較（MVTec AD）\n",
             "衰退 Δ(r) = 指標(r) − 指標(256)。seed 層級：先在類別間平均；配對差異只用兩個配置都有的（類別, seed）。",
             "Wilcoxon：以類別為單位（先對 seed 平均），n = 共同類別數，雙尾。\n"]
    for m, lab in (("i", "I-AUROC"), ("p", "P-AUROC"), ("pro", "AUPRO")):
        dec = {r: piv[(m, r)] - piv[(m, 256)] for r in RES[1:]}
        lines.append(f"\n## {lab} 衰退（seed 平均 ± 標準差）\n")
        t = {}
        for e in exps:
            if e not in piv.index.get_level_values(0):
                continue
            t[NAME[e]] = [ms(dec[r].loc[e].groupby("seed").mean()) for r in RES[1:]]
        lines.append(pd.DataFrame(t, index=[f"Δ{r}" for r in RES[1:]]).T.to_markdown() + "\n")
        lines.append(f"\n### {lab}：Δ512 的配對差異（A − B，正值＝A 衰退較小）\n")
        lines.append("| A | B | seed 層級差異 | 類別勝／負 | Wilcoxon p（n） |\n|---|---|---|---|---|")
        for a, b in (("CARD-RCL", "CARD"), ("CARD-RRA", "CARD"), ("CARD-RRA", "CARD-RCL"),
                     ("CARD-RCL", "CARD-DO"), ("CARD-RCL", "CARD-C2"), ("CARD-DO", "CARD"), ("CARD", "RD4AD")):
            if a not in piv.index.get_level_values(0) or b not in piv.index.get_level_values(0):
                continue
            da, db = dec[512].loc[a], dec[512].loc[b]
            common = da.index.intersection(db.index)
            diff = (da[common] - db[common])
            seed_diff = diff.groupby("seed").mean()
            cat_diff = diff.groupby("cat").mean()
            w = wilcoxon(cat_diff.values) if len(cat_diff) >= 5 and (cat_diff != 0).any() else None
            lines.append(f"| {NAME[a]} | {NAME[b]} | {ms(seed_diff)}（{len(seed_diff)} seeds） | "
                         f"{(cat_diff > 0).sum()}/{(cat_diff < 0).sum()} | "
                         f"{w.pvalue:.4f}（{len(cat_diff)}）|" if w else
                         f"| {NAME[a]} | {NAME[b]} | {ms(seed_diff)} | — | — |")
    open(os.path.join(OUT, "decay_paired.md"), "w", encoding="utf-8").write("\n".join(lines))

    # ---- 3. 各類別 384 px
    c = mv[mv.res == 384].groupby(["cat", "exp"]).i.agg(lambda x: ms(x)).unstack()
    cm = mv[mv.res == 384].groupby(["exp", "cat"]).i.mean().unstack(0)
    s384 = per_seed.xs(384, level="res").i.groupby("exp").agg(["mean", "std"])
    txt = ["# 各類別 384 px I-AUROC（seed 平均 ± 標準差）\n", c[[e for e in exps if e in c.columns]].to_markdown(),
           "\n\n## 15 類平均（seed 層級）與 95% 判準（平均 − 1 SD ≥ 95）\n"]
    for e in s384.index:
        mu, sd = s384.loc[e, "mean"], s384.loc[e, "std"]
        txt.append(f"- {NAME.get(e, e)}：{mu:.2f} ± {sd:.2f} → {'符合' if mu - sd >= 95 else '不符合'}；"
                   f"類別平均 ≥ 95 的類別數 {int((cm[e] >= 95).sum())}/{cm[e].notna().sum()}")
    open(os.path.join(OUT, "cat384.md"), "w", encoding="utf-8").write("\n".join(txt))

    # ---- 4. TPR@FPR、分數分離
    for key, fn, title in (("tpr", "tpr_fpr.md", "固定誤報率下的影像層級召回率（%）"),
                           ("d", "separation.md", "正常／異常影像分數分離（Cohen's d，類別平均）")):
        cols = ["tpr1", "tpr5"] if key == "tpr" else ["d"]
        out = [f"# {title}\n", "門檻由該類別測試集的正常影像分數決定（FPR = 1%、5%），用來描述分數分布，"
               "不是部署用的門檻；部署門檻應由保留的正常影像決定（見回覆 R1-8）。\n" if key == "tpr" else ""]
        for col in cols:
            t = pd.DataFrame({NAME[e]: [ms(per_seed.loc[e][col].xs(r, level="res")) for r in RES]
                              for e in exps if e in per_seed.index.get_level_values(0)},
                             index=[f"{r} px" for r in RES]).T
            out.append(f"\n## {col}\n\n{t.to_markdown()}\n")
        open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(out))

    # ---- 5. VisA 完成度
    vi = df[df.ds == "visa"]
    av = vi.groupby(["exp", "seed", "res"]).cat.nunique().unstack("res")
    vm = vi.groupby(["exp", "seed", "res"]).i.mean().unstack("res").round(2)
    open(os.path.join(OUT, "visa_avail.md"), "w", encoding="utf-8").write(
        "# VisA 解析度曲線完成度（類別數，滿 12）\n\n" + av.to_markdown() +
        "\n\n## 已完成類別的 I-AUROC 平均（類別數不足時不可當正式結果）\n\n" + vm.to_markdown() + "\n")

    # ---- 6. Fig. 2（誤差棒）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"CARD": "#257de0", "CARD-RRA": "#00b894", "CARD-RCL": "#f47230", "CARD-DO": "#f2a600",
              "CARD-C2": "#8e6bd1", "RD4AD": "#7a7a7a"}
    for e in exps:
        g = per_seed.loc[e].i.unstack("res")
        dec = g.sub(g[256], axis=0)
        for k, data in enumerate((g, dec)):
            ax[k].errorbar(RES, data.mean().values, yerr=data.std(ddof=1).values if len(data) > 1 else None,
                           marker="o", ms=4, lw=2, capsize=3, color=colors[e],
                           label=f"{NAME[e]} (n={len(data)} seed{'s' if len(data) > 1 else ''})")
    ax[0].set_ylabel("Image-level AUROC (%)")
    ax[1].set_ylabel("Change from 256 px (points)")
    ax[1].axhline(0, color="#999", lw=1)
    for a in ax:
        a.set_xlabel("Inference resolution (px)")
        a.set_xticks(RES)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_errorbars.png"), dpi=200)

    # ---- 7. 設定總表
    cfg_rows = []
    for e in exps:
        runs = mv[(mv.exp == e) & (mv.seed == 0)].run.unique()
        if not len(runs):
            continue
        cf = os.path.join(runs[0], "config.json")
        c = json.load(open(cf, encoding="utf-8")) if os.path.exists(cf) else {}
        td = [json.load(open(os.path.join(r, "train_done.json"), encoding="utf-8")).get("total_minutes")
              for r in mv[mv.exp == e].run.unique() if os.path.exists(os.path.join(r, "train_done.json"))]
        td = [x for x in td if x]
        cfg_rows.append({"Configuration": NAME[e], "epochs": c.get("epochs"), "eff. batch": c.get("effective_batch"),
                         "lr": c.get("lr"), "AMP": c.get("amp"), "aux. scales": c.get("rcl_scales") if (
                             c.get("rcl_weight_target") or c.get("paired_distill") or c.get("exposure_only")) else "—",
                         "RRA scales": c.get("rra_scales") or "—",
                         "2nd-view loss": "consistency (Huber)" if c.get("rcl_weight_target") and not c.get("paired_distill")
                         else "distillation" if c.get("paired_distill") else "none (forward only)" if c.get("exposure_only") else "—",
                         "weight schedule": f"0 (ep 1–{c.get('rcl_warmup_epochs')}) → ramp {c.get('rcl_ramp_epochs')} ep → {c.get('rcl_weight_target') or 1.0}"
                         if (c.get("rcl_weight_target") or c.get("paired_distill") or c.get("exposure_only")) else "—",
                         "train min/cat (mean)": round(float(np.mean(td)), 1) if td else None})
    open(os.path.join(OUT, "config_table.md"), "w", encoding="utf-8").write(
        "# 設定總表（seed 0 的 config.json；RD4AD 依官方配方）\n\n" + pd.DataFrame(cfg_rows).to_markdown(index=False) + "\n")
    print("done:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
