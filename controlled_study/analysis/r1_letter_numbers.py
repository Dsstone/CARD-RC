# -*- coding: utf-8 -*-
"""CMES 97559 回覆信 [E#] 欄位的數字（只用 CPU；既有重建模型的評估結果）。2026-12-16 建立。

回覆信的條件對應碩論重建的配置（runs/thesis）：
  A = CARD（base-only）            3 seeds
  B = CARD-DO（成對視角純蒸餾）     seed 0（其餘 seed 待訓練）
  C = CARD-RCL（Full RC：L_KD + λ L_RC） 3 seeds
  RD4AD（官方程式碼）               3 seeds
重建協定：200 epoch、batch 16、FP32；推論權重 (1,1,1)、σ=4、影像分數＝最大值；
解析度掃描＝原圖直接縮放到 r（回覆信的 P3，native-source）。

統計：條件間差異＝同 (類別, seed) 配對相減 → 先在類別間平均得每個 seed 的差異 →
平均、樣本標準差、95% t 區間（df = n_seed − 1）、同號 seed 數。只有 1 個 seed 時改報類別層級。

門檻校準（X2，取代「保留 10% 訓練良品」）：每類測試集正常影像依 seed 隨機分兩半，
前半的第 99 百分位當門檻，報告後半正常影像的 FPR 與全部瑕疵影像的召回率。

輸出：results/r1/letter_numbers.md
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from analysis.common import MAIN  # noqa: E402
OUT = os.path.join(MAIN, "results", "r1")
COND = {"CARD": "A", "CARD-DO": "B", "CARD-RCL": "C", "RD4AD": "RD4AD"}
RES = [256, 320, 384, 448, 512]


def load(prefix_filter):
    rows = []
    for f in glob.glob(os.path.join(MAIN, "runs", "thesis", "*", "eval_*.json")):
        b = os.path.basename(f)
        if not prefix_filter(b):
            continue
        d = json.load(open(f, encoding="utf-8"))
        if d.get("exp_id") not in COND:
            continue
        pi = d.get("per_image") or []
        rows.append(dict(c=COND[d["exp_id"]], ds=d.get("dataset", "mvtec"), cat=d["category"], seed=int(d["seed"]),
                         res=int(d["eval_resolution"]), i=d["i_auroc"] * 100, p=d["p_auroc"] * 100,
                         pro=d["aupro"] * 100, ts=d.get("timestamp", ""), file=b,
                         labels=np.array([x["label"] for x in pi]), scores=np.array([x["score"] for x in pi]),
                         mvar=np.array([x.get("map_var", np.nan) for x in pi])))
    df = pd.DataFrame(rows).sort_values("ts")
    return df.drop_duplicates(["c", "ds", "cat", "seed", "res"], keep="last")


def t_summary(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return "—"
    if n == 1:
        return f"{x[0]:.2f}（1 seed）"
    m, sd = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    same = int((np.sign(x) == np.sign(m)).sum())
    return f"{m:.2f} ± {sd:.2f}；95% CI [{m - h:.2f}, {m + h:.2f}]；同號 {same}/{n}"


def ms(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "—"
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"


def paired(piv, a, b, r, metric="i"):
    """(b − a) 在 Δr 上的配對差異；正值＝b 的衰退較小。回傳每個 seed 的差異與共同類別數。"""
    da = piv[(metric, r)].loc[a] - piv[(metric, 256)].loc[a]
    db = piv[(metric, r)].loc[b] - piv[(metric, 256)].loc[b]
    common = da.dropna().index.intersection(db.dropna().index)
    diff = db[common] - da[common]
    return diff.groupby("seed").mean(), diff.groupby("cat").mean(), common


def recall_split(labels, scores, seed, q=0.99):
    rng = np.random.default_rng(seed)
    neg = np.where(labels == 0)[0]
    rng.shuffle(neg)
    cal, held = neg[: len(neg) // 2], neg[len(neg) // 2:]
    thr = np.quantile(scores[cal], q, method="higher")
    return float((scores[labels == 1] > thr).mean() * 100), float((scores[held] > thr).mean() * 100)


def main():
    base = load(lambda b: not b.startswith("eval_r1"))
    mv = base[base.ds == "mvtec"]
    piv = mv.pivot_table(index=["c", "cat", "seed"], columns="res", values=["i", "p", "pro"])
    L = ["# 回覆信 [E#] 數字（重建模型；CPU 計算）\n",
         "條件：A＝CARD、B＝CARD-DO、C＝CARD-RCL（Full RC）、RD4AD。解析度掃描為原圖直接縮放（P3）。",
         "差異的正值表示後者衰退較小。B 有 3 個 seed，但發散的 run 不計，與 B 的比較只用共同類別。\n"]

    nc = mv.groupby(["c", "seed"]).cat.nunique().unstack()
    L.append("## 可用的 run 數（類別數）\n\n" + nc.to_markdown() + "\n")

    # E2 / E3：衰退
    L.append("## E2／E3：I-AUROC 與衰退（seed 平均 ± 標準差；先在類別間平均）\n")
    per_seed = mv.groupby(["c", "seed", "res"])[["i", "p", "pro"]].mean()
    rows = {}
    for c in ["A", "B", "C", "RD4AD"]:
        if c not in per_seed.index.get_level_values(0):
            continue
        g = per_seed.loc[c].i.unstack("res")
        rows[c] = [ms(g[r]) for r in RES] + [ms(g[384] - g[256]), ms(g[512] - g[256])]
    L.append(pd.DataFrame(rows, index=[f"{r}" for r in RES] + ["Δ384", "Δ512"]).T.to_markdown() + "\n")
    L.append("注意：B 缺發散的類別（hazelnut、pill 三個 seed 皆發散，screw seed 1 發散），上表 B 的平均與 A、C 的類別組成不同；比較請看下方配對差異。\n")

    L.append("\n### 配對差異（I-AUROC 衰退）\n\n| 比較 | 意義 | r | seed 層級 | 類別勝／負 | Wilcoxon p（n 類） |\n|---|---|---|---|---|---|")
    for a, b, meaning in (("A", "B", "曝露效果（B − A）"), ("B", "C", "一致性效果（C − B）"),
                          ("A", "C", "總效果（C − A）"), ("RD4AD", "A", "CARD vs RD4AD（A − RD4AD）")):
        for r in (384, 512):
            if a not in piv.index.get_level_values(0) or b not in piv.index.get_level_values(0):
                continue
            sd, cd, common = paired(piv, a, b, r)
            w = stats.wilcoxon(cd.values).pvalue if len(cd) >= 5 and (cd != 0).any() else np.nan
            L.append(f"| {b} − {a} | {meaning} | {r} | {t_summary(sd.values)} | {(cd > 0).sum()}/{(cd < 0).sum()} | "
                     f"{w:.4f}（{len(cd)}） |")
    # B 只有 seed 0：同時報 seed 0 限定的 A、C，讓三者在同一組類別上比
    if "B" in piv.index.get_level_values(0):
        cats_b = piv.loc["B"].index.get_level_values("cat").unique()
        L.append(f"\n### seed 0、B 有結果的 {len(cats_b)} 類上的 Δ512（同一組類別）\n")
        t = {}
        for c in ["A", "B", "C"]:
            s = piv.loc[c].xs(0, level="seed")
            s = s.loc[s.index.intersection(cats_b)]
            t[c] = [f"{(s[('i', r)] - s[('i', 256)]).mean():.2f}" for r in (384, 512)]
        L.append(pd.DataFrame(t, index=["Δ384", "Δ512"]).T.to_markdown() + "\n")
        L.append(f"B 缺的類別：{sorted(set(piv.loc['A'].index.get_level_values('cat')) - set(cats_b))}\n")

    # E4：像素指標
    L.append("\n## E4：P-AUROC、AUPRO（A、C；seed 平均 ± 標準差）\n")
    t = {}
    for c in ["A", "C"]:
        for m, lab in (("p", "P-AUROC"), ("pro", "AUPRO")):
            g = per_seed.loc[c][m].unstack("res")
            t[f"{c} {lab}"] = [ms(g[r]) for r in (256, 384, 512)]
    L.append(pd.DataFrame(t, index=["256", "384", "512"]).T.to_markdown() + "\n")
    L.append("\n| 指標 | r | C − A（絕對值，seed 層級） |\n|---|---|---|")
    for m, lab in (("p", "P-AUROC"), ("pro", "AUPRO")):
        for r in (384, 512):
            ca = (piv[(m, r)].loc["C"] - piv[(m, r)].loc["A"]).dropna().groupby("seed").mean()
            L.append(f"| {lab} | {r} | {t_summary(ca.values)} |")

    # E4：異常圖變異數（seed 0，eval_r1_res*）
    r1 = load(lambda b: b.startswith("eval_r1_res"))
    r1 = r1[(r1.ds == "mvtec") & r1.c.isin(["A", "C"])]
    if len(r1):
        L.append("\n### 異常圖空間變異數（seed 0；類別內先取中位數，再對 15 類取幾何平均；×1e-4）\n")
        L.append("| 條件 | r | 正常影像 | 瑕疵影像 | 瑕疵／正常 |\n|---|---|---|---|---|")
        for c in ["A", "C"]:
            for r in (256, 384, 512):
                s = r1[(r1.c == c) & (r1.res == r)]
                nrm = [np.nanmedian(v[l == 0]) for v, l in zip(s.mvar, s.labels)]
                dfc = [np.nanmedian(v[l == 1]) for v, l in zip(s.mvar, s.labels)]
                gn, gd = np.exp(np.mean(np.log(nrm))), np.exp(np.mean(np.log(dfc)))
                L.append(f"| {c} | {r} | {gn * 1e4:.2f} | {gd * 1e4:.2f} | {gd / gn:.2f} |")

    # E5：384 px 穩定性
    L.append("\n## E5：384 px（I-AUROC）\n")
    g384 = per_seed.xs(384, level="res").i
    for c in ["A", "C"]:
        x = g384.loc[c]
        L.append(f"- {c}：15 類平均 {ms(x.values)}（逐 seed：{', '.join(f'{v:.2f}' for v in x.values)}）；"
                 f"最低 seed {'≥' if x.min() >= 95 else '<'} 95")
    cat = mv[mv.res.isin([256, 384])].pivot_table(index=["cat", "seed"], columns=["c", "res"], values="i")
    tab = {}
    for c in ["A", "B", "C"]:
        if (c, 384) in cat.columns:
            d = (cat[(c, 384)] - cat[(c, 256)]).groupby("cat").agg(lambda x: ms(x.dropna()))
            tab[f"Δ384 {c}"] = d
    ca = (cat[("C", 384)] - cat[("C", 256)]) - (cat[("A", 384)] - cat[("A", 256)])
    tab["C − A"] = ca.groupby("cat").agg(lambda x: ms(x.dropna()))
    tab["C @384"] = cat[("C", 384)].groupby("cat").agg(lambda x: ms(x.dropna()))
    L.append("\n" + pd.DataFrame(tab).to_markdown() + "\n")

    # E6：σ 縮放（seed 0）
    sig = load(lambda b: b.startswith("eval_r1_sig_res"))
    fix = load(lambda b: b.startswith("eval_r1_res"))
    L.append("\n## E6：σ 固定（4 px）vs 隨解析度縮放（σ = 4r/256：384 → 6、512 → 8）（seed 0，15 類平均）\n")
    L.append("| 條件 | r | σ | I-AUROC | P-AUROC | AUPRO |\n|---|---|---|---|---|---|")
    for c in ["A", "C"]:
        for r in (384, 512):
            for lab, src in (("固定 4", fix), ("縮放 " + str(4 * r // 256), sig)):
                s = src[(src.c == c) & (src.res == r) & (src.ds == "mvtec")]
                L.append(f"| {c} | {r} | {lab} | {s.i.mean():.2f} | {s.p.mean():.2f} | {s.pro.mean():.2f} |")

    # E7：縮回 256（seed 0）＋延遲
    rb = load(lambda b: b.startswith("eval_r1_rb_res"))
    lat = json.load(open(os.path.join(OUT, "latency_v2.json"), encoding="utf-8"))  # analysis/latency_r1b.py
    lt = {(x["resolution"], x["mode"]): x for x in lat["rows"] if x["batch"] == 1 and x["dtype"] == "fp32"}
    L.append("\n## E7：以輸入尺寸直接推論 vs 先縮回 256 再推論（seed 0，15 類平均；延遲為 bottle、batch 1、FP32、中位數）\n")
    L.append("| 條件 | r | 方式 | I-AUROC | P-AUROC | AUPRO | 延遲 ms | 峰值顯存 MB |\n|---|---|---|---|---|---|---|---|")
    for c in ["A", "C"]:
        for r in (384, 512):
            for mode, src, key in (("直接", fix, "native"), ("縮回 256", rb, "resize_back")):
                s = src[(src.c == c) & (src.res == r) & (src.ds == "mvtec")]
                x = lt.get((r, key), {})
                L.append(f"| {c} | {r} | {mode} | {s.i.mean():.2f} | {s.p.mean():.2f} | {s.pro.mean():.2f} | "
                         f"{x.get('median_ms', float('nan')):.1f} | {x.get('peak_mem_mb', float('nan')):.0f} |")
    x = lt[(256, "native")]
    L.append(f"\n256 px 直接推論：{x['median_ms']:.1f} ms、{x['peak_mem_mb']:.0f} MB。延遲只量 CARD 架構一次（A、C 架構相同）。\n")

    # X2：TPR@FPR 與正常影像校準門檻
    L.append("\n## X2：固定工作點（A、C；3 seeds；15 類平均）\n")
    L.append("門檻＝測試集正常影像隨機一半（依 seed）的第 99 百分位；FPR 在另一半正常影像上計算。"
             "TPR@FPR 以全部正常影像決定門檻（描述分數分布用）。\n")
    L.append("| 條件 | r | 召回率（校準門檻） | FPR（另一半正常） | TPR@FPR1% | TPR@FPR5% |\n|---|---|---|---|---|---|")
    for c in ["A", "C"]:
        for r in (256, 384, 512):
            s = mv[(mv.c == c) & (mv.res == r)]
            rec, fpr, t1, t5 = [], [], [], []
            for _, row in s.iterrows():
                a, b = recall_split(row.labels, row.scores, row.seed)
                rec.append((row.seed, a)), fpr.append((row.seed, b))
                neg, pos = row.scores[row.labels == 0], row.scores[row.labels == 1]
                t1.append((row.seed, (pos > np.quantile(neg, 0.99, method="higher")).mean() * 100))
                t5.append((row.seed, (pos > np.quantile(neg, 0.95, method="higher")).mean() * 100))
            agg = [ms(pd.DataFrame(v, columns=["s", "x"]).groupby("s").x.mean().values) for v in (rec, fpr, t1, t5)]
            L.append(f"| {c} | {r} | " + " | ".join(agg) + " |")

    # E11：VisA
    vi = base[base.ds == "visa"]
    vp = vi.pivot_table(index=["c", "cat", "seed"], columns="res", values="i")
    L.append("\n## E11：VisA（A、C；只用兩者在同一 seed 都完成的類別）\n")
    if {"A", "C"} <= set(vp.index.get_level_values(0)):
        A, C = vp.loc["A"].dropna(), vp.loc["C"].dropna()
        common = A.index.intersection(C.index)
        L.append(f"共同 (類別, seed) 數：{len(common)}；類別：{sorted(set(common.get_level_values('cat')))}\n")
        L.append("| 條件 | " + " | ".join(str(r) for r in RES) + " | Δ512 |\n|---|" + "---|" * (len(RES) + 1))
        for c, X in (("A", A), ("C", C)):
            g = X.loc[common].groupby("seed").mean()
            L.append(f"| {c} | " + " | ".join(ms(g[r]) for r in RES) + f" | {ms(g[512] - g[256])} |")
        d = ((C.loc[common][512] - C.loc[common][256]) - (A.loc[common][512] - A.loc[common][256]))
        L.append(f"\nC − A（Δ512，seed 層級）：{t_summary(d.groupby('seed').mean().values)}；"
                 f"類別勝／負 {(d.groupby('cat').mean() > 0).sum()}/{(d.groupby('cat').mean() < 0).sum()}\n")
        miss = sorted(set(vi.cat.unique()) - set(common.get_level_values("cat")))
        L.append(f"完全沒有共同結果的類別：{miss}\n")

    open(os.path.join(OUT, "letter_numbers.md"), "w", encoding="utf-8").write("\n".join(L))
    print("written", os.path.join(OUT, "letter_numbers.md"))


if __name__ == "__main__":
    main()
