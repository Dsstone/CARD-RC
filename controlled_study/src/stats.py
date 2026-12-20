# -*- coding: utf-8 -*-
"""碩論統計工具：多 seed 彙整、成對 bootstrap、類別層級成對檢定、Holm 校正。

資料來源：runs/thesis/*/eval_full.json（或 eval_res{R}.json），由 src.eval_full 與
src.rd4ad_official 產生，皆含逐影像分數 per_image=[{path,label,score}]。

統計設計：
  - 主要比較單位是「類別平均」：每個 seed 先算 15 類平均，再報 mean ± std（跨 seed）。
  - 成對 bootstrap（影像層級 I-AUROC）：兩方法在同一組測試影像上比較；
    每次重抽在每個類別內「依標籤分層」有放回抽樣影像（兩方法共用同一組索引），
    各 seed 的分數分別計算 AUROC 後跨 seed 平均，再跨類別平均，得 Δ 的分佈。
    不確定性同時涵蓋測試樣本（bootstrap）與訓練隨機性（seed 平均）。
  - 類別層級成對檢定：以類別為單位（seed 平均後）做 Wilcoxon signed-rank。
  - 多重比較：Holm–Bonferroni。
  - 發散規則（2026-11-25 使用者決定）：訓練發散的 (方法, 類別, seed) 不重跑，記為失敗。
    類別平均以「該 seed 成功的類別」計算並另報失敗數；成對比較只用兩方法都成功的
    (類別, seed)，被排除的組合會列出。一個 seed 只要每類都「有結果或已發散」即視為完整。
  - 不同資料集分開統計（--dataset，預設 mvtec）。

用法：
  python -m src.stats [--dataset mvtec] summary --exp CARD RD4AD
  python -m src.stats [--dataset mvtec] [--resolution 256] compare --a CARD --b RD4AD [--n_boot 2000]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

METRICS = ("i_auroc", "p_auroc", "aupro")


# ---------------------------------------------------------------- 載入
def load_evals(runs_root: str = "./runs/thesis", resolution: int = 256) -> List[dict]:
    """讀取所有評估 JSON。同一 (exp_id, category, seed) 出現多次時報錯，避免重複計入。"""
    name = "eval_full.json" if resolution == 256 else f"eval_res{resolution}.json"
    out, seen = [], {}
    for path in sorted(glob.glob(os.path.join(runs_root, "*", name))):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        key = (r["exp_id"], r.get("dataset", "mvtec"), r["category"], int(r["seed"]))
        if key in seen:
            raise RuntimeError(f"重複結果 {key}：\n  {seen[key]}\n  {path}\n"
                               "請將作廢的 run 移出 runs/thesis 再統計。")
        seen[key] = path
        r["_path"] = path
        out.append(r)
    return out


def load_failures(runs_root: str = "./runs/thesis") -> set:
    """發散的 run：{(exp_id, dataset, category, seed)}（依 diverged.json + config.json）。"""
    out = set()
    for path in glob.glob(os.path.join(runs_root, "*", "diverged.json")):
        with open(os.path.join(os.path.dirname(path), "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        out.add((c["exp_id"], c.get("dataset", "mvtec"), c["category"], int(c["seed"])))
    return out


def failures_of(failures, exp_id: str, dataset: str | None = None) -> Dict[str, set]:
    """{category: {seed}}，該方法發散的組合。"""
    d: Dict[str, set] = defaultdict(set)
    for e, ds, c, s in failures:
        if e == exp_id and (dataset is None or ds == dataset):
            d[c].add(s)
    return d


def index_by(evals: Sequence[dict], exp_id: str,
             dataset: str | None = None) -> Dict[str, Dict[int, dict]]:
    """{category: {seed: eval}}；dataset 給定時只取該資料集。"""
    d: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for r in evals:
        if r["exp_id"] == exp_id and (dataset is None or r.get("dataset", "mvtec") == dataset):
            d[r["category"]][int(r["seed"])] = r
    return d


# ---------------------------------------------------------------- 彙整
def summarize(evals: Sequence[dict], exp_id: str, dataset: str | None = None,
              failures=frozenset()) -> dict:
    """每類 mean±std（跨成功的 seed），以及類別平均的 mean±std（先類別平均、再跨 seed）。

    發散的 (類別, seed) 不計入平均，另報 n_failed；類別平均是「該 seed 成功類別」的平均。
    """
    idx = index_by(evals, exp_id, dataset)
    fail = failures_of(failures, exp_id, dataset)
    cats = sorted(set(idx) | set(fail))
    if not cats:
        raise SystemExit(f"找不到 exp_id={exp_id}（dataset={dataset}）的結果")
    # 完整 seed：每個類別都「有評估結果或已發散」
    covered = [set(idx.get(c, {})) | fail.get(c, set()) for c in cats]
    common = sorted(set.intersection(*covered))
    per_cat = {}
    for c in cats:
        by_seed = idx.get(c, {})
        vals = {m: [r[m] for r in by_seed.values()] for m in METRICS}
        per_cat[c] = {m: (float(np.mean(v)) if v else float("nan"),
                          float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
                      for m, v in vals.items()}
        per_cat[c]["n_seeds"] = len(by_seed)
        per_cat[c]["n_failed"] = len(fail.get(c, ()))
    class_mean = {}
    for m in METRICS:
        per_seed = [np.mean([idx[c][s][m] for c in cats if s in idx.get(c, {})])
                    for s in common]
        class_mean[m] = (float(np.mean(per_seed)) if per_seed else float("nan"),
                         float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"))
    failed = sorted((c, s) for c in fail for s in fail[c])
    return {"exp_id": exp_id, "dataset": dataset, "categories": cats, "seeds_complete": common,
            "per_category": per_cat, "class_mean": class_mean, "failed": failed}


# ---------------------------------------------------------------- 成對比較
def _aligned(ra: dict, rb: dict):
    """依影像路徑對齊兩個評估結果，回傳 (labels, scores_a, scores_b)。"""
    pa = {x["path"]: x for x in ra["per_image"]}
    pb = {x["path"]: x for x in rb["per_image"]}
    if set(pa) != set(pb):
        raise RuntimeError(f"{ra['category']} 兩方法測試影像不一致"
                           f"（{len(pa)} vs {len(pb)}）")
    keys = sorted(pa)
    labels = np.array([pa[k]["label"] for k in keys])
    if any(pa[k]["label"] != pb[k]["label"] for k in keys):
        raise RuntimeError(f"{ra['category']} 標籤不一致")
    return (labels, np.array([pa[k]["score"] for k in keys]),
            np.array([pb[k]["score"] for k in keys]))


def paired_bootstrap_iauroc(evals: Sequence[dict], exp_a: str, exp_b: str,
                            n_boot: int = 2000, seed: int = 0,
                            categories: Sequence[str] | None = None,
                            dataset: str | None = None) -> dict:
    """影像層級成對 bootstrap：Δ = A − B 的類別平均 I-AUROC（跨 seed 平均）。

    每個類別只用兩方法都成功的 seed（交集）；完全沒有共同 seed 的類別排除並回報。
    """
    ia, ib = index_by(evals, exp_a, dataset), index_by(evals, exp_b, dataset)
    cats = sorted(categories or (set(ia) & set(ib)))
    excluded = [c for c in cats if not (set(ia.get(c, {})) & set(ib.get(c, {})))]
    cats = [c for c in cats if c not in excluded]
    rng = np.random.default_rng(seed)
    data = {}
    for c in cats:
        seeds = sorted(set(ia[c]) & set(ib[c]))
        trip = [_aligned(ia[c][s], ib[c][s]) for s in seeds]
        labels = trip[0][0]
        data[c] = (labels, np.stack([t[1] for t in trip]), np.stack([t[2] for t in trip]))

    def delta(idx_map):
        ds = []
        for c in cats:
            labels, sa, sb = data[c]
            ix = idx_map[c]
            y = labels[ix]
            a = np.mean([roc_auc_score(y, s[ix]) for s in sa])
            b = np.mean([roc_auc_score(y, s[ix]) for s in sb])
            ds.append(a - b)
        return float(np.mean(ds)), ds

    full = {c: np.arange(len(data[c][0])) for c in cats}
    point, per_cat = delta(full)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx_map = {}
        for c in cats:
            y = data[c][0]
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx_map[c] = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots[i] = delta(idx_map)[0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # 雙尾 bootstrap p 值（以 0 為虛無值的百分位法）
    # 無任何重抽越過 0 時，p 只能說 < 1/n_boot，以該下界回報
    p = float(min(1.0, max(2 * min((boots <= 0).mean(), (boots >= 0).mean()),
                           1.0 / n_boot)))
    return {"a": exp_a, "b": exp_b, "metric": "i_auroc", "delta": point,
            "ci95": [float(lo), float(hi)], "p_boot": p, "n_boot": n_boot,
            "categories": cats, "excluded_categories": excluded,
            "per_category_delta": dict(zip(cats, per_cat))}


def category_wilcoxon(evals: Sequence[dict], exp_a: str, exp_b: str,
                      metric: str, dataset: str | None = None) -> dict:
    """以類別為單位（seed 平均，只用兩方法都成功的 seed）的 Wilcoxon signed-rank 成對檢定。"""
    ia, ib = index_by(evals, exp_a, dataset), index_by(evals, exp_b, dataset)
    cats = sorted(c for c in set(ia) & set(ib) if set(ia[c]) & set(ib[c]))
    d = []
    for c in cats:
        seeds = sorted(set(ia[c]) & set(ib[c]))
        d.append(np.mean([ia[c][s][metric] for s in seeds])
                 - np.mean([ib[c][s][metric] for s in seeds]))
    d = np.array(d)
    stat = wilcoxon(d) if np.any(d != 0) else None
    return {"metric": metric, "mean_delta": float(d.mean()), "n_categories": len(cats),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "p_wilcoxon": float(stat.pvalue) if stat is not None else 1.0}


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm–Bonferroni 校正後 p 值。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


# ---------------------------------------------------------------- CLI
def _fmt(mean_std):
    m, s = mean_std
    if not np.isfinite(m):
        return "—"
    return f"{100 * m:.2f} ± {100 * s:.2f}" if np.isfinite(s) else f"{100 * m:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="碩論統計工具")
    ap.add_argument("--runs_root", default="./runs/thesis")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--dataset", default="mvtec", help="mvtec / visa / manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--exp", nargs="+", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--n_boot", type=int, default=2000)
    c.add_argument("--out", default=None, help="結果 JSON 路徑")
    args = ap.parse_args()

    evals = load_evals(args.runs_root, args.resolution)
    failures = load_failures(args.runs_root)
    ds = args.dataset
    if args.cmd == "summary":
        for e in args.exp:
            r = summarize(evals, e, ds, failures)
            print(f"== {e}｜{ds}｜{len(r['categories'])} 類｜完整 seed：{r['seeds_complete']}"
                  f"｜發散 {len(r['failed'])} 次")
            for cat, v in r["per_category"].items():
                note = f"，發散 {v['n_failed']}" if v["n_failed"] else ""
                print(f"  {cat:12s} " + "  ".join(f"{m}={_fmt(v[m])}" for m in METRICS)
                      + f"  (n={v['n_seeds']}{note})")
            print("  類別平均     " + "  ".join(f"{m}={_fmt(r['class_mean'][m])}"
                                           for m in METRICS))
            if r["failed"]:
                print("  發散（不計入平均）：" + "、".join(f"{c}/seed{s}" for c, s in r["failed"]))
    else:
        boot = paired_bootstrap_iauroc(evals, args.a, args.b, args.n_boot, dataset=ds)
        tests = {m: category_wilcoxon(evals, args.a, args.b, m, ds) for m in METRICS}
        for name in (args.a, args.b):
            fl = failures_of(failures, name, ds)
            if fl:
                print(f"{name} 發散（成對比較排除）：" + "、".join(
                    f"{c}/seed{s}" for c in sorted(fl) for s in sorted(fl[c])))
        if boot["excluded_categories"]:
            print(f"無共同 seed 而排除的類別：{boot['excluded_categories']}")
        adj = holm({m: t["p_wilcoxon"] for m, t in tests.items()})
        for m in METRICS:
            tests[m]["p_holm"] = adj[m]
        print(f"{args.a} − {args.b}｜I-AUROC 成對 bootstrap：Δ={100 * boot['delta']:+.2f} pp，"
              f"95% CI [{100 * boot['ci95'][0]:+.2f}, {100 * boot['ci95'][1]:+.2f}]，"
              f"p={boot['p_boot']:.4f}")
        for m, t in tests.items():
            print(f"  {m}: Δ={100 * t['mean_delta']:+.2f} pp｜勝/負 {t['wins']}/{t['losses']}"
                  f"｜Wilcoxon p={t['p_wilcoxon']:.4f}（Holm {t['p_holm']:.4f}）")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"bootstrap": boot, "wilcoxon": tests}, f,
                          ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
