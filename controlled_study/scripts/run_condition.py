"""Train and evaluate one condition of the controlled study (MVTec AD or VisA).

Conditions (Table 1 of the manuscript):
  A      CARD, base resolution only                      (run prefix CARD)
  B      paired views, distillation on both views         (run prefix CARD-DO)
  C      full RC: paired views + consistency term         (run prefix CARD-RCL)
  RSA    random-scale augmentation, one size per step     (run prefix CARD-RRA)
  RD4AD  official RD4AD code (needs ext/RD4AD, see README)

All conditions: 200 epochs, batch 16, FP32, last-epoch checkpoint, divergence rule
(loss > 3 x running minimum). --grad_checkpoint only saves memory; it does not change the math.

Examples (run from the controlled_study directory):
  python scripts/run_condition.py --cond C --category bottle --seed 0
  python scripts/run_condition.py --cond A --category all --seeds 0 1 2 --protocols all
  python scripts/run_condition.py --cond C --dataset visa --category candle --seed 0

Evaluation protocols (written into each run folder):
  P3   native resampling at r = 256..512 (main protocol)      eval_res{r}.json, eval_r1_res{r}.json
  sig  P3 with the smoothing width scaled with r             eval_r1_sig_res{r}.json
  P2   resize back to 256 before inference                    eval_r1_rb_res{r}.json
  P1   digital enlargement (256 -> r)                         eval_r1_de_res{r}.json
  P4   teacher isolation (target / input at 256)              eval_r1_isoT_res{r}.json, eval_r1_isoI_res{r}.json
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset import MVTEC_CATEGORIES, VISA_CATEGORIES  # noqa: E402

CONDS = {
    "A": ("CARD", []),
    "B": ("CARD-DO", ["--rcl_weight", "1.0", "--grad_checkpoint", "--paired_distill"]),
    "C": ("CARD-RCL", ["--rcl_weight", "1.0", "--grad_checkpoint"]),
    "RSA": ("CARD-RRA", ["--rra_scales", "224,256,288,320", "--grad_checkpoint"]),
    "RD4AD": ("RD4AD", []),
}
RES = [256, 320, 384, 448, 512]
VARIANTS = {"sig": ("sig_", ["--sigma_scale"]), "P2": ("rb_", ["--resize_back", "256"]),
            "P1": ("de_", ["--digital_enlarge", "256"]),
            "P4": [("isoT_", ["--isolate", "target256"]), ("isoI_", ["--isolate", "input256"])]}


def eval_batch(r):
    return "8" if r <= 320 else "2"   # 12 GB GPU


def find_run(runs, exp_id, cat, seed):
    out = []
    for d in sorted(glob.glob(os.path.join(runs, f"{exp_id}_{cat}_2*"))):
        cfg = os.path.join(d, "config.json")
        if os.path.exists(cfg) and json.load(open(cfg, encoding="utf-8")).get("seed") == seed:
            out.append(d)
    return out[-1] if out else None


def call(cmd):
    print(">>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(CONDS))
    ap.add_argument("--dataset", default="mvtec", choices=["mvtec", "visa"])
    ap.add_argument("--category", default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seed", type=int, default=None, help="shortcut for a single seed")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--visa_root", default=os.path.join(ROOT, "visa"))
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs", "thesis"))
    ap.add_argument("--protocols", nargs="+", default=["P3"],
                    help="P3 sig P2 P1 P4, or 'all' (sig/P2/P1/P4 are MVTec only, CARD conditions only)")
    a = ap.parse_args()
    seeds = [a.seed] if a.seed is not None else a.seeds
    prots = ["P3", "sig", "P2", "P1", "P4"] if "all" in a.protocols else a.protocols
    cats = (MVTEC_CATEGORIES if a.dataset == "mvtec" else VISA_CATEGORIES) if a.category == "all" else [a.category]
    exp_id, extra = CONDS[a.cond]
    mod = "src.rd4ad_official" if a.cond == "RD4AD" else "src.train"
    py = sys.executable
    data_args = ["--data", a.data, "--visa_root", a.visa_root]

    for seed in seeds:
        for cat in cats:
            rd = find_run(a.runs, exp_id, cat, seed)
            if rd is None or not os.path.exists(os.path.join(rd, "train_done.json")):
                head = [py, "-m", mod] + (["train"] if a.cond == "RD4AD" else [])
                call(head + ["--exp_id", exp_id, "--dataset", a.dataset, "--category", cat,
                             "--seed", str(seed), "--out_root", a.runs, *data_args, *extra])
                rd = find_run(a.runs, exp_id, cat, seed)
            if rd is None or os.path.exists(os.path.join(rd, "diverged.json")):
                print(f"[{exp_id}/{cat}/seed{seed}] diverged or missing; reported as a failed run, not retried")
                continue
            for r in RES:
                if "P3" in prots:
                    if a.cond == "RD4AD":
                        call([py, "-m", "src.rd4ad_official", "eval", "--run_dir", rd, "--resolution", str(r),
                              "--batch", eval_batch(r), *data_args])
                        continue
                    call([py, "-m", "src.eval_full", "--run_dir", rd, "--resolution", str(r),
                          "--batch", eval_batch(r), *data_args])
                    if a.dataset == "mvtec":
                        call([py, "-m", "src.eval_full", "--run_dir", rd, "--resolution", str(r),
                              "--batch", eval_batch(r), *data_args, "--no_csv",
                              "--out_name", f"eval_r1_res{r}.json"])
                if a.cond == "RD4AD" or a.dataset != "mvtec" or r == 256:
                    continue
                for p in prots:
                    if p == "P3":
                        continue
                    vs = VARIANTS[p] if isinstance(VARIANTS[p], list) else [VARIANTS[p]]
                    for pre, opt in vs:
                        call([py, "-m", "src.eval_full", "--run_dir", rd, "--resolution", str(r),
                              "--batch", eval_batch(r), *data_args, "--no_csv",
                              "--out_name", f"eval_r1_{pre}res{r}.json", *opt])


if __name__ == "__main__":
    main()
