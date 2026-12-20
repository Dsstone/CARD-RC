"""Paths and run lookup shared by the analysis scripts.

WORKDIR defaults to the controlled_study directory and can be overridden with the
environment variable CARD_RC_WORKDIR. Expected layout under WORKDIR:
  data/            MVTec AD (one folder per category)
  visa/            VisA
  runs/thesis/     one folder per training run (written by src.train / src.rd4ad_official)
  results/r1/      outputs of the analysis scripts
"""
import json
import os
from glob import glob

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.environ.get("CARD_RC_WORKDIR", WT)
RUNS = os.path.join(MAIN, "runs", "thesis")
DATA = os.path.join(MAIN, "data")
OUT = os.path.join(MAIN, "results", "r1")


def seed_runs(exp_id, cat, seed=0):
    out = []
    for d in sorted(glob(os.path.join(RUNS, f"{exp_id}_{cat}_2*"))):
        cfg = os.path.join(d, "config.json")
        if os.path.exists(cfg) and json.load(open(cfg, encoding="utf-8")).get("seed") == seed:
            out.append(d)
    return out


def finished_run(exp_id, cat, seed=0):
    done = [d for d in seed_runs(exp_id, cat, seed) if os.path.exists(os.path.join(d, "eval_full.json"))]
    return done[-1] if done else None
