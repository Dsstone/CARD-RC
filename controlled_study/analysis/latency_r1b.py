# -*- coding: utf-8 -*-
"""CMES R1 送出前待辦 A6：在同一台 GPU、同一套實作、同一協定下重新量測 Table 13 與 Table 14 的延遲。

協定：完整推論路徑（teacher → OCBE → decoder → 距離圖 → 平滑 → 影像分數），CUDA event 計時；
先在 512 px 持續跑 60 秒讓 GPU 時脈穩定；每個設定暖機 20 次後計時 100 次，
所有設定以隨機順序跑 3 輪，合計 300 次，報告中位數與四分位距；「縮回 256」含 GPU 上的 bilinear 縮放。
模型結構與期刊主模型相同（延遲與權重無關），權重取對照實驗 A 的 bottle seed 0。

用法：python tools/latency_r1b.py
輸出：results/r1/latency_v2.json
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT)
from src.eval_full import load_model_from_ckpt  # noqa: E402

from analysis.common import OUT as _OUT, RUNS  # noqa: E402
OUT = os.path.join(_OUT, "latency_v2.json")
RES = [256, 320, 384, 448, 512]


def find_ckpt():
    for d in sorted(os.listdir(RUNS)):
        if d.startswith("CARD_bottle_"):
            cfg = os.path.join(RUNS, d, "config.json")
            if os.path.exists(cfg) and json.load(open(cfg)).get("seed") == 0:
                return os.path.join(RUNS, d, "ckpt_best.pth")
    raise SystemExit("找不到 CARD bottle seed 0")


@torch.no_grad()
def make_runner(model, res, batch, dtype, resize_back):
    x = torch.randn(batch, 3, res, res, device="cuda")

    def run():
        y = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False) if resize_back else x
        if dtype == "bf16":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model(y)
        return model(y)
    return run


@torch.no_grad()
def timed(run, warmup=20, iters=100):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); run(); e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return out


@torch.no_grad()
def peak_mem(run):
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    run(); torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def main():
    torch.backends.cudnn.benchmark = False
    ck = find_ckpt()
    model, _ = load_model_from_ckpt(ck, "cuda")
    model.eval()
    cfgs = []
    for r in RES:
        cfgs.append(("native", r, 1, "fp32"))
        cfgs.append(("native", r, 1, "bf16"))
        if r <= 384:
            cfgs.append(("native", r, 16, "bf16"))
        if r > 256:
            cfgs.append(("resize_back", r, 1, "fp32"))
    runners = {c: make_runner(model, c[1], c[2], c[3], c[0] == "resize_back") for c in cfgs}
    mem = {c: peak_mem(runners[c]) for c in cfgs}
    burn = runners[("native", 512, 1, "fp32")]
    t0 = time.time()
    while time.time() - t0 < 60:
        burn()
    torch.cuda.synchronize()
    times = {c: [] for c in cfgs}
    rng = random.Random(0)
    for rnd in range(3):
        order = cfgs[:]; rng.shuffle(order)
        for c in order:
            times[c] += timed(runners[c])
        print(f"round {rnd + 1}/3 done", flush=True)
    rows = []
    for c in cfgs:
        t = np.array(times[c])
        q1, med, q3 = np.percentile(t, [25, 50, 75])
        rows.append({"mode": c[0], "resolution": c[1], "batch": c[2], "dtype": c[3],
                     "median_ms": round(float(med), 2), "q1_ms": round(float(q1), 2), "q3_ms": round(float(q3), 2),
                     "median_ms_per_image": round(float(med) / c[2], 2),
                     "mean_ms": round(float(t.mean()), 2), "n": int(t.size),
                     "peak_mem_mb": round(mem[c])})
        print(rows[-1], flush=True)
    json.dump({"ckpt": ck, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "protocol": "full inference path; 60 s burn-in at 512 px; per config 20 warm-up + 100 timed, "
                           "3 rounds in shuffled order (300 timings); CUDA events; median and IQR; "
                           "resize-back includes GPU bilinear resize",
               "rows": rows, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
