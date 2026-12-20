# -*- coding: utf-8 -*-
"""官方 RD4AD（Deng & Li, CVPR 2022）基線包裝。

模型程式碼直接取自官方 repo（ext/RD4AD，hq-deng/RD4AD），不做任何修改；
本模組只負責：
  1. 訓練：逐行對齊官方 main.py 的配方
     - WRN50-2 教師（凍結、eval）、OCBE（bn）+ de_wide_resnet50_2 解碼器
     - Adam(lr=0.005, betas=(0.5, 0.999))、batch 16、200 epoch、FP32
     - loss = Σ_scale mean(1 - cos(flatten(t), flatten(s)))（官方 loss_fucntion）
     - shuffle=True、drop_last=False（官方 DataLoader 預設）
     - 取最後一個 epoch 的權重（官方每 10 epoch 覆寫一次 checkpoint，最終即第 200 epoch）
  2. 推論：官方 cal_anomaly_map（amap_mode='a' 相加、bilinear align_corners=True）
     + scipy gaussian_filter(σ=4) + 影像分數取最大值
  3. 評估：與 CARD 共用資料載入器（src.dataset）與指標（src.metrics，精確 AUPRO），
     輸出格式與 src.eval_full 相同（含逐影像分數），寫入 results/thesis/master_results.csv

與官方的差異（須於論文揭露）：
  - 資料前處理用本專案載入器：Resize((256,256)) 不保持長寬比。官方為 Resize(256)+CenterCrop(256)，
    對方形的 MVTec 等價；對非方形的 VisA 官方會裁切邊緣，本專案為了與 CARD 一致而不裁切。
  - 遮罩以最近鄰縮放後 >0 二值化（官方為 bilinear 後 >0.5）。
  - AUPRO 為精確全門檻計算（官方 compute_pro 為 200 門檻、逐張影像平均）。
  - seed 依每個類別各自設定（官方只在程式開頭設一次 seed=111）。

用法：
  python -m src.rd4ad_official train --category bottle --seed 0
  python -m src.rd4ad_official eval  --run_dir runs/thesis/RD4AD_bottle_...
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from .dataset import ManifestDataset, MVTecTrainDataset, MVTecTestDataset, VisADataset
from .eval_full import append_master_csv, manifest_test_set
from .metrics import aupro, image_auroc, pixel_auroc
from .repro import (PROJECT_ROOT, collect_env, dump_json, file_sha256, git_guard,
                    make_run_dir, seed_worker, set_seed)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RD4AD_DIR = os.path.join(PROJECT_ROOT, "ext", "RD4AD")
RD4AD_EXPECTED_COMMIT = "6554076872c65f8784f6ece8cfb39ce77e1aee12"

# 官方 main.py 的固定超參數
OFFICIAL = {
    "epochs": 200,
    "lr": 0.005,
    "betas": (0.5, 0.999),
    "batch_size": 16,
    "image_size": 256,
    "gaussian_sigma": 4,
    "amap_mode": "a",
    "score": "max",
}


def _load_official_module(name: str):
    """以獨立模組名載入官方檔案，避免與 src.dataset 等名稱衝突。"""
    path = os.path.join(RD4AD_DIR, f"{name}.py")
    if not os.path.exists(path):
        raise SystemExit(f"找不到官方 RD4AD：{path}\n"
                         "請執行 git clone https://github.com/hq-deng/RD4AD.git ext/RD4AD")
    spec = importlib.util.spec_from_file_location(f"rd4ad_official_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def official_repo_state() -> dict:
    """紀錄官方 repo 的 commit 與是否被修改；被修改即中止。"""
    def git(*a):
        return subprocess.run(["git", "-C", RD4AD_DIR, *a], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    commit = git("rev-parse", "HEAD")
    # 只看已追蹤檔案的修改；匯入官方模組會產生未追蹤的 __pycache__，不算修改
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"ext/RD4AD 被修改過，拒絕使用：\n{dirty}")
    if commit != RD4AD_EXPECTED_COMMIT:
        raise SystemExit(f"ext/RD4AD commit {commit} 與預期 {RD4AD_EXPECTED_COMMIT} 不符")
    return {"repo": "https://github.com/hq-deng/RD4AD", "commit": commit}


def build_official(device: str):
    resnet = _load_official_module("resnet")
    de_resnet = _load_official_module("de_resnet")
    encoder, bn = resnet.wide_resnet50_2(pretrained=True)
    decoder = de_resnet.de_wide_resnet50_2(pretrained=False)
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)   # 官方未設，但 optimizer 只含 bn+decoder，效果相同；省顯存
    return encoder, bn.to(device), decoder.to(device)


def official_loss(a, b):
    """官方 main.py 的 loss_fucntion（逐字對齊）。"""
    cos_loss = torch.nn.CosineSimilarity()
    loss = 0
    for item in range(len(a)):
        loss += torch.mean(1 - cos_loss(a[item].view(a[item].shape[0], -1),
                                        b[item].view(b[item].shape[0], -1)))
    return loss


@torch.no_grad()
def official_anomaly_maps(inputs, outputs, out_size: int) -> np.ndarray:
    """官方 cal_anomaly_map(amap_mode='a') 的批次版本 + gaussian_filter(σ=4)。

    回傳 [B, H, W] float64。逐張做 scipy 平滑，與官方 batch_size=1 的結果相同。
    """
    amap = None
    for fs, ft in zip(inputs, outputs):
        a = 1 - F.cosine_similarity(fs, ft)              # [B, h, w]
        a = F.interpolate(a.unsqueeze(1), size=out_size, mode="bilinear",
                          align_corners=True)[:, 0]
        amap = a if amap is None else amap + a
    amap = amap.double().cpu().numpy()
    return np.stack([gaussian_filter(m, sigma=OFFICIAL["gaussian_sigma"]) for m in amap])


def _train_set(args):
    if args.dataset == "manifest":
        return ManifestDataset(args.manifest_root, args.train_manifest, split="train",
                               img_size=OFFICIAL["image_size"])
    if args.dataset == "visa":
        return VisADataset(args.visa_root, args.category, split="train",
                           img_size=OFFICIAL["image_size"])
    return MVTecTrainDataset(args.data, args.category, img_size=OFFICIAL["image_size"])


def _test_set(dataset: str, category: str, resolution: int, data_root: str, visa_root: str,
              config: dict | None = None):
    if dataset == "manifest":
        return manifest_test_set(config, resolution)
    if dataset == "visa":
        return VisADataset(visa_root, category, split="test", img_size=resolution)
    return MVTecTestDataset(data_root, category, img_size=resolution)


def train(args) -> str:
    commit_hash = git_guard()
    repo = official_repo_state()
    set_seed(args.seed)
    device = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("找不到 CUDA 裝置")

    run_dir = make_run_dir(args.out_root, args.exp_id, args.category)
    log_f = open(os.path.join(run_dir, "train.log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    config = {
        "exp_id": args.exp_id, "run_id": os.path.basename(run_dir),
        "method": "RD4AD (official code)", "official_repo": repo,
        "dataset": args.dataset, "category": args.category, "seed": args.seed,
        "git_commit": commit_hash, "official_hparams": OFFICIAL,
        "precision": "fp32", "drop_last": False, "ckpt_select": "last",
        "epochs": args.epochs or OFFICIAL["epochs"],
        "manifest_root": args.manifest_root, "train_manifest": args.train_manifest,
        "test_manifest": args.test_manifest,
        "train_manifest_sha256": file_sha256(args.train_manifest) if args.train_manifest else None,
        "test_manifest_sha256": file_sha256(args.test_manifest) if args.test_manifest else None,
        "argv": sys.argv,
    }
    dump_json(os.path.join(run_dir, "config.json"), config)
    dump_json(os.path.join(run_dir, "env.json"), collect_env(commit_hash, args.seed))

    train_set = _train_set(args)
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(train_set, batch_size=OFFICIAL["batch_size"], shuffle=True,
                        num_workers=args.workers, pin_memory=True,
                        worker_init_fn=seed_worker, generator=g,
                        persistent_workers=(args.workers > 0))

    encoder, bn, decoder = build_official(device)
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(bn.parameters()),
                                 lr=OFFICIAL["lr"], betas=OFFICIAL["betas"])
    epochs = args.epochs or OFFICIAL["epochs"]
    log(f"[{config['run_id']}] RD4AD official｜commit={commit_hash[:12]}｜"
        f"n_train={len(train_set)}｜epochs={epochs}｜seed={args.seed}")

    t0 = time.time()
    for epoch in range(epochs):
        bn.train()
        decoder.train()
        losses = []
        for batch in loader:
            img = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
            inputs = encoder(img)
            outputs = decoder(bn(inputs))
            loss = official_loss(inputs, outputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        mean_loss = float(np.mean(losses))
        log(f"epoch [{epoch + 1}/{epochs}] loss:{mean_loss:.4f}｜{time.time() - t0:.0f}s")
        if not np.isfinite(mean_loss):
            dump_json(os.path.join(run_dir, "diverged.json"), {"epoch": epoch + 1,
                                                               "loss": mean_loss})
            raise SystemExit("loss 非有限值，中止")

    ckpt_path = os.path.join(run_dir, "ckpt_best.pth")
    torch.save({"method": "rd4ad_official", "bn": bn.state_dict(),
                "decoder": decoder.state_dict(), "exp_id": args.exp_id,
                "run_id": config["run_id"], "dataset": args.dataset,
                "category": args.category, "seed": args.seed,
                "git_commit": commit_hash, "official_repo": repo, "config": config,
                "best_epoch": epochs - 1, "ckpt_select": "last",
                "protocol": {k: OFFICIAL[k] for k in
                             ("gaussian_sigma", "amap_mode", "score")}}, ckpt_path)
    dump_json(os.path.join(run_dir, "train_done.json"),
              {"epochs": epochs, "final_loss": mean_loss,
               "train_seconds": round(time.time() - t0, 1)})
    log(f"完成，checkpoint：{ckpt_path}")
    log_f.close()
    return run_dir


@torch.no_grad()
def evaluate(ckpt_path: str, resolution: int, data_root: str, visa_root: str,
             batch: int = 8, workers: int = 4) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("method") != "rd4ad_official":
        raise RuntimeError(f"{ckpt_path} 不是官方 RD4AD checkpoint")
    encoder, bn, decoder = build_official(device)
    bn.load_state_dict(ckpt["bn"])
    decoder.load_state_dict(ckpt["decoder"])
    bn.eval()
    decoder.eval()

    test_set = _test_set(ckpt["dataset"], ckpt["category"], resolution, data_root, visa_root,
                         ckpt.get("config"))
    loader = DataLoader(test_set, batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=(device == "cuda"))
    labels, scores, paths, masks, maps = [], [], [], [], []
    for imgs, m, lbls, p in loader:
        imgs = imgs.to(device, non_blocking=True)
        inputs = encoder(imgs)
        outputs = decoder(bn(inputs))
        amap = official_anomaly_maps(inputs, outputs, imgs.shape[-1])
        maps.append(amap.astype(np.float32))
        masks.append(m[:, 0].numpy().astype(np.uint8))
        scores.extend(amap.reshape(len(amap), -1).max(axis=1).tolist())
        labels.extend(int(x) for x in lbls.tolist())
        paths.extend(p)

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    masks = np.concatenate(masks)
    maps = np.concatenate(maps)
    return {
        "exp_id": ckpt["exp_id"], "run_id": ckpt["run_id"], "method": "rd4ad_official",
        "category": ckpt["category"], "dataset": ckpt["dataset"], "seed": ckpt["seed"],
        "commit_hash": ckpt["git_commit"], "official_repo": ckpt["official_repo"],
        "eval_resolution": resolution,
        "i_auroc": image_auroc(labels, scores),
        "p_auroc": pixel_auroc(masks, maps),
        "aupro": aupro(masks, maps),
        "num_test": int(len(labels)), "num_anomaly": int(labels.sum()),
        "best_epoch": int(ckpt["best_epoch"]) + 1, "ckpt_select": ckpt["ckpt_select"],
        "protocol": ckpt["protocol"], "aupro_method": "exact (all thresholds)",
        "ckpt_path": ckpt_path, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "per_image": [{"path": a, "label": int(b), "score": float(c)}
                      for a, b, c in zip(paths, labels.tolist(), scores.tolist())],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="官方 RD4AD 基線（訓練／評估）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--category", required=True)
    t.add_argument("--dataset", choices=["mvtec", "visa", "manifest"], default="mvtec")
    t.add_argument("--manifest_root", default=None)
    t.add_argument("--train_manifest", default=None)
    t.add_argument("--test_manifest", default=None)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--exp_id", default="RD4AD")
    t.add_argument("--out_root", default="./runs/thesis")
    t.add_argument("--data", default="./data")
    t.add_argument("--visa_root", default="./visa")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--epochs", type=int, default=None,
                   help="預設官方 200；大型資料集（MIAD 4000 張）依固定步數預算調整，須於論文揭露")
    t.add_argument("--eval", action="store_true", help="訓練後立即於 256 評估並寫入 csv")

    e = sub.add_parser("eval")
    e.add_argument("--run_dir", required=True)
    e.add_argument("--resolution", type=int, default=256)
    e.add_argument("--data", default="./data")
    e.add_argument("--visa_root", default="./visa")
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--master_csv", default="./results/thesis/master_results.csv")
    e.add_argument("--no_csv", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train":
        run_dir = train(args)
        if not args.eval:
            return
        args = argparse.Namespace(run_dir=run_dir, resolution=256, data=args.data,
                                  visa_root=args.visa_root, batch=8,
                                  workers=args.workers, no_csv=False,
                                  master_csv="./results/thesis/master_results.csv")

    ckpt_path = os.path.join(args.run_dir, "ckpt_best.pth")
    res = evaluate(ckpt_path, args.resolution, args.data, args.visa_root,
                   args.batch, args.workers)
    out = os.path.join(args.run_dir, "eval_full.json" if args.resolution == 256
                       else f"eval_res{args.resolution}.json")
    dump_json(out, res)
    if not args.no_csv:
        append_master_csv(args.master_csv, res)
    print(f"[{res['exp_id']}/{res['category']}@{args.resolution}] "
          f"I-AUROC={res['i_auroc']:.4f}｜P-AUROC={res['p_auroc']:.4f}｜"
          f"AUPRO={res['aupro']:.4f}")


if __name__ == "__main__":
    main()
