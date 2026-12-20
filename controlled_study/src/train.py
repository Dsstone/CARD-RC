# -*- coding: utf-8 -*-
"""逐類別訓練 CARD 模型（重建版，含完整溯源）。

訓練配方（通用設定，禁止逐類別調參）：
- 輸入 256×256、等效 batch 32（OOM 時 micro-batch × 梯度累積，等效不變）。
- AdamW（β1=0.9, β2=0.999, weight_decay=1e-5）、lr 峰值 1e-3、
  前 10 epoch 線性 warmup 後 cosine annealing 到 0、梯度裁剪 max_norm=5。
- 混合精度（AMP/BF16）預設不啟用；--amp 啟用時必須全部實驗一致並於報告揭露。
- L_RCL 排程：1-based epoch 1–50 權重 0（warmup）、51–80 線性升至目標值、其後維持。
  每個 epoch 的 log 都印出當前 rcl_weight。
- ckpt_best.pth = 被評估的 checkpoint：預設最後一個 epoch（--ckpt_select last）；
  舊版以訓練 loss EMA 選檔（--ckpt_select ema），BF16 發散時會靜默凍結在早期 epoch，已停用。
- 發散偵測：loss 非有限或超過歷史最低 3 倍即中止並寫 diverged.json（不產生 train_done.json）。
- 碩論重建預設：batch 16 真實 batch、FP32、推論協定見 CrossViTRDModel（RD4AD 預設）。
- seed=0（python/numpy/torch/cuda），DataLoader shuffle 用固定 seed 的 generator。

每個 run 產出 runs/{EXP-ID}_{category}_{YYYYMMDD-HHMM}/：
  config.json / env.json / train.log / ckpt_best.pth
git working tree 不乾淨則直接中止。

用法：
  python -m src.train --exp_id E1 --dataset mvtec --data ./data --category bottle
  python -m src.train --exp_id E2 --dataset mvtec --data ./data --category bottle --rcl_weight 1.0
  python -m src.train --exp_id E4 --dataset visa --visa_root ./visa --category pcb1
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import (MVTEC_CATEGORIES, VISA_CATEGORIES,
                      ManifestDataset, MVTecTrainDataset, VisADataset)
from .crossmodel import build_model
from .repro import (collect_env, dump_json, file_sha256, git_guard, make_run_dir,
                    seed_worker, set_seed)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class TeeLogger:
    """同時寫到 stdout 與 train.log。"""

    def __init__(self, log_path: str):
        self.f = open(log_path, "a", encoding="utf-8")

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def _parse_scales(text: str) -> Tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def _lr_at_epoch(epoch: int, total_epochs: int, warmup: int, peak_lr: float) -> float:
    """前 warmup epoch 線性升溫，之後 cosine annealing 到 0（epoch 為 0-based）。"""
    if epoch < warmup:
        return peak_lr * float(epoch + 1) / float(max(1, warmup))
    progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * peak_lr * (1.0 + math.cos(math.pi * progress))


def effective_rcl_weight(epoch: int, target: float,
                         warmup_epochs: int = 50, ramp_epochs: int = 30) -> float:
    """L_RCL 有效權重（epoch 為 0-based）。

    規格（1-based）：epoch 1–50 為 0、51–80 線性升至 target、其後維持 target。
    即 0-based：idx 0–49 → 0；idx 50 → target·(1/30)；idx 79 → target；之後 target。
    """
    if target <= 0 or epoch < warmup_epochs:
        return 0.0
    ramp = min(1.0, float(epoch - warmup_epochs + 1) / float(max(1, ramp_epochs)))
    return target * ramp


def _non_teacher_state_dict(model: torch.nn.Module) -> dict:
    """只存非教師權重（教師為 ImageNet 凍結權重）。"""
    return {k: v for k, v in model.state_dict().items() if not k.startswith("teacher.")}


def _build_train_dataset(args, category: str):
    if args.dataset == "manifest":
        return ManifestDataset(args.manifest_root, args.train_manifest, split="train",
                               img_size=args.img_size)
    if args.dataset == "visa":
        return VisADataset(args.visa_root, category, split="train",
                           img_size=args.img_size)
    return MVTecTrainDataset(args.data, category, img_size=args.img_size,
                             hflip=getattr(args, "hflip", False))


def _extract_images(batch):
    """MVTecTrainDataset 回傳影像張量；VisADataset 回傳 4-tuple。"""
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


def train_one_category(args, category: str) -> str:
    """訓練單一類別，回傳 run_dir。"""
    commit_hash = git_guard()          # 不乾淨直接 SystemExit
    set_seed(args.seed)

    run_dir = make_run_dir(args.out_root, args.exp_id, category)
    logger = TeeLogger(os.path.join(run_dir, "train.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("找不到 CUDA 裝置，中止（本重建規定於 RTX 4070 Ti 執行）。")

    # ---- 梯度累積：等效 batch = micro_batch × accum ----
    # 碩論重建：預設真實 batch（不累積）。累積會讓 BN 只看到 micro-batch，
    # 且小類別每 epoch 會丟掉大量殘段資料，僅在 OOM 時才可使用並須於論文揭露。
    micro_batch = args.micro_batch or args.batch
    if args.batch % micro_batch != 0:
        raise SystemExit(f"--batch {args.batch} 必須是 --micro_batch {micro_batch} 的整數倍")
    accum = args.batch // micro_batch
    if accum > 1:
        print(f"警告：使用梯度累積（micro {micro_batch} × {accum}），BN 統計量僅基於 micro-batch。")
    use_bf16 = args.precision == "bf16"

    config = {
        "exp_id": args.exp_id,
        "run_id": os.path.basename(run_dir),
        "dataset": args.dataset,
        "category": category,
        # dataset=manifest 時的資料定義（eval_full 依此重建測試集）
        "manifest_root": getattr(args, "manifest_root", None),
        "train_manifest": getattr(args, "train_manifest", None),
        "test_manifest": getattr(args, "test_manifest", None),
        "train_manifest_sha256": file_sha256(args.train_manifest)
            if getattr(args, "train_manifest", None) else None,
        "test_manifest_sha256": file_sha256(args.test_manifest)
            if getattr(args, "test_manifest", None) else None,
        "seed": args.seed,
        "git_commit": commit_hash,
        "img_size": args.img_size,
        "effective_batch": args.batch,
        "micro_batch": micro_batch,
        "grad_accum_steps": accum,
        "epochs": args.epochs,
        "lr": args.lr,
        "lr_warmup_epochs": args.warmup,
        "optimizer": "AdamW(betas=(0.9,0.999), weight_decay=1e-5)",
        "grad_clip_max_norm": 5.0,
        "precision": args.precision,
        "amp": use_bf16,
        "amp_dtype": "bf16" if use_bf16 else None,
        "backbone": "wide_resnet50_2 (ImageNet, frozen)",
        "single_branch": args.single_branch,
        "fusion": args.fusion,
        "use_peg": not args.no_peg,
        "pe_type": args.pe_type,
        # protocol 欄位於模型建立後填入（train/infer 權重、σ、分數方式）
        "rcl_weight_target": args.rcl_weight,
        "rcl_loss": getattr(args, "rcl_loss", "huber"),
        "rcl_scales": args.rcl_scales,
        "rra_scales": args.rra_scales or None,
        "grad_checkpoint": args.grad_checkpoint,
        "rcl_warmup_epochs": args.rcl_warmup_epochs,
        "rcl_ramp_epochs": args.rcl_ramp_epochs,
        "bn_eval_alt": getattr(args, "bn_eval_alt", False),
        "exposure_only": getattr(args, "exposure_only", False),
        "exposure_sched": getattr(args, "exposure_sched", "always"),
        "paired_distill": getattr(args, "paired_distill", False),
        "hflip": getattr(args, "hflip", False),
        "ckpt_select": args.ckpt_select,
        "divergence_factor": args.divergence_factor,
        "argv": sys.argv,
    }
    dump_json(os.path.join(run_dir, "env.json"), collect_env(commit_hash, args.seed))

    # ---- 資料 ----
    train_set = _build_train_dataset(args, category)
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(
        train_set, batch_size=micro_batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        worker_init_fn=seed_worker, generator=g,
        persistent_workers=(args.workers > 0),
    )

    # ---- 模型 ----
    model = build_model(
        img_size=args.img_size,
        teacher_pretrained=True,
        single_branch=args.single_branch,
        fusion=args.fusion,
        use_peg=not args.no_peg,
        pe_type=args.pe_type,
    ).to(device)
    model.decoder.grad_checkpoint = args.grad_checkpoint
    model.train()
    config["protocol"] = model.protocol()
    dump_json(os.path.join(run_dir, "config.json"), config)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    logger.log(f"[{config['run_id']}] commit={commit_hash[:12]}｜seed={args.seed}｜"
               f"n_train={len(train_set)}｜可訓練參數 {n_params / 1e6:.1f}M｜"
               f"batch={args.batch}（micro {micro_batch}×accum {accum}）｜"
               f"precision={args.precision}｜fusion={args.fusion}｜"
               f"use_peg={not args.no_peg}｜pe_type={args.pe_type}｜"
               f"rcl_target={args.rcl_weight}")

    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-5)
    rcl_scales = _parse_scales(args.rcl_scales)
    rra_scales = _parse_scales(args.rra_scales) if args.rra_scales else None

    ckpt_path = os.path.join(run_dir, "ckpt_best.pth")
    best_loss_ema = float("inf")
    best_epoch = -1
    best_epoch_ema = -1
    min_epoch_loss = float("inf")
    loss_ema = None
    ema_alpha = 0.1
    t_start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        lr = _lr_at_epoch(epoch, args.epochs, args.warmup, args.lr)
        for grp in optimizer.param_groups:
            grp["lr"] = lr
        eff_rcl = effective_rcl_weight(
            epoch, args.rcl_weight, args.rcl_warmup_epochs, args.rcl_ramp_epochs)
        # C2（僅曝露）：exposure_sched=rc 時，第二視角的前向與 L_RCL 同一時間開始（epoch 51 起）
        expo_on = getattr(args, "exposure_only", False) and (
            getattr(args, "exposure_sched", "always") == "always"
            or effective_rcl_weight(epoch, 1.0, args.rcl_warmup_epochs, args.rcl_ramp_epochs) > 0)

        model.train()
        running = running_distill = running_rcl = 0.0
        n_steps = 0
        micro_in_step = 0
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()

        for batch in loader:
            imgs = _extract_images(batch).to(device, non_blocking=True)
            if rra_scales:
                # RRA（E2 B2）：每步隨機選一個訓練尺度，整批縮放後做一次標準蒸餾
                s = random.choice(rra_scales)
                if s != imgs.shape[-1]:
                    imgs = F.interpolate(imgs, size=(s, s), mode="bilinear",
                                         align_corners=False)
            loss_kwargs = dict(rcl_weight=eff_rcl, rcl_scales=rcl_scales,
                               rcl_loss_fn=getattr(args, "rcl_loss", "huber"),
                               bn_eval_alt=getattr(args, "bn_eval_alt", False),
                               exposure_only=expo_on,
                               paired_distill=getattr(args, "paired_distill", False))
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, logs = model.distillation_loss(imgs, **loss_kwargs)
            else:
                loss, logs = model.distillation_loss(imgs, **loss_kwargs)

            (loss / accum).backward()
            micro_in_step += 1
            running += float(loss.item())
            running_distill += float(logs["distill"])
            if eff_rcl > 0 and "rcl" in logs:
                running_rcl += float(logs["rcl"])

            if micro_in_step == accum:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro_in_step = 0
                n_steps += 1
        # 不足一個累積組的尾端 micro-batch 直接捨棄（等效 batch 恆為 32）
        if micro_in_step:
            optimizer.zero_grad(set_to_none=True)

        n_micro = n_steps * accum + micro_in_step
        epoch_loss = running / max(1, n_micro)
        epoch_distill = running_distill / max(1, n_micro)
        epoch_rcl = running_rcl / max(1, n_micro) if eff_rcl > 0 else 0.0
        loss_ema = epoch_loss if loss_ema is None else (
            (1 - ema_alpha) * loss_ema + ema_alpha * epoch_loss)

        # ---- 發散偵測：非有限值，或 loss 超過歷史最低的 divergence_factor 倍 ----
        min_epoch_loss = min(min_epoch_loss, epoch_loss)
        if (not math.isfinite(epoch_loss)) or (
                epoch >= args.warmup and epoch_loss > args.divergence_factor * min_epoch_loss):
            msg = (f"[{category}] 訓練發散於 epoch {epoch + 1}：loss={epoch_loss:.4f}，"
                   f"歷史最低={min_epoch_loss:.4f}（門檻 ×{args.divergence_factor}）。"
                   f"此 run 作廢，不產生 train_done.json。")
            logger.log(msg)
            dump_json(os.path.join(run_dir, "diverged.json"), {
                "epoch": epoch + 1, "loss": epoch_loss, "min_loss": min_epoch_loss})
            logger.close()
            raise SystemExit(msg)

        is_best = loss_ema < best_loss_ema
        if is_best:
            best_loss_ema = loss_ema
            best_epoch_ema = epoch
        is_final = epoch == args.epochs - 1
        if (args.ckpt_select == "ema" and is_best) or (args.ckpt_select == "last" and is_final):
            best_epoch = epoch
            torch.save({
                "model_state": _non_teacher_state_dict(model),
                "best_epoch": best_epoch,          # 0-based；被評估之 epoch
                "best_loss_ema": best_loss_ema,
                "ckpt_select": args.ckpt_select,
                "config": config,
                "protocol": config["protocol"],
                # eval_full 依這些欄位重建相同架構
                "category": category,
                "dataset": args.dataset,
                "img_size": args.img_size,
                "single_branch": args.single_branch,
                "fusion": args.fusion,
                "use_peg": not args.no_peg,
                "pe_type": args.pe_type,
                "git_commit": commit_hash,
                "exp_id": args.exp_id,
                "run_id": config["run_id"],
                "seed": args.seed,
            }, ckpt_path)

        peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        # 規格要求：每 epoch 印出當前 rcl_weight
        logger.log(f"[{category}] epoch {epoch + 1:3d}/{args.epochs}｜lr={lr:.2e}｜"
                   f"rcl_weight={eff_rcl:.4f}｜loss={epoch_loss:.4f}｜"
                   f"distill={epoch_distill:.4f}｜rcl={epoch_rcl:.4f}｜"
                   f"ema={loss_ema:.4f}｜ema_min@{best_epoch_ema + 1}({best_loss_ema:.4f})"
                   f"{' *' if is_best else ''}｜peakVRAM={peak_gb:.2f}GB｜"
                   f"{time.time() - t0:.1f}s")

    total_min = (time.time() - t_start) / 60
    logger.log(f"[{category}] 訓練完成：{args.epochs} epochs｜{total_min:.1f} 分鐘｜"
               f"最佳 epoch={best_epoch + 1}｜ckpt={ckpt_path}")
    # 完成標記（run_queue 以此判斷訓練是否完整結束）
    dump_json(os.path.join(run_dir, "train_done.json"), {
        "epochs": args.epochs, "best_epoch": best_epoch + 1,
        "ckpt_select": args.ckpt_select,
        "ema_min_epoch": best_epoch_ema + 1,
        "total_minutes": round(total_min, 1),
    })
    logger.close()
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="訓練 CARD 模型（重建版）")
    p.add_argument("--exp_id", required=True, help="實驗代號（E1/E2/E4/E5-A1/...）")
    p.add_argument("--dataset", default="mvtec", choices=["mvtec", "visa", "manifest"])
    p.add_argument("--manifest_root", default=None, help="dataset=manifest：CSV 內路徑的根目錄")
    p.add_argument("--train_manifest", default=None, help="dataset=manifest：訓練清單 CSV")
    p.add_argument("--test_manifest", default=None, help="dataset=manifest：測試清單 CSV")
    p.add_argument("--data", default="./data", help="MVTec AD 資料根目錄")
    p.add_argument("--visa_root", default="./visa", help="VisA 資料根目錄")
    p.add_argument("--category", required=True, help="單一類別名稱")
    p.add_argument("--out_root", default="./runs", help="runs 根目錄")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16,
                   help="batch size（碩論重建預設 16，同 RD4AD 官方；真實 batch，不累積）")
    p.add_argument("--micro_batch", type=int, default=None,
                   help="僅 OOM 時使用：micro-batch × 累積（BN 只看 micro-batch，須揭露）")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=10, help="lr 線性 warmup epoch 數")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--precision", default="fp32", choices=["fp32", "bf16"],
                   help="數值精度；同一張比較表內的所有 run 必須一致")
    p.add_argument("--amp", action="store_true", help="舊旗標，等同 --precision bf16")
    p.add_argument("--ckpt_select", default="last", choices=["last", "ema"],
                   help="last=評估最後 epoch（碩論預設）；ema=訓練 loss EMA 最低（舊版）")
    p.add_argument("--divergence_factor", type=float, default=3.0,
                   help="warmup 後 epoch loss 超過歷史最低的此倍數即判定發散並中止")
    # 消融旗標
    p.add_argument("--single_branch", action="store_true")
    p.add_argument("--fusion", default="cross", choices=["cross", "concat", "none"])
    p.add_argument("--no_peg", action="store_true",
                   help="改用可學習絕對位置編碼（A1/A2 消融用；綁死解析度）")
    p.add_argument("--pe_type", default="peg", choices=["peg", "mscpe"])
    # L_RCL
    p.add_argument("--rcl_weight", type=float, default=0.0,
                   help="L_RCL 目標權重（E2 用 1.0；排程見 effective_rcl_weight）")
    p.add_argument("--rcl_scales", default="224,288,320")
    p.add_argument("--grad_checkpoint", action="store_true",
                   help="解碼器 activation checkpointing（只省顯存，數學相同；RRA 320 尺度 batch 16 需要）")
    p.add_argument("--rra_scales", default="",
                   help="RRA 多尺度訓練：每步隨機縮放到其中一個尺度（E2 B2 為 224,256,288,320）")
    p.add_argument("--rcl_warmup_epochs", type=int, default=50)
    p.add_argument("--rcl_ramp_epochs", type=int, default=30)
    p.add_argument("--rcl_loss", default="huber", choices=["huber", "mse"],
                   help="L_RCL 損失函數：huber（預設 Smooth-L1）或 mse（E4 L-a 消融）")
    p.add_argument("--bn_eval_alt", action="store_true",
                   help="替代尺度前向時凍結 BN running stats（E-0a Step3 BN 污染隔離用）")
    p.add_argument("--exposure_only", action="store_true",
                   help="E-6 C2：總是執行替代尺度前向（更新 BN stats），但 Huber 損失權重固定為 0")
    p.add_argument("--exposure_sched", default="always", choices=["always", "rc"],
                   help="exposure_only 的開始時間：always＝第 1 epoch 起；rc＝與 L_RCL 排程同時開始")
    p.add_argument("--paired_distill", action="store_true",
                   help="CMES R1 對照組 DO：第二視角（rcl_scales、rcl 排程）只算蒸餾損失，不算一致性；需搭配 --rcl_weight")
    p.add_argument("--hflip", action="store_true",
                   help="E-4 augmentation：訓練時隨機水平翻轉（p=0.5）")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.amp:
        args.precision = "bf16"
    if args.dataset == "manifest":
        if not (args.manifest_root and args.train_manifest and args.test_manifest):
            raise SystemExit("dataset=manifest 需要 --manifest_root --train_manifest --test_manifest")
        valid = [args.category]
    else:
        valid = MVTEC_CATEGORIES if args.dataset == "mvtec" else VISA_CATEGORIES
    if args.category not in valid:
        print(f"警告：'{args.category}' 不在 {args.dataset} 標準類別中，仍嘗試訓練。")
    train_one_category(args, args.category)


if __name__ == "__main__":
    main()
