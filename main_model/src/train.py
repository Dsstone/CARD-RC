# -*- coding: utf-8 -*-
"""逐類別訓練 CARD 模型（反向蒸餾 + CrossViT-PEG）。

關鍵超參數（必須一致，請勿逐類別調參）：
- 輸入 256×256，batch 32，BF16 混合精度。
- AdamW（β1=0.9, β2=0.999, weight_decay=1e-5）。
- 學習率峰值 1e-3，前 10 epoch 線性 warmup，之後 cosine annealing 到 0。
- 每類別 200 epoch，梯度裁剪 max_norm=5。
- 依訓練 loss 的 EMA（alpha=0.1）存最佳 checkpoint。

用法：
  python -m src.train --data ./data --category all --epochs 350 --lr 5e-3 --batch 16 --out ./runs/cross/b_16_lr_5e-3 --model cross
  python -m src.train --data ./data --category all --out ./runs/checkpoints

python -m src.train --data ./data --category all --epochs 200 `
  --rcl_weight 0.1 --rcl_scales 224,288,320 `
  --rcl_warmup_epochs 50 --rcl_ramp_epochs 30 `
  --out ./runs/rcl_test/with_rcl

python -m src.train --data ./data --category screw --epochs 200 `
  --rcl_weight 0.1 --rcl_scales 224,288,320 `
  --rcl_warmup_epochs 50 --rcl_ramp_epochs 30 `
  --out ./runs/rcl_test/with_rcl

python -m src.train --data ./data --category transistor --epochs 350 `
  --rcl_weight 1 --rcl_scales 224,288,320 `
  --rcl_warmup_epochs 50 --rcl_ramp_epochs 30 `
  --out ./runs/rcl_test/with_rcl



"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from .dataset import MVTEC_CATEGORIES, MVTecTrainDataset
from .crossmodel import build_model as build_cross_model
from .windowsmodel import build_model as build_windows_model


def _parse_scales(text: str) -> Tuple[int, ...]:
    """把 "192,320,384" 解析成 (192,320,384)。"""
    return tuple(int(s) for s in text.split(",") if s.strip())


def _lr_at_epoch(epoch: int, total_epochs: int, warmup: int, peak_lr: float) -> float:
    """前 warmup epoch 線性升溫，之後 cosine annealing 到 0。"""
    if epoch < warmup:
        return peak_lr * float(epoch + 1) / float(max(1, warmup))
    progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * peak_lr * (1.0 + math.cos(math.pi * progress))


def _effective_rcl_weight(
    epoch: int,
    target: float,
    warmup_epochs: int,
    ramp_epochs: int,
) -> float:
    """L_RCL 有效權重：warmup 期間為 0，之後線性升到 target。"""
    if target <= 0 or epoch < warmup_epochs:
        return 0.0
    ramp = min(1.0, float(epoch - warmup_epochs) / float(max(1, ramp_epochs)))
    return target * ramp


def _non_teacher_state_dict(model: torch.nn.Module) -> dict:
    """只取非教師權重（教師為 ImageNet 凍結權重，不需存檔）。"""
    return {k: v for k, v in model.state_dict().items() if not k.startswith("teacher.")}


def train_one_category(args, category: str) -> str:
    """訓練單一類別，回傳 checkpoint 路徑。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"  # 僅在 GPU 上啟用 BF16 autocast

    # 資料
    train_set = MVTecTrainDataset(args.data, category, img_size=args.img_size)
    loader = DataLoader(
        train_set, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"), drop_last=True,
    )

    # 模型（依 --model 選擇 crossmodel 全域 cross 或 windowsmodel 視窗 cross）
    build_model = build_windows_model if args.model == "windows" else build_cross_model
    model = build_model(
        img_size=args.img_size,
        teacher_pretrained=args.teacher_pretrained,
        lite=args.lite,
        single_branch=args.single_branch,
        fusion=args.fusion,
        use_peg=not args.no_peg,
    ).to(device)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"[{category}] model={args.model}｜可訓練參數量：{n_params/1e6:.1f}M｜device={device}｜"
          f"single_branch={args.single_branch} fusion={args.fusion} "
          f"use_peg={not args.no_peg} rcl_weight={args.rcl_weight}")

    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-5)

    rcl_scales = _parse_scales(args.rcl_scales)
    best_loss_ema = float("inf")
    best_epoch = -1
    loss_ema = None
    ema_alpha = 0.1

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, f"{category}.pth")
    t0 = time.time()
    for epoch in range(args.epochs):
        lr = _lr_at_epoch(epoch, args.epochs, args.warmup, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        eff_rcl = _effective_rcl_weight(
            epoch, args.rcl_weight, args.rcl_warmup_epochs, args.rcl_ramp_epochs)

        model.train()
        running = 0.0
        running_distill = 0.0
        running_rcl = 0.0
        n_batches = 0
        # t0 = time.time()
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            loss_kwargs = dict(rcl_weight=eff_rcl, rcl_scales=rcl_scales)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, logs = model.distillation_loss(imgs, **loss_kwargs)
            else:
                loss, logs = model.distillation_loss(imgs, **loss_kwargs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)  # 梯度裁剪
            optimizer.step()

            running += float(loss.item())
            running_distill += float(logs["distill"].item()
                                     if hasattr(logs["distill"], "item")
                                     else logs["distill"])
            if eff_rcl > 0 and "rcl" in logs:
                running_rcl += float(logs["rcl"].item()
                                     if hasattr(logs["rcl"], "item")
                                     else logs["rcl"])
            n_batches += 1

        epoch_loss = running / max(1, n_batches)
        epoch_distill = running_distill / max(1, n_batches)
        epoch_rcl = running_rcl / max(1, n_batches) if eff_rcl > 0 else 0.0
        loss_ema = epoch_loss if loss_ema is None else (
            (1 - ema_alpha) * loss_ema + ema_alpha * epoch_loss)

        # 依 loss EMA 存最佳，避免後段發散存到爛權重
        is_best = loss_ema < best_loss_ema
        if is_best:
            best_loss_ema = loss_ema
            best_epoch = epoch
            torch.save({
                "model_state": _non_teacher_state_dict(model),
                "category": category,
                "img_size": args.img_size,
                "lite": args.lite,
                "best_epoch": best_epoch,
                "best_loss_ema": best_loss_ema,
                # 額外存消融設定，供 evaluate 正確重建相同架構
                "single_branch": args.single_branch,
                "fusion": args.fusion,
                "use_peg": not args.no_peg,
                "model": args.model,
                **({"window_size": model.window_size} if args.model == "windows" else {}),
            }, ckpt_path)

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            dt = time.time() - t0
            t0 = time.time()

            rcl_info = (f"｜distill={epoch_distill:.4f}｜rcl={epoch_rcl:.4f}"
                        f"｜eff_rcl={eff_rcl:.3f}"
                        if args.rcl_weight > 0 else "")
            print(f"[{category}] epoch {epoch:3d}/{args.epochs}｜lr={lr:.2e}｜"
                  f"loss={epoch_loss:.4f}｜ema={loss_ema:.4f}{rcl_info}｜"
                  f"best@{best_epoch}({best_loss_ema:.4f}){' *' if is_best else ''}｜"
                  f"{dt:.1f}s")

    print(f"[{category}] 完成，最佳 epoch={best_epoch}，存於 {ckpt_path}")
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="訓練 CARD 異常偵測模型")
    parser.add_argument("--data", required=True, help="MVTec AD 資料根目錄")
    parser.add_argument("--category", default="all",
                        help="類別名稱或 'all'（逐類別訓練全部 15 類）")
    parser.add_argument("--out", default="./runs/checkpoints", help="checkpoint 輸出目錄")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="學習率峰值")
    parser.add_argument("--warmup", type=int, default=10, help="線性 warmup epoch 數")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--model", default="cross", choices=["cross", "windows"],
                        help="選擇模型：cross=全域 cross-attention（src/crossmodel）；"
                             "windows=視窗 cross-attention（src/windowsmodel）")
    parser.add_argument("--lite", action="store_true", help="小配置快速流程測試")
    parser.add_argument("--teacher_pretrained", action="store_true", default=True,
                        help="使用 ImageNet 預訓練教師（正式訓練必須）")
    parser.add_argument("--no_teacher_pretrained", dest="teacher_pretrained",
                        action="store_false",
                        help="教師不載入預訓練（僅供無法下載權重時的流程測試，結果無意義）")
    # 消融旗標
    parser.add_argument("--single_branch", action="store_true",
                        help="只用粗分支（S2/S1 由粗分支上採樣導出）")
    parser.add_argument("--fusion", default="cross", choices=["cross", "concat", "none"],
                        help="分支融合方式")
    parser.add_argument("--no_peg", action="store_true",
                        help="改用可學習絕對位置編碼（會綁死解析度）")
    # L_RCL 旗標
    parser.add_argument("--rcl_weight", type=float, default=0.0,
                        help="L_RCL 目標權重（建議 0.1；>0 時每步做兩次 forward）")
    parser.add_argument("--rcl_scales", default="224,288,320",
                        help="L_RCL 替代解析度，逗號分隔（靠近 256，勿用 192/≥384）")
    parser.add_argument("--rcl_warmup_epochs", type=int, default=50,
                        help="前 N epoch 只跑主蒸餾，L_RCL 有效權重=0")
    parser.add_argument("--rcl_ramp_epochs", type=int, default=30,
                        help="warmup 後線性升權的 epoch 數")
    args = parser.parse_args()

    if args.category == "all":
        categories = MVTEC_CATEGORIES
    else:
        if args.category not in MVTEC_CATEGORIES:
            print(f"警告：'{args.category}' 不在標準 15 類中，仍嘗試訓練。")
        categories = [args.category]

    for cat in categories:
        train_one_category(args, cat)


if __name__ == "__main__":
    main()
