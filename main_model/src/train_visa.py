# -*- coding: utf-8 -*-
"""逐類別訓練 CARD 模型於 VisA 資料集（反向蒸餾 + CrossViT-PEG）。

與 src/train.py 完全相同的訓練配方（AdamW、warmup+cosine、梯度裁剪、BF16、
依 loss EMA 存最佳 checkpoint、--model 切換 cross/windows）；唯一差別是資料來源
改用 VisA：原始官方格式，依 <visa_root>/split_csv/1cls.csv 取 train split 的良品影像。

用法：
  python -m src.train_visa --visa_root ./visa --category all --model cross --epochs 350 --lr 5e-3 --batch 16 --out ./runs/cross_visa
  python -m src.train_visa --visa_root ./visa --category pcb1 --model cross --out ./runs/cross_visa
  # 中斷後接續（略過已跑完的類別，從上次 epoch 繼續）
  
  python -m src.train_visa --visa_root ./visa --category all --model cross --epochs 350 --lr 1e-3 --batch 32 --out ./runs/cross_visa/b_32_lr_1e-3 --resume

"""

from __future__ import annotations

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from .dataset import VISA_CATEGORIES, VisADataset
from .crossmodel import build_model as build_cross_model
from .windowsmodel import build_model as build_windows_model
# 共用 src/train.py 的訓練小工具，避免重複邏輯
from .train import _lr_at_epoch, _parse_scales, _non_teacher_state_dict


def _ckpt_paths(out_dir: str, category: str) -> tuple[str, str]:
    """回傳 (最佳評估用 .pth, 接續訓練用 _last.pth)。"""
    return (
        os.path.join(out_dir, f"{category}.pth"),
        os.path.join(out_dir, f"{category}_last.pth"),
    )


def _ckpt_metadata(model, category: str, args) -> dict:
    """checkpoint 共用的架構與資料集 metadata。"""
    meta = {
        "category": category,
        "img_size": args.img_size,
        "lite": args.lite,
        "single_branch": args.single_branch,
        "fusion": args.fusion,
        "use_peg": not args.no_peg,
        "model": args.model,
        "dataset": "visa",
    }
    if args.model == "windows":
        meta["window_size"] = model.window_size
    return meta


def _is_training_complete(out_dir: str, category: str, total_epochs: int) -> bool:
    """last checkpoint 的 epoch 已達目標，視為該類別訓練完成。"""
    _, last_ckpt_path = _ckpt_paths(out_dir, category)
    if os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location="cpu")
        if int(ckpt.get("epoch", -1)) >= total_epochs - 1:
            return True
    # 舊版僅存最佳 .pth、無 _last.pth 時的 fallback
    ckpt_path, _ = _ckpt_paths(out_dir, category)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if int(ckpt.get("best_epoch", -1)) >= total_epochs - 1:
            return True
    return False


def _load_resume_state(last_ckpt_path: str, model, optimizer) -> dict | None:
    """載入接續訓練狀態；檔案不存在或格式不符時回傳 None。"""
    if not os.path.exists(last_ckpt_path):
        return None
    ckpt = torch.load(last_ckpt_path, map_location="cpu")
    if "optimizer_state" not in ckpt or "epoch" not in ckpt:
        print(f"警告：{last_ckpt_path} 缺少接續欄位，將從頭訓練。")
        return None
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    non_teacher_missing = [k for k in missing if not k.startswith("teacher.")]
    if non_teacher_missing:
        print(f"警告：接續載入缺少非教師權重 {non_teacher_missing[:5]} ...")
    if unexpected:
        print(f"警告：接續載入多餘權重 {unexpected[:5]} ...")
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def train_one_category(args, category: str) -> str:
    """訓練單一 VisA 類別，回傳 checkpoint 路徑。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"  # 僅在 GPU 上啟用 BF16 autocast

    # 資料：VisA train split（全為良品）；VisADataset 回傳 4-tuple，訓練只取影像
    train_set = VisADataset(args.visa_root, category, split="train", img_size=args.img_size)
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
    print(f"[{category}] model={args.model}｜n_train={len(train_set)}｜"
          f"可訓練參數量：{n_params/1e6:.1f}M｜device={device}｜"
          f"single_branch={args.single_branch} fusion={args.fusion} "
          f"use_peg={not args.no_peg} rcl_weight={args.rcl_weight}")

    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-5)

    rcl_scales = _parse_scales(args.rcl_scales)

    os.makedirs(args.out, exist_ok=True)
    ckpt_path, last_ckpt_path = _ckpt_paths(args.out, category)

    if args.resume and _is_training_complete(args.out, category, args.epochs):
        print(f"[{category}] 已完成 {args.epochs} epoch，略過。")
        return ckpt_path

    start_epoch = 0
    best_loss_ema = float("inf")
    best_epoch = -1
    loss_ema = None
    ema_alpha = 0.1

    if args.resume:
        resumed = _load_resume_state(last_ckpt_path, model, optimizer)
        if resumed is not None:
            start_epoch = int(resumed["epoch"]) + 1
            best_loss_ema = float(resumed.get("best_loss_ema", float("inf")))
            best_epoch = int(resumed.get("best_epoch", -1))
            loss_ema = resumed.get("loss_ema")
            print(f"[{category}] 接續訓練：epoch {start_epoch}/{args.epochs}｜"
                  f"best@{best_epoch}({best_loss_ema:.4f})")
        elif os.path.exists(ckpt_path):
            # 舊版中斷：僅有最佳 .pth，無 optimizer／epoch 紀錄
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state"], strict=False)
            best_epoch = int(ckpt.get("best_epoch", -1))
            best_loss_ema = float(ckpt.get("best_loss_ema", float("inf")))
            print(f"[{category}] 警告：找不到 {last_ckpt_path}，"
                  f"僅從 {ckpt_path} 載入最佳權重，optimizer 與 epoch 從頭。")

    if start_epoch >= args.epochs:
        print(f"[{category}] 已完成 {args.epochs} epoch，略過。")
        return ckpt_path

    for epoch in range(start_epoch, args.epochs):
        lr = _lr_at_epoch(epoch, args.epochs, args.warmup, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        model.train()
        running = 0.0
        n_batches = 0
        t0 = time.time()
        for imgs, _mask, _label, _path in loader:  # VisA 回傳 4-tuple，僅用影像
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # crossmodel 的 distillation_loss 只收影像；RCL 為 windowsmodel 專屬
            loss_kwargs = (dict(rcl_weight=args.rcl_weight, rcl_scales=rcl_scales)
                           if args.model == "windows" else {})
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _ = model.distillation_loss(imgs, **loss_kwargs)
            else:
                loss, _ = model.distillation_loss(imgs, **loss_kwargs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)  # 梯度裁剪
            optimizer.step()

            running += float(loss.item())
            n_batches += 1

        epoch_loss = running / max(1, n_batches)
        loss_ema = epoch_loss if loss_ema is None else (
            (1 - ema_alpha) * loss_ema + ema_alpha * epoch_loss)

        # 依 loss EMA 存最佳，避免後段發散存到爛權重
        is_best = loss_ema < best_loss_ema
        if is_best:
            best_loss_ema = loss_ema
            best_epoch = epoch
            torch.save({
                "model_state": _non_teacher_state_dict(model),
                "best_epoch": best_epoch,
                "best_loss_ema": best_loss_ema,
                **_ckpt_metadata(model, category, args),
            }, ckpt_path)

        # 每 epoch 存接續用 checkpoint（含 optimizer 與 EMA 狀態）
        torch.save({
            "model_state": _non_teacher_state_dict(model),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_loss_ema": best_loss_ema,
            "loss_ema": loss_ema,
            **_ckpt_metadata(model, category, args),
        }, last_ckpt_path)

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            dt = time.time() - t0
            print(f"[{category}] epoch {epoch:3d}/{args.epochs}｜lr={lr:.2e}｜"
                  f"loss={epoch_loss:.4f}｜ema={loss_ema:.4f}｜"
                  f"best@{best_epoch}({best_loss_ema:.4f}){' *' if is_best else ''}｜"
                  f"{dt:.1f}s")

    print(f"[{category}] 完成，最佳 epoch={best_epoch}，存於 {ckpt_path}")
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="訓練 CARD 異常偵測模型（VisA 資料集）")
    parser.add_argument("--visa_root", default="./visa",
                        help="VisA 資料根目錄（原始官方格式，含 split_csv/1cls.csv）")
    parser.add_argument("--category", default="all",
                        help="VisA 物件名稱或 'all'（逐類別訓練全部 12 個物件）")
    parser.add_argument("--out", default="./runs/visa_checkpoints", help="checkpoint 輸出目錄")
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
    # L_RCL 旗標（僅 --model windows 有效）
    parser.add_argument("--rcl_weight", type=float, default=0.0,
                        help="解析度不變性損失權重（>0 時每步做兩次 forward；僅 windows）")
    parser.add_argument("--rcl_scales", default="192,320,384",
                        help="L_RCL 替代解析度，逗號分隔")
    parser.add_argument("--resume", action="store_true",
                        help="從 {category}_last.pth 接續；--category all 時略過已完成的類別")
    args = parser.parse_args()

    if args.category == "all":
        categories = VISA_CATEGORIES
    else:
        if args.category not in VISA_CATEGORIES:
            print(f"警告：'{args.category}' 不在標準 VisA 12 物件中，仍嘗試訓練。")
        categories = [args.category]

    for cat in categories:
        train_one_category(args, cat)


if __name__ == "__main__":
    main()
