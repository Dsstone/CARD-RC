# -*- coding: utf-8 -*-
"""再現性與溯源工具。

三條總則之一：每個數字必須可回溯至唯一 run-id、git commit hash、
config dump 與 checkpoint。本模組提供：
  - set_seed：全域 seed（python / numpy / torch / cuda）
  - git_guard：取得 commit hash；working tree 不乾淨則中止
  - collect_env：environment dump（GPU、pip freeze、git 狀態）
  - make_run_dir：runs/{EXP-ID}_{category}_{YYYYMMDD-HHMM}/ 目錄
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int = 0) -> None:
    """全域 seed：python / numpy / torch / cuda。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # benchmark=True 允許 cudnn 自動選演算法（速度優先；env.json 記錄此設定）
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """DataLoader worker 的 seed（由 torch 初始 seed 派生）。"""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _run_git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=PROJECT_ROOT, timeout=60,
    )
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} 失敗：{out.stderr.strip()}")
    return out.stdout


def git_guard() -> str:
    """回傳 HEAD commit hash；working tree 不乾淨（含未追蹤檔案）則中止。"""
    status = _run_git("status", "--porcelain").strip()
    if status:
        raise SystemExit(
            "git working tree 不乾淨，禁止啟動訓練（總則：溯源優先於速度）。\n"
            f"git status --porcelain：\n{status}"
        )
    return _run_git("rev-parse", "HEAD").strip()


def collect_env(commit_hash: str, seed: int) -> dict:
    """完整 environment dump，供 env.json。"""
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "seed": seed,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "git_commit": commit_hash,
        "git_diff": _run_git("diff"),          # git_guard 之後必為空字串
        "git_status": _run_git("status", "--porcelain"),
    }
    try:
        import torchvision
        env["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_total_mem_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30).stdout.strip()
            env["nvidia_smi"] = smi
        except (FileNotFoundError, subprocess.TimeoutExpired):
            env["nvidia_smi"] = "(nvidia-smi 不可用)"
    # 本機 `pip freeze` 會在探測某個 editable 安裝時崩潰（回傳空清單），
    # 改用 importlib.metadata 直接列出已安裝套件與版本
    from importlib import metadata
    env["pip_freeze"] = sorted({f"{d.metadata['Name']}=={d.version}"
                                for d in metadata.distributions() if d.metadata["Name"]},
                               key=str.lower)
    return env


def make_run_dir(runs_root: str, exp_id: str, category: str) -> str:
    """建立 runs/{EXP-ID}_{category}_{YYYYMMDD-HHMM}/，回傳路徑。

    同分鐘重複啟動時附加秒數避免衝突。
    """
    stamp = time.strftime("%Y%m%d-%H%M")
    run_dir = os.path.join(runs_root, f"{exp_id}_{category}_{stamp}")
    if os.path.exists(run_dir):
        run_dir = os.path.join(
            runs_root, f"{exp_id}_{category}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run_dir, exist_ok=False)
    return run_dir


def file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
