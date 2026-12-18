"""
src/engine.py — training loop
PLAN_v4 §8: AdamW lr 3e-4 (head 1e-3), cosine, batch 64, ≤25 epoch,
early stopping patience 5 on PV-val macro-F1, AMP, channels_last, persistent_workers.
- train_one_epoch: returns train loss + macro-F1
- validate: returns val loss, macro-F1, accuracy, per-class F1, all predictions
- train_loop: orchestrates train/val, saves best checkpoint, early stopping
"""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import macro_f1_from_preds, accuracy_from_preds, GPUHourLogger, ensure_dir
from .transforms import get_eval_transform


def cutmix_batch(imgs: torch.Tensor, labels: torch.Tensor, alpha: float):
    """
    CutMix (Yun et al., 2019). Trả (imgs_mixed, labels_a, labels_b, lam) với lam = tỉ lệ diện tích
    thực tế của ảnh gốc sau khi cắt (đã hiệu chỉnh theo biên).
    """
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(imgs.size(0), device=imgs.device)
    H, W = imgs.shape[2], imgs.shape[3]
    cut = np.sqrt(1.0 - lam)
    ch, cw = int(H * cut), int(W * cut)
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2 = np.clip(cy - ch // 2, 0, H), np.clip(cy + ch // 2, 0, H)
    x1, x2 = np.clip(cx - cw // 2, 0, W), np.clip(cx + cw // 2, 0, W)
    imgs = imgs.clone()
    imgs[:, :, y1:y2, x1:x2] = imgs[perm, :, y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(H * W))
    return imgs, labels, labels[perm], lam


def train_one_epoch(model, loader, criterion, optimizer, device, use_amp=True,
                    cutmix: Optional[Dict[str, Any]] = None) -> Tuple[float, float]:
    """
    cutmix: None hoặc {"alpha": float, "prob": float} — áp CutMix cho từng batch với xác suất prob.
    (Trước v4.3 CutMix chưa từng được cài đặt: S2 thực chất chạy như S1 — xem PLAN §0.)
    """
    model.train()
    running_loss = 0.0
    y_true_all, y_pred_all = [], []
    amp_enabled = use_amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    n_mixed = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        mix = cutmix is not None and np.random.rand() < cutmix.get("prob", 0.5)
        if mix:
            imgs, ya, yb, lam = cutmix_batch(imgs, labels, cutmix.get("alpha", 1.0))
            n_mixed += 1

        with torch.autocast("cuda", enabled=amp_enabled):
            logits = model(imgs)
            if mix:
                loss = lam * criterion(logits, ya) + (1.0 - lam) * criterion(logits, yb)
            else:
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=1)
        y_true_all.extend(labels.cpu().numpy())
        y_pred_all.extend(preds.cpu().numpy())

    avg_loss = running_loss / len(loader.dataset) if len(loader.dataset) else 0.0
    macro_f1 = macro_f1_from_preds(y_true_all, y_pred_all)  # với batch CutMix: so với nhãn gốc (xấp xỉ)
    if cutmix is not None:
        print(f"    CutMix áp dụng {n_mixed}/{len(loader)} batch")
    return avg_loss, macro_f1


@torch.no_grad()
def validate(model, loader, criterion, device) -> Tuple[float, float, float, List[int], List[int], List[List[float]]]:
    model.eval()
    running_loss = 0.0
    y_true_all, y_pred_all = [], []
    all_logits = []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(imgs)
            loss = criterion(logits, labels)
        running_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=1)
        y_true_all.extend(labels.cpu().numpy().tolist())
        y_pred_all.extend(preds.cpu().numpy().tolist())
        all_logits.extend(logits.float().cpu().numpy().tolist())

    n = len(loader.dataset) or 1
    avg_loss = running_loss / n
    macro_f1 = macro_f1_from_preds(y_true_all, y_pred_all)
    acc = accuracy_from_preds(y_true_all, y_pred_all)
    return avg_loss, macro_f1, acc, y_true_all, y_pred_all, all_logits


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict[str, Any],
    ckpt_dir: str,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Full training loop. Returns summary dict with best_val_macro_f1, training_log, etc.
    Saves best checkpoint to {ckpt_dir}/best.pt (by val macro-F1).
    """
    ckpt_dir = ensure_dir(ckpt_dir)
    train_cfg = cfg.get("training", {})
    es_cfg = cfg.get("early_stopping", {})
    output_cfg = cfg.get("output", {})

    epochs = train_cfg.get("epochs", 25)
    lr = train_cfg.get("lr", 3e-4)
    head_lr = train_cfg.get("head_lr", 1e-3)
    wd = train_cfg.get("weight_decay", 0.01)
    use_amp = train_cfg.get("amp", True)

    # head params (fc/classifier) get higher lr
    head_params = []
    base_params = []
    head_names = ("fc", "classifier")
    for name, param in model.named_parameters():
        if any(h in name for h in head_names):
            head_params.append(param)
        else:
            base_params.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=wd,
    )

    # cosine schedule (no warmup by default per PLAN)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)

    best_f1 = -1.0  # -1: luôn lưu checkpoint ở epoch đầu, kể cả khi val F1 = 0
    patience = es_cfg.get("patience", 5)
    patience_counter = 0
    training_log = []
    gpu_log = GPUHourLogger()

    tr_cfg = cfg.get("transform", {})
    cutmix = ({"alpha": float(tr_cfg.get("cutmix_alpha", 1.0)), "prob": float(tr_cfg.get("cutmix_prob", 0.5))}
              if tr_cfg.get("cutmix", False) else None)
    if cutmix:
        print(f"  CutMix ON: alpha={cutmix['alpha']} prob={cutmix['prob']}")

    for epoch in range(1, epochs + 1):
        t_loss, t_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                       use_amp=use_amp, cutmix=cutmix)
        v_loss, v_f1, v_acc, _, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step()

        log_row = {"epoch": epoch, "train_loss": t_loss, "train_macro_f1": t_f1,
                   "val_loss": v_loss, "val_macro_f1": v_f1, "val_acc": v_acc,
                   "lr": optimizer.param_groups[0]["lr"]}
        training_log.append(log_row)
        print(f"  Epoch {epoch:02d}  train_loss={t_loss:.4f}  train_f1={t_f1:.4f}  "
              f"val_loss={v_loss:.4f}  val_f1={v_f1:.4f}  lr={optimizer.param_groups[0]['lr']:.6f}")

        if v_f1 > best_f1:
            best_f1 = v_f1
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
            torch.save({"epoch": epoch, "val_macro_f1": v_f1, "state_dict": model.state_dict()},
                       ckpt_dir / "best_checkpoint.pt")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    gpu_h = gpu_log.elapsed_hours()
    print(f"  Done in {gpu_log.elapsed_minutes():.1f} min ({gpu_h:.3f} GPU-h) | best val macro-F1 = {best_f1:.4f}")

    summary = {
        "best_val_macro_f1": best_f1,
        "gpu_hours": gpu_h,
        "epochs_run": len(training_log),
        "training_log": training_log,
    }
    # save training log
    log_path = ckpt_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_macro_f1",
                                               "val_loss", "val_macro_f1", "val_acc", "lr"])
        writer.writeheader()
        writer.writerows(training_log)
    return summary
