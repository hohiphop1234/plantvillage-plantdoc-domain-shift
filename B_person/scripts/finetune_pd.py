#!/usr/bin/env python3
"""
scripts/finetune_pd.py — Stage D: full fine-tune trên PD-fit theo budget nhãn (PLAN §6, §8)

- Khởi tạo từ checkpoint PV, thay head bằng 27 lớp PD. Hàng của head mới được khởi tạo từ hàng head PV
  tương ứng nếu lớp PD có đúng một lớp PV ghép vào (--head-init pv), còn lại random.
- Tập train = cùng tập lồng nhau với probe_curve.py ở (seed, resample) → đường full FT và linear probe
  dùng ĐÚNG cùng ảnh, so sánh được trực tiếp trên Figure 2.
- 2 epoch đầu chỉ train head (warmup), sau đó mở toàn bộ: AdamW backbone 1e-4 / head 1e-3, cosine.
- Chọn checkpoint theo PD-val macro-F1 (được phép cho RQ3 — nhãn PD-val cộng vào annotation cost).
- Budget nhỏ (27 ảnh = 1 batch) → số epoch tự tăng để đủ --min-steps bước cập nhật.

  python scripts/finetune_pd.py --checkpoint best.pt --pd-root .../plantdoc --pd-pool pd_pool_split.csv \
     --budget 108 --seed 0 --out-dir results/stage_d
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir, seed_everything
from src.datasets import (load_pd_manifest, PDDataset, NUM_PD_CLASSES, PD_CLASSES, PD_IDX_TO_PV_IDX,
                          MAPPING_VERSION, NUM_CLASSES)
from src.transforms import get_eval_transform, IMAGENET_MEAN, IMAGENET_STD
from src.models import load_checkpoint
from src.budget import nested_allocations
from src.pd_eval import metrics


def replace_head(model: nn.Module, n_out: int, init_from_pv: bool) -> nn.Module:
    name, old = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    new = nn.Linear(old.in_features, n_out)
    if init_from_pv and old.out_features == NUM_CLASSES:
        with torch.no_grad():
            for pd_i, pv_i in enumerate(PD_IDX_TO_PV_IDX):
                if pv_i >= 0:
                    new.weight[pd_i].copy_(old.weight[pv_i])
                    new.bias[pd_i].copy_(old.bias[pv_i])
    parent = model
    parts = name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new.to(old.weight.device))
    return model, new


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps, lgs = [], [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", enabled=(device == "cuda")):
            lg = model(x.to(device))
        lgs.append(lg.float().cpu().numpy())
        ps.append(lg.argmax(1).cpu().numpy())
        ys.append(np.asarray(y))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return metrics(y, p, labels=np.unique(y)), y, p, np.concatenate(lgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="checkpoint PV (Stage B, chọn theo PV-val)")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--pd-root", required=True)
    ap.add_argument("--pd-pool", required=True)
    ap.add_argument("--budget", required=True, help="số nhãn (27, 54, ...) hoặc 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", type=int, default=0, help="khớp resample của probe_curve")
    ap.add_argument("--out-dir", default="results/stage_d")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--min-steps", type=int, default=200)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5, help="tính theo số lần eval")
    ap.add_argument("--head-init", choices=["pv", "random"], default="pv")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    t0 = time.perf_counter()

    df_fit = load_pd_manifest(args.pd_pool, "PD-fit")
    df_val = load_pd_manifest(args.pd_pool, "PD-val")
    b = -1 if str(args.budget).lower() == "all" else int(args.budget)
    rng = np.random.RandomState(args.seed * 1000 + args.resample)   # giống probe_curve.py
    ladder = sorted({x for x in [27, 54, 108, 216, 432, 864] if b < 0 or x <= b} | {b},
                    key=lambda v: (v < 0, v))
    _, idx, cnt = nested_allocations(df_fit["pd_label"].to_numpy(), ladder, rng)
    train_idx = idx[b]
    budget_name = "all" if b < 0 else str(b)
    print(f"Stage D | budget={budget_name} ({len(train_idx)} ảnh, {cnt[b].min()}–{cnt[b].max()}/lớp) | "
          f"seed={args.seed} | device={device} | mapping={MAPPING_VERSION}")

    train_tf = T.Compose([T.Resize(256), T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    ds_fit = Subset(PDDataset(df_fit, args.pd_root, train_tf), train_idx.tolist())
    ds_val = PDDataset(df_val, args.pd_root, get_eval_transform())
    g = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(ds_fit, batch_size=args.batch_size, shuffle=True, generator=g,
                    num_workers=args.num_workers, pin_memory=(device == "cuda"), drop_last=False)
    vl = DataLoader(ds_val, batch_size=64, shuffle=False, num_workers=args.num_workers)

    model = load_checkpoint(args.arch, args.checkpoint, device)
    model, head = replace_head(model, NUM_PD_CLASSES, args.head_init == "pv")
    model.to(device)

    epochs = max(args.epochs, math.ceil(args.min_steps / max(1, len(tl))))
    eval_every = max(1, epochs // 30)
    head_ids = {id(p) for p in head.parameters()}
    base = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": base, "lr": args.lr}, {"params": head.parameters(), "lr": args.head_lr}],
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - args.warmup_epochs))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    print(f"  {epochs} epoch × {len(tl)} batch · eval mỗi {eval_every} epoch · warmup head {args.warmup_epochs} epoch")

    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        warm = ep <= args.warmup_epochs
        for p in base:
            p.requires_grad_(not warm)
        model.train()
        for x, y, _ in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if not warm:
            sched.step()
        if ep % eval_every == 0 or ep == epochs:
            m, *_ = evaluate(model, vl, device)
            log.append({"epoch": ep, "loss": float(loss.item()), "val_macro_f1": m["macro_f1"]})
            if m["macro_f1"] > best:
                best, bad = m["macro_f1"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= args.patience and not warm:
                print(f"  early stop ở epoch {ep}")
                break

    model.load_state_dict(best_state)
    m, y, p, lg = evaluate(model, vl, device)
    gpu_h = (time.perf_counter() - t0) / 3600
    print(f"  Best PD-val macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} · {gpu_h * 60:.1f} phút")

    out = ensure_dir(args.out_dir)
    tag = f"ft_b{budget_name}_s{args.seed}_r{args.resample}"
    ckpt = ensure_dir(out / "checkpoints") / f"{tag}.pt"
    torch.save({"state_dict": model.state_dict(), "head": "pd", "pd_classes": PD_CLASSES,
                "source_checkpoint": args.checkpoint, "budget": budget_name, "seed": args.seed,
                "mapping_version": MAPPING_VERSION}, ckpt)
    pred_dir = ensure_dir(out / "predictions")
    with open(pred_dir / f"{tag}_pd_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "y_true", "y_pred"])
        w.writerows(zip(ds_val.ids, y.tolist(), p.tolist()))
    (out / "logs").mkdir(exist_ok=True)
    (out / "logs" / f"{tag}.json").write_text(json.dumps({"log": log, "args": vars(args)}, indent=2))

    row = {"path": "full_ft", "budget": budget_name, "n_labels": len(train_idx),
           "n_labels_train_plus_val": len(train_idx) + len(df_val), "seed": args.seed,
           "resample": args.resample, "eval_split": "pd_val", "macro_f1": round(m["macro_f1"], 4),
           "accuracy": round(m["accuracy"], 4), "balanced_acc": round(m["balanced_acc"], 4),
           "epochs_run": log[-1]["epoch"] if log else 0, "gpu_hours": round(gpu_h, 4),
           "mapping_version": MAPPING_VERSION, "checkpoint": str(ckpt)}
    res = out / "finetune_results.csv"
    new = not res.exists()
    with open(res, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"  -> {ckpt}\n  -> {res}")


if __name__ == "__main__":
    main()
