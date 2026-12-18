#!/usr/bin/env python3
"""
scripts/bn_adapt.py — BN-stats adaptation (Stage E+, PLAN §2/§8)

Tính lại running mean/var của mọi BatchNorm trên ảnh PD-fit KHÔNG NHÃN, không backprop.
Thuộc nhóm "không dùng nhãn target" → xếp cạnh augmentation ở RQ2, annotation cost = 0.

Cách làm:
  1. Load checkpoint PV.
  2. reset_running_stats() + momentum=None → trung bình tích lũy trên TOÀN BỘ PD-fit
     (không phụ thuộc thứ tự batch như momentum 0.1).
  3. Chỉ BN ở train mode, mọi lớp khác (dropout…) ở eval mode. Forward 1 lượt, no_grad.
  4. Lưu state_dict. (Tùy chọn) báo cáo zero-shot trên PD-val trước/sau — PD-val B được dùng.

Ảnh thiếu → RAISE (bản cũ thay bằng ảnh đen và vẫn lưu checkpoint — xem PLAN v4.3 §0.3).

  python scripts/bn_adapt.py --checkpoint best.pt --pd-root .../plantdoc \
     --pd-pool pd_pool_split.csv --out results/checkpoints/bn_adapt.pt --eval-pd-val
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir
from src.datasets import load_pd_manifest, PDDataset, MAPPING_VERSION
from src.transforms import get_eval_transform
from src.models import load_checkpoint
from src.pd_eval import zero_shot_pd, fmt

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


@torch.no_grad()
def adapt_bn_stats(model: nn.Module, loader, device) -> int:
    bns = [m for m in model.modules() if isinstance(m, BN_TYPES)]
    if not bns:
        raise ValueError("Model không có BatchNorm — BN-adapt không áp dụng được")
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None      # cumulative moving average
        m.train()
    n = 0
    for imgs, _, _ in loader:
        model(imgs.to(device, non_blocking=True))
        n += len(imgs)
    model.eval()
    for m in bns:
        m.momentum = 0.1
    return n


@torch.no_grad()
def logits_on(model, loader, device):
    model.eval()
    out, ys = [], []
    for imgs, y, _ in loader:
        out.append(model(imgs.to(device)).float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(out), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser(description="BN-stats adaptation on PD-fit (no labels)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--pd-root", required=True)
    ap.add_argument("--pd-pool", "--pd-fit-manifest", required=True, help="pd_pool_split.csv")
    ap.add_argument("--out", required=True, help="đường dẫn checkpoint đầu ra .pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--eval-pd-val", action="store_true", help="báo cáo zero-shot PD-val trước/sau")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"BN adaptation | {args.checkpoint} | device={device} | mapping={MAPPING_VERSION}")
    model = load_checkpoint(args.arch, args.checkpoint, device)
    tfm = get_eval_transform()

    def mk(df, shuffle):
        return DataLoader(PDDataset(df, args.pd_root, tfm), batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=(device == "cuda"))

    df_fit = load_pd_manifest(args.pd_pool, "PD-fit")
    fit_loader = mk(df_fit, shuffle=True)   # PDDataset đã raise nếu thiếu ảnh
    print(f"PD-fit: {len(df_fit)} ảnh (không dùng nhãn)")

    info = {"checkpoint": args.checkpoint, "mapping_version": MAPPING_VERSION,
            "n_unlabeled_images": len(df_fit), "annotation_cost": 0}
    if args.eval_pd_val:
        val_loader = mk(load_pd_manifest(args.pd_pool, "PD-val"), shuffle=False)
        lg, y = logits_on(model, val_loader, device)
        before = zero_shot_pd(lg, y)
        print("PD-val zero-shot TRƯỚC BN-adapt: " + fmt(before))
        info["pd_val_before"] = before

    n = adapt_bn_stats(model, fit_loader, device)
    print(f"Đã cập nhật BN stats trên {n} ảnh ({len(fit_loader)} batch).")
    info["n_forwarded"] = n
    info["n_batches"] = len(fit_loader)

    if args.eval_pd_val:
        lg, y = logits_on(model, val_loader, device)
        after = zero_shot_pd(lg, y)
        print("PD-val zero-shot SAU BN-adapt : " + fmt(after))
        info["pd_val_after"] = after

    out = Path(args.out)
    ensure_dir(out.parent)
    torch.save(model.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"Saved -> {out} (+ {out.with_suffix('.json').name}) · annotation cost = 0")


if __name__ == "__main__":
    main()
