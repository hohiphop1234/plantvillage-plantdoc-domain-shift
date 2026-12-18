#!/usr/bin/env python3
"""
scripts/smoke_test.py — Smoke test: 1 epoch, 5% data, verify pipeline works
PLAN Phase 0: B chạy trước 27/09 để confirm pv_split.csv v2 + pipeline
Cách dùng:
  python scripts/smoke_test.py \
    --pv-root /kaggle/input/plantvillage-dataset/color \
    --pv-split ../notebooks/pv_split.csv \
    --class-mapping ../notebooks/class_mapping.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# local
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import seed_everything, load_yaml, GPUHourLogger
from src.datasets import load_pv_split, ImagePathDataset, CLASS_TO_IDX, NUM_CLASSES
from src.transforms import get_train_transform, get_eval_transform
from src.models import build_model
from src.engine import train_one_epoch, validate

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pv-root", required=True, help="Path to PV/color folder")
    parser.add_argument("--pv-split", required=True, help="Path to pv_split.csv")
    parser.add_argument("--class-mapping", required=True, help="Path to class_mapping.csv")
    parser.add_argument("--config", default=None, help="YAML config (default: S0 baseline)")
    args = parser.parse_args()

    seed_everything(SEED)

    cfg_path = args.config or str(Path(__file__).resolve().parent.parent / "configs" / "S0_baseline.yaml")
    cfg = load_yaml(cfg_path)
    transform_cfg = cfg.get("transform", {})

    pv_root = Path(args.pv_root)
    df = load_pv_split(args.pv_split)
    print(f"Loaded {len(df):,} PV images (24 mapped classes) from {args.pv_split}")

    # take 5% sample for smoke test
    sample_frac = 0.05
    df_sample = df.groupby("split", group_keys=False).apply(lambda g: g.sample(frac=sample_frac, random_state=SEED))
    print(f"Sampled {len(df_sample):,} images ({sample_frac*100:.0f}%) for smoke test")

    train_df = df_sample[df_sample["split"] == "train"]
    val_df   = df_sample[df_sample["split"] == "val"]

    # note: class mapping uses pd_class names in split, but pv_split has pv_class
    # pv_split has pv_class column; ImagePathDataset uses class_idx
    train_df = train_df.copy()
    val_df   = val_df.copy()
    train_df["class_idx"] = train_df["pv_class"].map(CLASS_TO_IDX).astype(int)
    val_df["class_idx"]   = val_df["pv_class"].map(CLASS_TO_IDX).astype(int)

    # image path: pv_root / pv_class / image_id
    train_ds = ImagePathDataset(train_df, img_root=pv_root, transform=get_train_transform(transform_cfg))
    val_ds   = ImagePathDataset(val_df,   img_root=pv_root, transform=get_eval_transform())

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(cfg["model"]["arch"], num_classes=NUM_CLASSES).to(DEVICE)
    print(f"Model: {cfg['model']['arch']} | params: {sum(p.numel() for p in model.parameters()):,}")

    import torch.nn as nn
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    gpu_log = GPUHourLogger()

    print("\n--- Running 1 epoch train + 1 epoch val ---")
    t_loss, t_f1 = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, use_amp=True)
    v_loss, v_f1, v_acc, y_true, y_pred, _ = validate(model, val_loader, criterion, DEVICE)

    print(f"\nTrain: loss={t_loss:.4f}  macro-F1={t_f1:.4f}")
    print(f"Val  : loss={v_loss:.4f}  macro-F1={v_f1:.4f}  acc={v_acc:.4f}")
    print(f"Time : {gpu_log.elapsed_minutes():.1f} min ({gpu_log.elapsed_hours():.3f} GPU-h)")

    if v_f1 > 0.0:
        print("\n✅ SMOKE TEST PASS — pipeline works. Ready for Stage A.")
    else:
        print("\n⚠️  SMOKE TEST WARNING — val macro-F1 = 0.0, check data loading.")


if __name__ == "__main__":
    main()
