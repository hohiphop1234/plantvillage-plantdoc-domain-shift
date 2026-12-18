#!/usr/bin/env python3
"""
scripts/train_source.py — 1 config × 1 seed → checkpoint + results.csv + predictions parquet
PLAN_v4 §8: AdamW lr 3e-4 (head 1e-3), cosine, AMP, early stopping patience 5 on PV-val macro-F1
Stage A/B: eval on PV-val only (never PD-test — only A touches PD-test)

Usage:
  python scripts/train_source.py --config configs/S0_baseline.yaml --seed 0 \
    --pv-root /kaggle/input/plantvillage-dataset/color \
    --split-csv /kaggle/input/pv-split-v2/pv_split.csv
"""
from __future__ import annotations
import argparse, csv, json, hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import seed_everything, load_yaml, config_hash, ensure_dir, macro_f1_from_preds, accuracy_from_preds
from src.datasets import load_pv_split, ImagePathDataset, CLASS_TO_IDX, NUM_CLASSES, MAPPING_VERSION
from src.transforms import get_train_transform, get_eval_transform
from src.models import build_model
from src.engine import train_loop, validate


def save_predictions(y_true, y_pred, logits, ids, save_path: Path):
    try:
        df = pd.DataFrame({"image_id": ids, "y_true": y_true, "y_pred": y_pred})
        # flatten logits to columns
        log_df = pd.DataFrame(logits, columns=[f"logit_{i}" for i in range(logits.shape[1])] if logits.size else {})
        df = pd.concat([df, log_df], axis=1)
        df.to_parquet(save_path, index=False)
    except Exception as e:
        # fallback CSV
        pd.DataFrame({"image_id": ids, "y_true": y_true, "y_pred": y_pred}).to_csv(
            save_path.with_suffix(".csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pv-root", type=str, default=None, help="Override data.pv_root from YAML")
    parser.add_argument("--split-csv", "--pv-split", type=str, default=None, help="Override data.pv_split_csv")
    parser.add_argument("--out-dir", "--out", type=str, default=None, help="Base output dir (default: .)")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.pv_root is not None:
        cfg["data"]["pv_root"] = args.pv_root
    if args.split_csv is not None:
        cfg["data"]["pv_split_csv"] = args.split_csv

    seed = args.seed
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True if torch.cuda.is_available() else False

    # v4.3: mapping version + SHA của split nằm trong hash → run trên mapping khác không bao giờ trùng tên
    split_path = Path(cfg["data"]["pv_split_csv"])
    cfg["data"]["mapping_version"] = MAPPING_VERSION
    cfg["data"]["pv_split_sha256"] = (hashlib.sha256(split_path.read_bytes()).hexdigest()
                                      if split_path.exists() else "missing")
    cfg["model"]["num_classes"] = NUM_CLASSES
    cfg_hash = config_hash(cfg)
    exp_name = cfg["experiment"]["name"]
    tag = f"{exp_name}_seed{seed}_{cfg_hash}"
    print(f"=== {tag} | device={device} ===")

    data_cfg = cfg["data"]
    pv_root = Path(data_cfg["pv_root"])
    split_csv = Path(data_cfg["pv_split_csv"])

    if not split_csv.exists():
        # fallback: look in ../notebooks/
        alt = Path(__file__).resolve().parent.parent.parent / "notebooks" / "pv_split.csv"
        if alt.exists():
            split_csv = alt
            print(f"Fallback split_csv -> {split_csv}")

    df = load_pv_split(str(split_csv))
    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()
    print(f"PV {NUM_CLASSES} classes (mapping {MAPPING_VERSION}) | train={len(train_df):,} | val={len(val_df):,}")

    transform_cfg = cfg.get("transform", {})
    train_ds = ImagePathDataset(train_df, img_root=pv_root, transform=get_train_transform(transform_cfg))
    val_ds   = ImagePathDataset(val_df,   img_root=pv_root, transform=get_eval_transform())

    bs = cfg["training"]["batch_size"]
    nw = data_cfg.get("num_workers", 4)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    model = build_model(cfg["model"]["arch"], num_classes=NUM_CLASSES,
                        pretrained=cfg["model"].get("pretrained", "IMAGENET1K_V1")).to(device)
    if cfg["training"].get("channels_last") and torch.cuda.is_available():
        model = model.to(memory_format=torch.channels_last)

    out_cfg = cfg.get("output", {})
    base_out = Path(args.out_dir or ".")
    ckpt_dir = ensure_dir(base_out / "checkpoints" / tag)

    summary = train_loop(model, train_loader, val_loader, cfg, ckpt_dir, device=device)

    # reload best checkpoint + save predictions
    best_path = ckpt_dir / "best.pt"
    val_acc = 0.0
    if best_path.exists():
        state = torch.load(best_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        _, best_v_f1, val_acc, y_true, y_pred, logits = validate(model, val_loader, nn.CrossEntropyLoss(), device)
        print(f"Best on val: macro-F1={best_v_f1:.4f}  acc={val_acc:.4f}")
        pred_dir = ensure_dir(base_out / "predictions")
        pred_path = pred_dir / f"{cfg_hash}_seed{seed}_pv_val.parquet"
        ids = val_df["image_id"].tolist()
        save_predictions(y_true, y_pred, logits, ids, pred_path)
        print(f"Predictions -> {pred_path}")

    # append results.csv
    results_csv = base_out / "results.csv"
    row = {
        "config_hash": cfg_hash,
        "experiment": exp_name,
        "seed": seed,
        "arch": cfg["model"]["arch"],
        "strategy": cfg["transform"]["strategy"],
        "mapping_version": MAPPING_VERSION,
        "num_classes": NUM_CLASSES,
        "best_val_macro_f1": round(summary["best_val_macro_f1"], 4),
        "best_val_acc": round(val_acc, 4),
        "epochs_run": summary["epochs_run"],
        "gpu_hours": round(summary["gpu_hours"], 4),
        "checkpoint": str(best_path),
    }
    hdr = not results_csv.exists()
    with open(results_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if hdr: w.writeheader()
        w.writerow(row)
    print(f"Appended -> {results_csv}")
    print(f"Done: {tag}  best_val_macro_f1={summary['best_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
