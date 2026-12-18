#!/usr/bin/env python3
"""
scripts/extract_features.py — forward MỘT LẦN, cache feature cho learning curve (PLAN §6, Stage E/E+)

Mỗi split sinh 4 file trong --out, tiền tố "{split}_{tag}":
  _features.npy  float16, penultimate (CNN) hoặc embedding (DINOv2/CLIP)
  _logits.npy    float32, logits head PV (chỉ CNN) — dùng cho điểm zero-shot (budget 0)
  _labels.npy    int64, PD: pd_label (0..26) · PV: class_idx
  _meta.csv      image_id, lớp, pd_label, pv_label — thứ tự khớp từng dòng .npy
Cộng một file {tag}_extract_info.json (checkpoint, mapping version, số ảnh mỗi split).

split ∈ pv_val, pv_test, pd_val, pd_fit, pd_test.
  - pd_val / pd_fit lấy từ --pd-pool (pd_pool_split.csv)
  - pd_test CHỈ khi truyền --pd-test (pd_test_manifest.csv) — CHỈ NGƯỜI A (PLAN §5 luật 5)

Ví dụ (Người B):
  python scripts/extract_features.py --backbone cnn --checkpoint best.pt --tag cnn \
     --pv-root .../color --pv-split pv_split.csv \
     --pd-root .../plantdoc --pd-pool pd_pool_split.csv --out features/
  python scripts/extract_features.py --backbone dinov2 --tag dinov2 \
     --pd-root .../plantdoc --pd-pool pd_pool_split.csv --out features/
Người A thêm: --pd-test pd_test_manifest.csv --skip-pv
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir
from src.datasets import (load_pv_split, load_pd_manifest, ImagePathDataset, PDDataset,
                          NUM_CLASSES, MAPPING_VERSION, CLASS_TO_IDX)
from src.transforms import get_eval_transform, get_dinov2_eval_transform, get_clip_eval_transform
from src.models import DINOv2Extractor, CLIPExtractor, load_checkpoint, penultimate_and_logits, last_linear


@torch.no_grad()
def run(loader, device, model=None, extractor=None):
    feats, logits, labels, ids = [], [], [], []
    use_amp = device == "cuda"
    for imgs, y, iid in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=use_amp):
            if model is not None:
                f, lg = penultimate_and_logits(model, imgs)
                logits.append(lg.float().cpu().numpy())
            else:
                f = extractor(imgs)
        feats.append(f.float().cpu().numpy().astype(np.float16))
        labels.append(np.asarray(y, dtype=np.int64))
        ids.extend(list(iid))
    return (np.concatenate(feats), np.concatenate(logits) if logits else None,
            np.concatenate(labels), ids)


def save_split(out: Path, name: str, feats, logits, labels, meta: pd.DataFrame):
    assert len(feats) == len(labels) == len(meta), "số dòng feature / label / meta lệch nhau"
    if not np.isfinite(feats.astype(np.float32)).all():
        raise ValueError(f"{name}: feature có NaN/Inf")
    np.save(out / f"{name}_features.npy", feats)
    np.save(out / f"{name}_labels.npy", labels)
    if logits is not None:
        np.save(out / f"{name}_logits.npy", logits.astype(np.float32))
    meta.to_csv(out / f"{name}_meta.csv", index=False)
    print(f"  Saved {name}: features {feats.shape}" + (f" · logits {logits.shape}" if logits is not None else ""))


def file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["cnn", "dinov2", "clip"], default="cnn")
    ap.add_argument("--checkpoint", help="CNN checkpoint .pt (bắt buộc khi backbone=cnn)")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--tag", default=None, help="hậu tố tên file, mặc định = backbone (vd. cnn_bn cho BN-adapt)")
    ap.add_argument("--pv-root")
    ap.add_argument("--pv-split", "--split-csv")
    ap.add_argument("--pv-splits", nargs="+", default=["val"], help="split PV cần extract (val/test)")
    ap.add_argument("--skip-pv", action="store_true", help="không extract PV")
    ap.add_argument("--pd-root", help="thư mục PlantDoc classification")
    ap.add_argument("--pd-pool", help="pd_pool_split.csv → pd_val, pd_fit")
    ap.add_argument("--pd-test", help="pd_test_manifest.csv → pd_test (CHỈ NGƯỜI A)")
    ap.add_argument("--out", "--out-dir", default="features")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = args.tag or args.backbone
    out = ensure_dir(args.out)
    t0 = time.perf_counter()
    print(f"Extract {args.backbone.upper()} (tag={tag}) -> {out} | device={device} | mapping={MAPPING_VERSION}")

    model = extractor = None
    if args.backbone == "cnn":
        if not args.checkpoint:
            raise SystemExit("--checkpoint bắt buộc khi --backbone cnn")
        model = load_checkpoint(args.arch, args.checkpoint, device)
        n_out = last_linear(model).out_features
        tfm = get_eval_transform()
        if n_out != NUM_CLASSES:
            print(f"  Lưu ý: head có {n_out} output ≠ {NUM_CLASSES} lớp PV của class_list "
                  "→ logits không dùng được cho zero-shot PV→PD.")
    elif args.backbone == "dinov2":
        extractor = DINOv2Extractor(device=device)
        tfm = get_dinov2_eval_transform()
    else:
        extractor = CLIPExtractor(device=device)
        tfm = get_clip_eval_transform()

    def loader(ds):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=(device == "cuda"))

    info = {"backbone": args.backbone, "tag": tag, "arch": args.arch if model is not None else None,
            "checkpoint": args.checkpoint, "mapping_version": MAPPING_VERSION, "splits": {}}
    if args.checkpoint:
        info["checkpoint_sha256"] = file_sha(args.checkpoint)

    # ── PV ──
    if not args.skip_pv and args.pv_split:
        if not args.pv_root:
            raise SystemExit("--pv-root bắt buộc khi extract PV")
        df_all = load_pv_split(args.pv_split)
        for sp in args.pv_splits:
            df = df_all[df_all["split"] == sp].reset_index(drop=True)
            if len(df) == 0:
                raise SystemExit(f"pv_split không có split {sp!r}")
            print(f"\nPV-{sp}: {len(df):,} ảnh")
            ds = ImagePathDataset(df, args.pv_root, tfm, target_col="class_idx", return_id=True)
            f, lg, y, ids = run(loader(ds), device, model, extractor)
            meta = pd.DataFrame({"image_id": ids, "pv_class": df["pv_class"], "pv_label": y})
            save_split(out, f"pv_{sp}_{tag}", f, lg, y, meta)
            info["splits"][f"pv_{sp}"] = len(df)

    # ── PD ──
    pd_jobs = []
    if args.pd_pool:
        pd_jobs += [("pd_val", args.pd_pool, "PD-val"), ("pd_fit", args.pd_pool, "PD-fit")]
    if args.pd_test:
        pd_jobs.append(("pd_test", args.pd_test, None))
    if pd_jobs and not args.pd_root:
        raise SystemExit("--pd-root bắt buộc khi extract PD")
    for name, manifest, split in pd_jobs:
        df = load_pd_manifest(manifest, split)
        print(f"\n{name}: {len(df):,} ảnh · {df['pd_class'].nunique()} lớp")
        ds = PDDataset(df, args.pd_root, tfm, label_col="pd_label")
        f, lg, y, ids = run(loader(ds), device, model, extractor)
        assert ids == df["image_id"].astype(str).tolist()
        meta = df[["image_id", "pd_class", "pd_label", "pv_label"]].copy()
        save_split(out, f"{name}_{tag}", f, lg, y, meta)
        info["splits"][name] = len(df)

    if not info["splits"]:
        raise SystemExit("Không có split nào được extract — kiểm tra tham số.")
    info["seconds"] = round(time.perf_counter() - t0, 1)
    (out / f"{tag}_extract_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\nDone in {info['seconds']}s · {info['splits']}")


if __name__ == "__main__":
    main()
