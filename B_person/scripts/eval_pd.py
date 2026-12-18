#!/usr/bin/env python3
"""
scripts/eval_pd.py — đánh giá checkpoint trên PlantDoc. Dùng cho PD-test → CHỈ NGƯỜI A (PLAN §5 luật 5).

Tự nhận loại head:
  - checkpoint PV (Stage A/B, BN-adapt): head = lớp PV → zero-shot PV→PD qua class_list.PV_TO_PD,
    báo cáo 3 tập con all / mapped / exact (pd_eval.py)
  - checkpoint Stage D (finetune_pd.py lưu head="pd"): head 27 lớp PD → đánh giá trực tiếp

Mỗi checkpoint sinh trong --out-dir:
  {name}_{split}_pred.csv        image_id, y_true, y_pred, logit_* (cho bootstrap / McNemar / Grad-CAM)
  {name}_{split}_metrics.json    metric + per-class F1 + confusion matrix
và in sẵn MỘT dòng để chép vào test_unlock_log.md.

  python scripts/eval_pd.py --checkpoint ck1.pt ck2.pt --name S0_s0 S2_s0 --pd-root .../plantdoc \
     --manifest pd_test_manifest.csv --stage B --reason "RQ1/RQ2 confirmatory" --out-dir results/pd_test
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir
from src.datasets import load_pd_manifest, PDDataset, PD_CLASSES, MAPPING_VERSION
from src.transforms import get_eval_transform
from src.models import load_checkpoint
from src.pd_eval import pv_logits_to_pd_pred, subset_metrics, metrics, fmt

PD_TEST_SHA256 = "897f21bbdd70079365c2cdbf485f480527b1e262e2fe7ace7125c02b7d99d028"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def head_type(ckpt) -> str:
    obj = torch.load(ckpt, map_location="cpu")
    return obj.get("head", "pv") if isinstance(obj, dict) and "state_dict" in obj else "pv"


@torch.no_grad()
def predict(model, loader, device):
    lgs, ys = [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", enabled=(device == "cuda")):
            lgs.append(model(x.to(device)).float().cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(lgs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--name", nargs="+", help="tên ngắn cho từng checkpoint (mặc định: tên thư mục cha)")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--pd-root", required=True)
    ap.add_argument("--manifest", required=True, help="pd_test_manifest.csv hoặc pd_pool_split.csv")
    ap.add_argument("--split", default=None, help="PD-val / PD-fit nếu manifest là pd_pool_split.csv")
    ap.add_argument("--stage", default="", help="ghi vào dòng test_unlock_log (vd. B, D)")
    ap.add_argument("--reason", default="", help="lý do unlock (ghi log)")
    ap.add_argument("--allow-sha-mismatch", action="store_true")
    ap.add_argument("--out-dir", default="results/pd_eval")
    args = ap.parse_args()

    names = args.name or [Path(c).parent.name for c in args.checkpoint]
    if len(names) != len(args.checkpoint):
        raise SystemExit("--name phải cùng số lượng với --checkpoint")
    is_test = args.split is None
    if is_test:
        s = sha(args.manifest)
        if s != PD_TEST_SHA256:
            if not args.allow_sha_mismatch:
                raise SystemExit(f"SHA256 manifest {s[:12]}… ≠ PD-test đã đóng băng {PD_TEST_SHA256[:12]}… — dừng.")
            print(f"⚠ SHA256 manifest {s[:12]}… KHÔNG khớp bản đóng băng (bỏ qua do --allow-sha-mismatch — chỉ dùng để test).")
        else:
            print(f"PD-test manifest SHA256 khớp ({s[:12]}…). Mỗi checkpoint dưới đây = 1 lần unlock.")
    split_name = "pd_test" if is_test else args.split.lower().replace("-", "_")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_pd_manifest(args.manifest, args.split)
    ds = PDDataset(df, args.pd_root, get_eval_transform())
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    out = ensure_dir(args.out_dir)
    log_lines = []

    for ck, name in zip(args.checkpoint, names):
        ht = head_type(ck)
        model = load_checkpoint(args.arch, ck, device)
        lg, y = predict(model, loader, device)
        if ht == "pd":
            pred = lg.argmax(1)
            res = {"all": metrics(y, pred, labels=np.unique(y))}
            summary = f"all: F1={res['all']['macro_f1']:.4f} acc={res['all']['accuracy']:.4f}"
        else:
            pred = pv_logits_to_pd_pred(lg)
            res = subset_metrics(y, pred)
            summary = fmt(res)
        labels = list(range(len(PD_CLASSES)))
        res["per_class_f1"] = dict(zip(PD_CLASSES, f1_score(y, pred, labels=labels, average=None,
                                                            zero_division=0).round(4).tolist()))
        res["confusion_matrix"] = confusion_matrix(y, np.where(pred < 0, len(PD_CLASSES), pred),
                                                   labels=labels + [len(PD_CLASSES)]).tolist()
        res["confusion_labels"] = PD_CLASSES + ["<no PD class>"]
        res.update({"checkpoint": ck, "checkpoint_sha256": sha(ck), "head": ht, "split": split_name,
                    "mapping_version": MAPPING_VERSION, "n_images": int(len(y))})

        pred_df = pd.DataFrame({"image_id": ds.ids, "y_true": y, "y_pred": pred})
        pred_df = pd.concat([pred_df, pd.DataFrame(lg, columns=[f"logit_{i}" for i in range(lg.shape[1])])], axis=1)
        pred_df.to_csv(out / f"{name}_{split_name}_pred.csv", index=False)
        (out / f"{name}_{split_name}_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n[{name}] head={ht} · {summary}")
        if is_test:
            acc = res["exact" if ht == "pv" else "all"]["accuracy"]
            f1 = res["exact" if ht == "pv" else "all"]["macro_f1"]
            log_lines.append(f"| {dt.date.today():%d/%m/%Y} | {args.stage} | {name} (sha {res['checkpoint_sha256'][:8]}) "
                             f"| {args.reason} | A | {acc:.4f} (macro-F1 {f1:.4f}, "
                             f"{'exact subset' if ht == 'pv' else '27 lớp'}) |")

    if log_lines:
        print("\nChép vào test_unlock_log.md:")
        print("\n".join(log_lines))


if __name__ == "__main__":
    main()
