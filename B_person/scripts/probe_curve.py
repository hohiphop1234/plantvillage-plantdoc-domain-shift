#!/usr/bin/env python3
"""
scripts/probe_curve.py — learning curve linear probe trên feature đã cache (CPU, PLAN §6)

8 budget lồng nhau × N resample × 3 seed. Một logistic regression (cùng hyperparameter) cho mọi
đường — chỉ đổi feature (CNN / BN-adapt / DINOv2 / CLIP), đúng yêu cầu so sánh công bằng ở PLAN §8.

Budget 0 (zero-label):
  - tag CNN có logits head PV → zero-shot PV→PD qua class_list.PV_TO_PD (tập "all")
  - DINOv2/CLIP không có head → NaN (không có điểm zero-shot; KHÔNG ghi 0.0 như bản cũ)

Input (từ extract_features.py): {features_dir}/pd_fit_{tag}_*.npy và {eval_split}_{tag}_*.npy
  --eval-split pd_val  : Người B (chọn biến thể, xem trước)
  --eval-split pd_test : Người A (số báo cáo chính) — ghi test_unlock_log.md

Output:
  --out-budget-csv   một dòng / (tag, budget, seed, resample): macro-F1, acc, balanced acc
  --budget-manifest  số ảnh / lớp thực tế của từng budget (caption trung thực, PLAN §6)
"""
from __future__ import annotations
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir
from src.budget import BUDGETS, nested_allocations
from src.datasets import PD_CLASSES, NUM_CLASSES
from src.pd_eval import metrics, zero_shot_pd


def load(feat_dir: Path, name: str):
    f = feat_dir / f"{name}_features.npy"
    if not f.exists():
        raise SystemExit(f"Thiếu {f} — chạy extract_features.py trước.")
    X = np.load(f).astype(np.float32)
    y = np.load(feat_dir / f"{name}_labels.npy")
    lp = feat_dir / f"{name}_logits.npy"
    lg = np.load(lp) if lp.exists() else None
    return X, y, lg


def fit_eval(Xtr, ytr, Xev, yev, seed, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(sc.transform(Xtr), ytr)
    return metrics(yev, clf.predict(sc.transform(Xev)), labels=np.unique(yev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", "--features", required=True)
    ap.add_argument("--tag", "--backbone", dest="tag", default="cnn", help="tag dùng khi extract (cnn, cnn_bn, dinov2, clip)")
    ap.add_argument("--eval-split", choices=["pd_val", "pd_test"], default="pd_val")
    ap.add_argument("--out-budget-csv", "--out", default="results/budget_curve.csv")
    ap.add_argument("--budget-manifest", default=None, help="mặc định: cạnh out-budget-csv")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--resamples", type=int, default=10)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    fd = Path(args.features_dir)
    Xfit, yfit, _ = load(fd, f"pd_fit_{args.tag}")
    Xev, yev, lgev = load(fd, f"{args.eval_split}_{args.tag}")
    print(f"PD-fit {Xfit.shape} · {args.eval_split} {Xev.shape} · tag={args.tag} · {len(np.unique(yfit))} lớp")

    zs = None
    if lgev is not None and lgev.shape[1] == NUM_CLASSES:
        zs = zero_shot_pd(lgev, yev)
        print(f"Budget 0 (zero-shot PV→PD): all F1={zs['all']['macro_f1']:.4f} · "
              f"mapped F1={zs['mapped']['macro_f1']:.4f} · exact F1={zs['exact']['macro_f1']:.4f}")
    else:
        print("Budget 0: không có head PV khớp class_list → NaN")

    rows, man = [], []
    t0 = time.perf_counter()
    for seed in seeds:
        for r in range(args.resamples):
            rng = np.random.RandomState(seed * 1000 + r)
            classes, idx, cnt = nested_allocations(yfit, BUDGETS, rng)
            prev = None
            for b in BUDGETS:
                ii = idx[b]
                if prev is not None:
                    assert np.isin(prev, ii).all(), "budget không lồng nhau"
                prev = ii
                b_real = len(ii)
                if b_real == 0:
                    res = zs["all"] if zs else {"macro_f1": np.nan, "accuracy": np.nan, "balanced_acc": np.nan}
                else:
                    res = fit_eval(Xfit[ii], yfit[ii], Xev, yev, seed, args.C)
                rows.append({"tag": args.tag, "path": "linear_probe", "eval_split": args.eval_split,
                             "budget": "all" if b < 0 else b, "n_labels": b_real,
                             "per_class_min": int(cnt[b].min()), "per_class_max": int(cnt[b].max()),
                             "seed": seed, "resample": r, "macro_f1": res["macro_f1"],
                             "accuracy": res["accuracy"], "balanced_acc": res["balanced_acc"]})
                if seed == seeds[0] and r == 0:
                    for c, k in zip(classes, cnt[b]):
                        man.append({"budget": "all" if b < 0 else b, "pd_label": int(c),
                                    "pd_class": PD_CLASSES[int(c)], "n_images": int(k)})
        print(f"  seed {seed} xong ({time.perf_counter() - t0:.0f}s)")

    out = Path(args.out_budget_csv)
    ensure_dir(out.parent)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    mpath = Path(args.budget_manifest) if args.budget_manifest else out.with_name(f"budget_manifest_{args.tag}.csv")
    pd.DataFrame(man).to_csv(mpath, index=False)
    print(f"\n{len(df)} dòng -> {out}\nBudget manifest -> {mpath}")
    s = df.groupby("budget", sort=False)["macro_f1"].agg(["mean", "std", "count"])
    print("\nmacro-F1 theo budget:\n" + s.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
