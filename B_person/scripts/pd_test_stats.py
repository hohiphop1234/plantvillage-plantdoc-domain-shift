#!/usr/bin/env python3
"""
scripts/pd_test_stats.py — thống kê RQ1 / RQ2 từ prediction PD-test đã lưu (zero GPU, PLAN §7, §9)

Input: thư mục output của eval_pd.py, file đặt tên "{experiment}_s{seed}_pd_test_pred.csv"
       (+ results.csv của Stage B để lấy PV-val macro-F1).

RQ1 — domain gap: PV-val macro-F1 vs PD-test macro-F1 (all / exact) từng experiment,
      mean ± std trên seed + 95% bootstrap CI (2,000 lần, resample ảnh chung cho mọi seed).
RQ2 — mỗi experiment so với baseline, ghép cặp theo seed trên CÙNG ảnh PD-test:
      Δ macro-F1 từng seed, Δ trung bình + 95% paired-bootstrap CI, McNemar (exact binomial) từng seed.
      Luật precommit (analysis_plan §1): "consistent" ⇔ CI của Δ trung bình không chứa 0
      VÀ dấu Δ giống nhau ở mọi seed. Không đạt → "no consistent improvement observed".

Chỉ dùng prediction head PV (zero-shot). Lớp PD không có lớp PV → dự đoán -1, luôn sai.
"""
from __future__ import annotations
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.datasets import PD_EXACT_IDX, NUM_PD_CLASSES

K = NUM_PD_CLASSES + 1          # thêm 1 ô cho dự đoán -1 ("không có lớp PD")
NAME_RE = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)_pd_test_pred\.csv$")


def macro_f1_counts(y, p, w, labels):
    """macro-F1 với trọng số mẫu w (số lần ảnh được bốc trong bootstrap)."""
    p = np.where(p < 0, K - 1, p)
    tp = np.bincount(y[y == p], weights=w[y == p], minlength=K)
    pc = np.bincount(p, weights=w, minlength=K)
    tc = np.bincount(y, weights=w, minlength=K)
    tp, pc, tc = tp[labels], pc[labels], tc[labels]
    denom = pc + tc
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return float(f1.mean())


def mcnemar_p(correct_a, correct_b):
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), b, c


def load_preds(pred_dir: Path):
    runs = {}
    for f in sorted(pred_dir.glob("*_pd_test_pred.csv")):
        m = NAME_RE.match(f.name)
        if not m:
            continue
        df = pd.read_csv(f, usecols=["image_id", "y_true", "y_pred"])
        runs.setdefault(m["exp"], {})[int(m["seed"])] = df
    if not runs:
        raise SystemExit(f"Không có file *_s<seed>_pd_test_pred.csv trong {pred_dir}")
    ref = next(iter(next(iter(runs.values())).values()))
    for exp, d in runs.items():
        for s, df in d.items():
            if not df["image_id"].equals(ref["image_id"]) or not df["y_true"].equals(ref["y_true"]):
                raise SystemExit(f"{exp} seed {s}: thứ tự ảnh / nhãn PD-test khác các run khác → không ghép cặp được")
    return runs, ref["y_true"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--results-csv", help="results.csv Stage B (PV-val macro-F1)")
    ap.add_argument("--baseline", default="S0_baseline")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    pred_dir = Path(a.pred_dir)
    out = Path(a.out_dir or pred_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, y = load_preds(pred_dir)
    n = len(y)
    subsets = {"all": np.arange(n), "exact": np.flatnonzero(np.isin(y, PD_EXACT_IDX))}
    labels = {k: np.unique(y[ix]) for k, ix in subsets.items()}
    rng = np.random.RandomState(a.seed)
    boots = {k: [rng.randint(0, len(ix), len(ix)) for _ in range(a.n_boot)] for k, ix in subsets.items()}
    print(f"PD-test: {n} ảnh · exact subset {len(subsets['exact'])} ảnh ({len(labels['exact'])} lớp) · "
          f"{a.n_boot} bootstrap · experiments: { {e: sorted(d) for e, d in runs.items()} }")

    def f1_of(df, sub, w=None):
        ix = subsets[sub]
        yy, pp = y[ix], df["y_pred"].to_numpy()[ix]
        return macro_f1_counts(yy, pp, np.ones(len(ix)) if w is None else w, labels[sub])

    def boot_weights(sub, b):
        return np.bincount(boots[sub][b], minlength=len(subsets[sub])).astype(float)

    pv = {}
    if a.results_csv:
        r = pd.read_csv(a.results_csv)
        for exp, g in r.groupby("experiment"):
            pv[exp] = (g["best_val_macro_f1"].mean(), g["best_val_macro_f1"].std(ddof=1) if len(g) > 1 else np.nan)

    # ── RQ1 ──
    rows = []
    for exp, d in runs.items():
        row = {"experiment": exp, "n_seeds": len(d),
               "pv_val_f1_mean": pv.get(exp, (np.nan,))[0], "pv_val_f1_std": pv.get(exp, (np.nan, np.nan))[1]}
        for sub in subsets:
            vals = [f1_of(df, sub) for df in d.values()]
            bs = [np.mean([f1_of(df, sub, boot_weights(sub, b)) for df in d.values()]) for b in range(a.n_boot)]
            row[f"pd_test_f1_{sub}_mean"] = float(np.mean(vals))
            row[f"pd_test_f1_{sub}_std_seed"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            row[f"pd_test_f1_{sub}_ci_lo"], row[f"pd_test_f1_{sub}_ci_hi"] = np.percentile(bs, [2.5, 97.5]).tolist()
        row["gap_exact"] = row["pv_val_f1_mean"] - row["pd_test_f1_exact_mean"]
        rows.append(row)
    rq1 = pd.DataFrame(rows)
    rq1.to_csv(out / "rq1_domain_gap.csv", index=False)
    print("\nRQ1 — domain gap (macro-F1):")
    for r_ in rows:
        print(f"  {r_['experiment']:<16} PV-val {r_['pv_val_f1_mean']:.4f} → PD-test exact "
              f"{r_['pd_test_f1_exact_mean']:.4f} [{r_['pd_test_f1_exact_ci_lo']:.4f}, {r_['pd_test_f1_exact_ci_hi']:.4f}]"
              f" · all {r_['pd_test_f1_all_mean']:.4f}")

    # ── RQ2 ──
    if a.baseline not in runs:
        print(f"\n(không có baseline {a.baseline!r} → bỏ qua RQ2)")
        return
    base = runs[a.baseline]
    cmp_rows = []
    for exp, d in runs.items():
        if exp == a.baseline:
            continue
        seeds = sorted(set(d) & set(base))
        if not seeds:
            continue
        for sub in subsets:
            ix = subsets[sub]
            deltas, mcn = [], []
            for s in seeds:
                deltas.append(f1_of(d[s], sub) - f1_of(base[s], sub))
                ca = d[s]["y_pred"].to_numpy()[ix] == y[ix]
                cb = base[s]["y_pred"].to_numpy()[ix] == y[ix]
                mcn.append(mcnemar_p(ca, cb))
            bs = [np.mean([f1_of(d[s], sub, boot_weights(sub, b)) - f1_of(base[s], sub, boot_weights(sub, b))
                           for s in seeds]) for b in range(a.n_boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            same_sign = all(x > 0 for x in deltas) or all(x < 0 for x in deltas)
            if len(seeds) < 3:
                # luật precommit cần ≥ 3 seed; 1–2 seed (vd BN-adapt chỉ trên checkpoint tốt nhất) → chỉ mô tả
                verdict = f"descriptive only ({len(seeds)} seed — luật consistent không áp dụng)"
            elif (lo > 0 or hi < 0) and same_sign:
                verdict = "consistent improvement" if np.mean(deltas) > 0 else "consistent degradation"
            else:
                verdict = "no consistent improvement observed"
            cmp_rows.append({"experiment": exp, "vs": a.baseline, "subset": sub, "seeds": " ".join(map(str, seeds)),
                             "delta_per_seed": " ".join(f"{x:+.4f}" for x in deltas),
                             "delta_mean": float(np.mean(deltas)), "ci_lo": float(lo), "ci_hi": float(hi),
                             "mcnemar_p_per_seed": " ".join(f"{p:.3g}" for p, _, _ in mcn),
                             "same_sign_all_seeds": same_sign, "verdict": verdict})
    rq2 = pd.DataFrame(cmp_rows)
    rq2.to_csv(out / "rq2_comparisons.csv", index=False)
    print(f"\nRQ2 — so với {a.baseline} (paired theo seed, cùng ảnh PD-test):")
    for r_ in cmp_rows:
        print(f"  {r_['experiment']:<16} [{r_['subset']:<5}] Δ={r_['delta_mean']:+.4f} CI [{r_['ci_lo']:+.4f}, {r_['ci_hi']:+.4f}]"
              f" · Δ/seed {r_['delta_per_seed']} · McNemar p {r_['mcnemar_p_per_seed']} → {r_['verdict']}")
    print(f"\n-> {out / 'rq1_domain_gap.csv'}\n-> {out / 'rq2_comparisons.csv'}")


if __name__ == "__main__":
    main()
