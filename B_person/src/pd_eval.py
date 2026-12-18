"""
src/pd_eval.py — metric trên label space PlantDoc (27 lớp), dùng chung cho
bn_adapt.py, probe_curve.py (budget 0), eval_pd.py.

Zero-shot PV→PD: argmax logits của head PV → đổi sang lớp PD qua PV_TO_PD (class_list.py).
Lớp PV không có tương ứng PD (PV_TO_PD=None) → dự đoán -1, luôn tính là sai.

Báo cáo 3 tập con (PLAN §4: kết quả chính trên exact subset, approximate để phụ lục):
  all     : toàn bộ ảnh PD của split (ảnh thuộc lớp PD không có lớp PV nào → không thể đúng)
  mapped  : chỉ ảnh thuộc lớp PD có ít nhất một lớp PV ghép vào
  exact   : chỉ ảnh thuộc lớp PD trong exact subset
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from .datasets import PV_IDX_TO_PD_IDX, PD_EXACT_IDX, NUM_PD_CLASSES, NUM_CLASSES


def pv_logits_to_pd_pred(logits: np.ndarray) -> np.ndarray:
    if logits.shape[1] != NUM_CLASSES:
        raise ValueError(f"logits có {logits.shape[1]} cột ≠ {NUM_CLASSES} lớp PV của class_list "
                         "(checkpoint và class_list khác phiên bản mapping?)")
    return PV_IDX_TO_PD_IDX[logits.argmax(1)]


def metrics(y_true: np.ndarray, y_pred: np.ndarray, labels=None) -> dict:
    if len(y_true) == 0:
        return {"n": 0, "macro_f1": float("nan"), "accuracy": float("nan"), "balanced_acc": float("nan")}
    if labels is None:
        labels = np.unique(y_true)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


def subset_metrics(y_true_pd: np.ndarray, y_pred_pd: np.ndarray) -> dict:
    """Macro-F1 tính trên các lớp PD CÓ MẶT trong y_true của từng tập con."""
    mapped_pd = sorted({int(i) for i in PV_IDX_TO_PD_IDX if i >= 0})
    out = {"all": metrics(y_true_pd, y_pred_pd)}
    m = np.isin(y_true_pd, mapped_pd)
    out["mapped"] = metrics(y_true_pd[m], y_pred_pd[m])
    e = np.isin(y_true_pd, PD_EXACT_IDX)
    out["exact"] = metrics(y_true_pd[e], y_pred_pd[e])
    out["n_pd_classes_mapped"] = len(mapped_pd)
    out["n_pd_classes_exact"] = len(PD_EXACT_IDX)
    out["n_pd_classes_total"] = NUM_PD_CLASSES
    return out


def zero_shot_pd(logits_pv: np.ndarray, y_true_pd: np.ndarray) -> dict:
    return subset_metrics(np.asarray(y_true_pd), pv_logits_to_pd_pred(np.asarray(logits_pv)))


def fmt(res: dict) -> str:
    return " | ".join(
        f"{k}: F1={res[k]['macro_f1']:.4f} acc={res[k]['accuracy']:.4f} (n={res[k]['n']})"
        for k in ("all", "mapped", "exact")
    )
