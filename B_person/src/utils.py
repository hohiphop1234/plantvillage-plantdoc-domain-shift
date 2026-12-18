"""
src/utils.py — shared utilities for B_person
- seed_everything, config hash, GPU-h logger, metrics, helpers
"""
from __future__ import annotations
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np


def seed_everything(seed: int) -> None:
    """Set all RNGs. Call at the start of every run."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # deterministic=True is slower; keep False by default on Kaggle P100/T4
        # caller can override via torch.backends.cudnn.deterministic = True if needed
    except ImportError:
        pass


def config_hash(config: Dict[str, Any]) -> str:
    """Stable hash of a config dict (sorted keys, json dump). 8 hex chars."""
    s = json.dumps(config, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def yaml_hash(yaml_path) -> str:
    """Hash of a YAML file on disk (raw bytes)."""
    data = Path(yaml_path).read_bytes()
    return hashlib.sha1(data).hexdigest()[:8]


class GPUHourLogger:
    """Wall-clock timer. Log GPU-hours per run for cost table (PLAN §8)."""
    def __init__(self):
        self.t0 = time.perf_counter()
    def elapsed_hours(self) -> float:
        return (time.perf_counter() - self.t0) / 3600.0
    def elapsed_minutes(self) -> float:
        return (time.perf_counter() - self.t0) / 60.0


def macro_f1_from_preds(y_true, y_pred, n_classes=None) -> float:
    try:
        from sklearn.metrics import f1_score
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except ImportError:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if n_classes is None:
            n_classes = int(max(y_true.max(), y_pred.max()) + 1)
        f1s = []
        for c in range(n_classes):
            tp = int(((y_pred == c) & (y_true == c)).sum())
            fp = int(((y_pred == c) & (y_true != c)).sum())
            fn = int(((y_pred != c) & (y_true == c)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
        return float(np.mean(f1s))


def accuracy_from_preds(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def balanced_accuracy_from_preds(y_true, y_pred) -> float:
    try:
        from sklearn.metrics import balanced_accuracy_score
        return float(balanced_accuracy_score(y_true, y_pred))
    except ImportError:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        classes = np.unique(y_true)
        recalls = []
        for c in classes:
            mask = y_true == c
            recalls.append(float((y_pred[mask] == c).mean()) if mask.sum() else 0.0)
        return float(np.mean(recalls)) if recalls else 0.0


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
