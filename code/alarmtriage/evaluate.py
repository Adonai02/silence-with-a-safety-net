"""Metrics: PhysioNet/CinC 2015 Challenge Score, AUC, TPR/TNR/PPV, threshold search, bootstrap.

Convention: positive class = TRUE alarm (the alarm should be kept / sound).
A prediction of 1 means "keep the alarm"; 0 means "suppress".
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(y: np.ndarray, keep: np.ndarray) -> tuple[int, int, int, int]:
    y = np.asarray(y).astype(bool)
    keep = np.asarray(keep).astype(bool)
    tp = int(np.sum(y & keep))
    tn = int(np.sum(~y & ~keep))
    fp = int(np.sum(~y & keep))
    fn = int(np.sum(y & ~keep))
    return tp, tn, fp, fn


def challenge_score(y: np.ndarray, keep: np.ndarray) -> float:
    """100 * (TP + TN) / (TP + TN + FP + 5 FN)  (Clifford et al. 2015)."""
    tp, tn, fp, fn = confusion(y, keep)
    denom = tp + tn + fp + 5 * fn
    return 100.0 * (tp + tn) / denom if denom else float("nan")


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def metrics_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    keep = np.asarray(p) >= t
    tp, tn, fp, fn = confusion(y, keep)
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {
        "auc": safe_auc(y, p),
        "score": challenge_score(y, keep),
        "tpr": tpr,
        "tnr": tnr,
        "ppv": ppv,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "threshold": float(t),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximizing Challenge Score; candidates = midpoints between sorted unique scores."""
    p = np.asarray(p, dtype=float)
    u = np.unique(p)
    cands = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-9]]) if len(u) > 1 else u
    best_t, best_s = 0.5, -1.0
    for t in cands:
        s = challenge_score(y, p >= t)
        if s > best_s:
            best_s, best_t = s, float(t)
    return best_t


def bootstrap_ci(y: np.ndarray, p: np.ndarray, fn, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate + percentile bootstrap CI for metric fn(y, p)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    point = fn(y, p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], p[idx])
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)
