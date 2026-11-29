"""Evaluation metrics.

Two flavours of micro/macro-F1 are reported, because they differ a lot on this dataset:

* strict:  F1 over the 8 unfair categories only. A fair sentence predicted as fair contributes
           nothing. This is what "how good is the unfair-clause detector" really means.
* lexglue: the LexGLUE convention, which appends a 9th "none" label (1 when a sentence has no
           unfair label) before computing F1. Since ~90% of sentences are fair, the "none"
           class inflates micro-F1. Published numbers (e.g. RoBERTa 95.8 micro-F1) use this.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def add_none(Y: np.ndarray) -> np.ndarray:
    none = (Y.sum(1) == 0).astype(int)[:, None]
    return np.hstack([Y, none])


def all_metrics(Y: np.ndarray, P: np.ndarray) -> dict:
    Y, P = np.asarray(Y), np.asarray(P)
    yb, pb = (Y.sum(1) > 0).astype(int), (P.sum(1) > 0).astype(int)
    kw = dict(zero_division=0)
    return {
        "exact_match_acc": float((Y == P).all(1).mean()),
        "strict_micro_f1": float(f1_score(Y, P, average="micro", **kw)),
        "strict_macro_f1": float(f1_score(Y, P, average="macro", **kw)),
        "lexglue_micro_f1": float(f1_score(add_none(Y), add_none(P), average="micro", **kw)),
        "lexglue_macro_f1": float(f1_score(add_none(Y), add_none(P), average="macro", **kw)),
        "binary_f1": float(f1_score(yb, pb, **kw)),
        "binary_precision": float(precision_score(yb, pb, **kw)),
        "binary_recall": float(recall_score(yb, pb, **kw)),
        "per_label_f1": f1_score(Y, P, average=None, **kw).tolist(),
        "per_label_support": Y.sum(0).tolist(),
    }


def bootstrap_ci(Y, P, metric="binary_f1", n=1000, seed=0, alpha=0.05) -> tuple[float, float]:
    """Percentile bootstrap CI over sentences."""
    rng = np.random.default_rng(seed)
    Y, P = np.asarray(Y), np.asarray(P)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(Y), len(Y))
        vals.append(all_metrics(Y[idx], P[idx])[metric])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def tune_thresholds(Y_dev: np.ndarray, probs_dev: np.ndarray, grid=None) -> np.ndarray:
    """Per-label threshold maximising dev F1 for that label (falls back to 0.5 if no positives)."""
    grid = np.arange(0.05, 0.96, 0.05) if grid is None else grid
    th = np.full(Y_dev.shape[1], 0.5)
    for j in range(Y_dev.shape[1]):
        if Y_dev[:, j].sum() == 0:
            continue
        scores = [f1_score(Y_dev[:, j], probs_dev[:, j] >= t, zero_division=0) for t in grid]
        th[j] = grid[int(np.argmax(scores))]
    return th


def ece(Y: np.ndarray, probs: np.ndarray, bins=10) -> float:
    """Expected calibration error over all (sentence, label) binary decisions."""
    y, p = Y.ravel(), probs.ravel()
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)
