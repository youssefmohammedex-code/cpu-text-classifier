"""Scores shared by every model, so the numbers in the README are computed the same way."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from textclf.data import LABELS


def confusion(y_true: Sequence[int], y_pred: Sequence[int], n: int = len(LABELS)) -> np.ndarray:
    """Rows are the true topic, columns the predicted one."""
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        m[t, p] += 1
    return m


def scores(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Accuracy, macro-F1 and per-topic F1. F1 is 0 for a topic that is never predicted and never true."""
    m = confusion(y_true, y_pred)
    tp = np.diag(m).astype(float)
    precision = np.divide(tp, m.sum(axis=0), out=np.zeros_like(tp), where=m.sum(axis=0) > 0)
    recall = np.divide(tp, m.sum(axis=1), out=np.zeros_like(tp), where=m.sum(axis=1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "n": int(m.sum()),
        "accuracy": float(tp.sum() / m.sum()) if m.sum() else 0.0,
        "macro_f1": float(f1.mean()),
        "f1": {label: round(float(v), 4) for label, v in zip(LABELS, f1, strict=True)},
        "confusion": m.tolist(),
    }
