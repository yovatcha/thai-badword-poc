"""Tune a decision threshold from validation probabilities.

Classification used to cut at 0.5. For profanity detection the cost of a
false negative (missed swear) vs false positive (blocking a polite user)
is not equal, so we pick a threshold from a precision-recall sweep.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.evaluate import compute_metrics


def candidate_thresholds(y_true: Sequence[int], p_prof: Sequence[float]) -> np.ndarray:
    y_true = np.asarray(y_true)
    p_prof = np.asarray(p_prof, dtype=float)
    _, _, pr_thresholds = precision_recall_curve(y_true, p_prof)
    grid = np.linspace(0.30, 0.80, 51)
    pooled = np.unique(np.concatenate([grid, pr_thresholds, np.array([0.5])]))
    return pooled[(pooled >= 0.30) & (pooled <= 0.80)]


def tune_threshold(
    y_true: Sequence[int],
    p_prof: Sequence[float],
    fp_cost: float = 1.0,
    fn_cost: float = 1.5,
) -> Dict:
    """Minimize fp*fp_cost + fn*fn_cost; tie-break by F1 then closer to 0.5."""
    y_true = np.asarray(y_true)
    p_prof = np.asarray(p_prof, dtype=float)
    best: Dict | None = None
    for t in candidate_thresholds(y_true, p_prof):
        y_pred = (p_prof >= t).astype(int)
        metrics = compute_metrics(y_true, y_pred)
        cost = metrics["false_positive"] * fp_cost + metrics["false_negative"] * fn_cost
        record = {
            "threshold": float(t),
            "cost": float(cost),
            "fp_cost": float(fp_cost),
            "fn_cost": float(fn_cost),
            **metrics,
        }
        if best is None:
            best = record
            continue
        key = (-record["cost"], record["f1"], -abs(record["threshold"] - 0.5))
        best_key = (-best["cost"], best["f1"], -abs(best["threshold"] - 0.5))
        if key > best_key:
            best = record
    assert best is not None
    return best


def labels_from_proba(p_prof: Iterable[float], threshold: float) -> np.ndarray:
    return (np.asarray(p_prof, dtype=float) >= threshold).astype(int)


def needs_review(p_prof: float, decision_threshold: float, review_margin: float) -> bool:
    """Flag uncertain calls near the operating point."""
    return abs(float(p_prof) - float(decision_threshold)) < float(review_margin)
