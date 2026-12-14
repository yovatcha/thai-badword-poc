import numpy as np

from src.threshold import needs_review, tune_threshold


def test_tune_prefers_catching_profanity_when_fn_costs_more():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # One profane example sits at 0.4 — only caught if threshold is lower.
    p = np.array([0.05, 0.10, 0.12, 0.20, 0.40, 0.85, 0.90, 0.95])
    high_fn = tune_threshold(y, p, fp_cost=1.0, fn_cost=5.0)
    high_fp = tune_threshold(y, p, fp_cost=5.0, fn_cost=1.0)
    assert high_fn["threshold"] <= high_fp["threshold"]
    assert high_fn["false_negative"] <= high_fp["false_negative"]


def test_needs_review_near_operating_point():
    assert needs_review(0.52, decision_threshold=0.50, review_margin=0.15)
    assert not needs_review(0.95, decision_threshold=0.50, review_margin=0.15)
