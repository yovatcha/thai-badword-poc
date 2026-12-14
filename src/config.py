"""Central configuration: paths, thresholds, split settings.

All paths are resolved relative to the project root so the project can be
cloned and run from any location without editing code.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = MODELS_DIR / "profanity_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation.md"

# Labels
LABEL_POLITE = 0
LABEL_PROFANITY = 1
CATEGORY_NAMES = {LABEL_POLITE: "polite", LABEL_PROFANITY: "profanity"}

# Train / test split
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Classification cut on P(profanity). Overridden by:
# 1) PROFANITY_DECISION_THRESHOLD env
# 2) value tuned at train time and stored in model_metadata.json
# 3) this default (0.5) if neither is set
DEFAULT_DECISION_THRESHOLD = 0.50

# Flag needs_review when |P(profanity) - decision_threshold| < margin.
# Override with PROFANITY_REVIEW_MARGIN. Replaces the old fixed 0.80
# "winning confidence" rule.
DEFAULT_REVIEW_MARGIN = 0.15

# Cost ratio used when tuning the decision threshold (false negative
# slightly more expensive: missed profanity vs blocking a polite user).
DEFAULT_FP_COST = 1.0
DEFAULT_FN_COST = 1.5

# Legacy alias: PROFANITY_THRESHOLD used to mean review confidence.
# If set, it is interpreted as review_margin = 1 - value so old env still works.
DEFAULT_CONFIDENCE_THRESHOLD = 0.80


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = float(raw)
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return value


def get_fp_cost() -> float:
    return _env_float("PROFANITY_FP_COST", DEFAULT_FP_COST, 0.0, 100.0)


def get_fn_cost() -> float:
    return _env_float("PROFANITY_FN_COST", DEFAULT_FN_COST, 0.0, 100.0)


def get_decision_threshold(trained: float | None = None) -> float:
    raw = os.getenv("PROFANITY_DECISION_THRESHOLD")
    if raw is not None:
        return _env_float("PROFANITY_DECISION_THRESHOLD", DEFAULT_DECISION_THRESHOLD, 0.3, 0.8)
    if trained is not None:
        return float(trained)
    return DEFAULT_DECISION_THRESHOLD


def get_review_margin() -> float:
    if os.getenv("PROFANITY_REVIEW_MARGIN") is not None:
        return _env_float("PROFANITY_REVIEW_MARGIN", DEFAULT_REVIEW_MARGIN, 0.0, 0.5)
    legacy = os.getenv("PROFANITY_THRESHOLD")
    if legacy is not None:
        value = float(legacy)
        if not 0.5 <= value <= 1.0:
            raise ValueError("PROFANITY_THRESHOLD must be between 0.5 and 1.0")
        return round(1.0 - value, 4)
    return DEFAULT_REVIEW_MARGIN


def get_confidence_threshold() -> float:
    """Backward-compatible review cutoff (winning-class confidence)."""
    return 1.0 - get_review_margin()
