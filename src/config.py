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

# Decision threshold: a prediction is "confident" when the winning class
# probability is >= this value. Below it the result is flagged for review.
# Override at runtime with the PROFANITY_THRESHOLD environment variable.
DEFAULT_CONFIDENCE_THRESHOLD = 0.80


def get_confidence_threshold() -> float:
    raw = os.getenv("PROFANITY_THRESHOLD")
    if raw is None:
        return DEFAULT_CONFIDENCE_THRESHOLD
    value = float(raw)
    if not 0.5 <= value <= 1.0:
        raise ValueError("PROFANITY_THRESHOLD must be between 0.5 and 1.0")
    return value
