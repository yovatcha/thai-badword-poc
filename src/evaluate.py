"""Evaluation utilities + CLI.

`python -m src.evaluate` loads the saved model, rebuilds the SAME stratified
train/test split used during training (same random_state), and reports
Accuracy / Precision / Recall / F1 / confusion matrix on the held-out test
set. It also runs the obfuscation probe cases from the project plan.
"""
from __future__ import annotations

import json
from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src import config
from src.data import load_dataset, split_dataset


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Binary metrics with class 1 (profanity) as the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    lines = [
        f"Accuracy : {metrics['accuracy']:.2f}",
        f"Precision: {metrics['precision']:.2f}",
        f"Recall   : {metrics['recall']:.2f}",
        f"F1 Score : {metrics['f1']:.2f}",
        "",
        "Confusion matrix (rows = actual, cols = predicted)",
        "                 pred polite  pred profanity",
        f"actual polite    {metrics['true_negative']:>11}  {metrics['false_positive']:>14}",
        f"actual profanity {metrics['false_negative']:>11}  {metrics['true_positive']:>14}",
        "",
        f"False Positives (polite flagged as profanity): {metrics['false_positive']}",
        f"False Negatives (profanity missed)           : {metrics['false_negative']}",
    ]
    return "\n".join(lines)


# Probe cases from the project plan (section 11). Reported, not asserted.
PROBE_CASES = [
    ("สวัสดีครับ", 0, "normal"),
    ("ขอบคุณครับ", 0, "normal"),
    ("วันนี้อากาศดี", 0, "normal"),
    ("ช่วยผมหน่อยครับ", 0, "normal"),
    ("ไอ้สัส", 1, "profanity"),
    ("เหี้ยมาก", 1, "profanity"),
    ("มึงโง่จริงๆ", 1, "profanity"),
    ("ไอ้ สัส", 1, "obfuscated"),
    ("มึงงง", 1, "obfuscated"),
    ("เหี้e", 1, "obfuscated"),
    ("สั ส", 1, "obfuscated"),
    ("ไอ-สัส", 1, "obfuscated"),
    ("ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง", 0, "context"),
]


def run_probe_cases(predictor) -> str:
    """Return a markdown table of predictions for PROBE_CASES."""
    rows = ["| Text | Group | Expected | Predicted | Confidence | OK |", "|---|---|---|---|---:|:-:|"]
    for text, expected, group in PROBE_CASES:
        result = predictor.predict(text)
        ok = "✅" if result["label"] == expected else "❌"
        rows.append(
            f"| {text} | {group} | {config.CATEGORY_NAMES[expected]} | "
            f"{result['category']} | {result['confidence']:.2f} | {ok} |"
        )
    return "\n".join(rows)


def main() -> None:
    from src.predict import ProfanityPredictor

    predictor = ProfanityPredictor()
    df = load_dataset()
    _, test_df = split_dataset(df)
    results = predictor.predict_batch(test_df["text"].tolist())
    y_pred = [r["label"] for r in results]
    metrics = compute_metrics(test_df["label"].tolist(), y_pred)

    print(f"Model: {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Decision threshold: {predictor.decision_threshold:.3f}  review margin: {predictor.review_margin:.3f}")
    print(f"Held-out test set: {len(test_df)} rows (pipeline + lexicon)\n")
    print(format_metrics(metrics))
    print()
    print(classification_report(test_df["label"], y_pred, target_names=["polite", "profanity"]))
    print("Probe cases (section 11 of the plan):")
    print(run_probe_cases(predictor))
    print()
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
