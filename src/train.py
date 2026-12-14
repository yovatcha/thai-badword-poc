"""Train and compare TF-IDF + Logistic Regression configurations.

Usage:
    python -m src.train            # compare configs, save best model + report

Pipeline (identical for training and inference, serialized with joblib):

    Raw Thai text -> preprocess_batch -> TfidfVectorizer -> LogisticRegression
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Dict, List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src import config
from src.data import load_dataset, split_dataset
from src.evaluate import compute_metrics, format_metrics
from src.preprocessing import preprocess_batch

# Experiment configurations (section 13 of the plan).
CONFIGS: Dict[str, Dict] = {
    "A_unigram": {"description": "TF-IDF unigram + Logistic Regression", "ngram_range": (1, 1)},
    "B_unigram_bigram": {
        "description": "TF-IDF unigram + bigram + Logistic Regression",
        "ngram_range": (1, 2),
    },
}


def build_pipeline(ngram_range=(1, 2)) -> Pipeline:
    """Build the full preprocessing + TF-IDF + LR pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=str.split,  # tokens already separated by spaces
                    token_pattern=None,
                    lowercase=False,  # already lowercased in normalize_text
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=5.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def run_experiment(name: str, cfg: Dict, train_df, test_df) -> Dict:
    pipeline = build_pipeline(ngram_range=cfg["ngram_range"])
    X_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].to_numpy()

    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1")

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    test_metrics = compute_metrics(y_test, pipeline.predict(X_test))
    train_metrics = compute_metrics(y_train, pipeline.predict(X_train))
    vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)

    return {
        "name": name,
        "description": cfg["description"],
        "ngram_range": list(cfg["ngram_range"]),
        "vocab_size": vocab_size,
        "fit_seconds": round(fit_seconds, 3),
        "cv_f1_mean": float(cv_f1.mean()),
        "cv_f1_std": float(cv_f1.std()),
        "train": train_metrics,
        "test": test_metrics,
        "pipeline": pipeline,
    }


def choose_best(results: List[Dict]) -> Dict:
    """Pick by held-out F1, tie-break by CV F1, then by fewer features."""
    return max(results, key=lambda r: (round(r["test"]["f1"], 4), round(r["cv_f1_mean"], 4), -r["vocab_size"]))


def write_report(results: List[Dict], best: Dict, n_train: int, n_test: int) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        f"Dataset: `{config.DATASET_PATH.relative_to(config.PROJECT_ROOT)}` — "
        f"{n_train} training rows, {n_test} test rows (stratified 80/20, seed {config.RANDOM_STATE}).",
        f"Cross-validation: {config.CV_FOLDS}-fold stratified on the training split (F1).",
        "",
        "## Model comparison (held-out test set)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | CV F1 (mean ± std) | FP | FN | Vocab |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t = r["test"]
        marker = " **(selected)**" if r is best else ""
        lines.append(
            f"| {r['description']}{marker} | {t['accuracy']:.3f} | {t['precision']:.3f} | "
            f"{t['recall']:.3f} | {t['f1']:.3f} | {r['cv_f1_mean']:.3f} ± {r['cv_f1_std']:.3f} | "
            f"{t['false_positive']} | {t['false_negative']} | {r['vocab_size']} |"
        )
    lines += ["", "## Per-model details", ""]
    for r in results:
        lines += [
            f"### {r['name']}: {r['description']}",
            "",
            f"- ngram_range: `{tuple(r['ngram_range'])}`",
            f"- TF-IDF vocabulary size: {r['vocab_size']}",
            f"- Training accuracy: {r['train']['accuracy']:.3f} (for over-fitting check only, never the headline number)",
            "",
            "```text",
            format_metrics(r["test"]),
            "```",
            "",
        ]
    lines += [
        "## Conclusion",
        "",
        f"Selected configuration: **{best['description']}** "
        f"(test F1 {best['test']['f1']:.3f}, CV F1 {best['cv_f1_mean']:.3f}).",
        "",
        "Accuracy alone is not enough for profanity detection. Watch the FP column "
        "(polite users wrongly blocked) and the FN column (profanity that slipped through) "
        "and choose the confidence threshold according to which error is more costly.",
        "",
    ]
    config.EVALUATION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = load_dataset()
    train_df, test_df = split_dataset(df)
    print(f"Dataset: {len(df)} rows -> train {len(train_df)} / test {len(test_df)}")
    print(f"Class balance (all): {df['label'].value_counts().sort_index().to_dict()}\n")

    results = []
    for name, cfg in CONFIGS.items():
        print(f"=== {name}: {cfg['description']} ===")
        r = run_experiment(name, cfg, train_df, test_df)
        results.append(r)
        print(f"CV F1 (train split, {config.CV_FOLDS}-fold): {r['cv_f1_mean']:.3f} ± {r['cv_f1_std']:.3f}")
        print(f"Vocab size: {r['vocab_size']}  |  fit time: {r['fit_seconds']}s")
        print("Held-out test set:")
        print(format_metrics(r["test"]))
        print()

    best = choose_best(results)
    print(f">>> Selected: {best['name']} ({best['description']})")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], config.MODEL_PATH)
    metadata = {
        "selected_config": best["name"],
        "description": best["description"],
        "ngram_range": best["ngram_range"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "random_state": config.RANDOM_STATE,
        "default_confidence_threshold": config.DEFAULT_CONFIDENCE_THRESHOLD,
        "results": [{k: v for k, v in r.items() if k != "pipeline"} for r in results],
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, best, len(train_df), len(test_df))

    print(f"Saved model    -> {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Saved metadata -> {config.METADATA_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Saved report   -> {config.EVALUATION_REPORT_PATH.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
