"""Train and compare TF-IDF + Logistic Regression configurations.

Usage:
    python -m src.train            # compare configs, save best model + report

Pipeline (identical for training and inference, serialized with joblib):

    Raw Thai text -> preprocess_batch -> TF-IDF (word and/or char) -> LogisticRegression
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from src import config
from src.data import load_dataset, split_dataset
from src.evaluate import compute_metrics, format_metrics
from src.preprocessing import preprocess_batch
from src.threshold import labels_from_proba, tune_threshold

CONFIGS: Dict[str, Dict] = {
    "A_unigram": {
        "description": "TF-IDF unigram + Logistic Regression",
        "word_ngram": (1, 1),
        "use_char": False,
    },
    "B_unigram_bigram": {
        "description": "TF-IDF unigram + bigram + Logistic Regression",
        "word_ngram": (1, 2),
        "use_char": False,
    },
    "C_word_char": {
        "description": "TF-IDF word unigram + char_wb (2-5) + Logistic Regression",
        "word_ngram": (1, 1),
        "use_char": True,
        "char_ngram": (2, 5),
    },
}


def _word_vectorizer(ngram_range=(1, 1)) -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
    )


def _char_vectorizer(ngram_range=(2, 5)) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
        lowercase=False,
    )


def build_pipeline(cfg: Dict) -> Pipeline:
    word = _word_vectorizer(cfg.get("word_ngram", (1, 1)))
    if cfg.get("use_char"):
        features = FeatureUnion(
            [
                ("word", word),
                ("char", _char_vectorizer(cfg.get("char_ngram", (2, 5)))),
            ]
        )
    else:
        features = word
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
            ("features", features),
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


def vocab_size(pipeline: Pipeline) -> int:
    step = pipeline.named_steps["features"]
    if hasattr(step, "transformer_list"):
        return sum(len(t.vocabulary_) for _, t in step.transformer_list)
    return len(step.vocabulary_)


def run_experiment(name: str, cfg: Dict, train_df, test_df) -> Dict:
    pipeline = build_pipeline(cfg)
    X_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].to_numpy()

    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1")
    cv_probas = cross_val_predict(pipeline, X_train, y_train, cv=skf, method="predict_proba")

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    classes = list(pipeline.classes_)
    idx_prof = classes.index(config.LABEL_PROFANITY)
    tuned = tune_threshold(
        y_train,
        cv_probas[:, idx_prof],
        fp_cost=config.get_fp_cost(),
        fn_cost=config.get_fn_cost(),
    )

    test_p = pipeline.predict_proba(X_test)[:, idx_prof]
    test_pred_default = pipeline.predict(X_test)
    test_pred_tuned = labels_from_proba(test_p, tuned["threshold"])
    test_metrics = compute_metrics(y_test, test_pred_tuned)
    test_metrics_at_half = compute_metrics(y_test, test_pred_default)
    train_metrics = compute_metrics(y_train, pipeline.predict(X_train))

    return {
        "name": name,
        "description": cfg["description"],
        "word_ngram": list(cfg.get("word_ngram", (1, 1))),
        "use_char": bool(cfg.get("use_char")),
        "char_ngram": list(cfg.get("char_ngram", (2, 5))) if cfg.get("use_char") else None,
        "ngram_range": list(cfg.get("word_ngram", (1, 1))),
        "vocab_size": vocab_size(pipeline),
        "fit_seconds": round(fit_seconds, 3),
        "cv_f1_mean": float(cv_f1.mean()),
        "cv_f1_std": float(cv_f1.std()),
        "tuned_threshold": tuned,
        "train": train_metrics,
        "test": test_metrics,
        "test_at_0_5": test_metrics_at_half,
        "pipeline": pipeline,
    }


def choose_best(results: List[Dict]) -> Dict:
    """Pick by held-out F1 at the tuned threshold, tie-break CV F1 then fewer features."""
    return max(
        results,
        key=lambda r: (round(r["test"]["f1"], 4), round(r["cv_f1_mean"], 4), -r["vocab_size"]),
    )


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
        f"Decision threshold: tuned on CV probabilities with "
        f"FP cost={config.get_fp_cost()}, FN cost={config.get_fn_cost()} "
        f"(selected {best['tuned_threshold']['threshold']:.3f}).",
        "",
        "## Model comparison (held-out test set, tuned threshold)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | CV F1 (mean ± std) | FP | FN | Vocab | Decision t |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t = r["test"]
        marker = " **(selected)**" if r is best else ""
        lines.append(
            f"| {r['description']}{marker} | {t['accuracy']:.3f} | {t['precision']:.3f} | "
            f"{t['recall']:.3f} | {t['f1']:.3f} | {r['cv_f1_mean']:.3f} ± {r['cv_f1_std']:.3f} | "
            f"{t['false_positive']} | {t['false_negative']} | {r['vocab_size']} | "
            f"{r['tuned_threshold']['threshold']:.3f} |"
        )
    lines += ["", "## Per-model details", ""]
    for r in results:
        ngram = r.get("word_ngram")
        extra = f"- char_wb ngram: `{tuple(r['char_ngram'])}`" if r.get("use_char") else ""
        lines += [
            f"### {r['name']}: {r['description']}",
            "",
            f"- word ngram_range: `{tuple(ngram) if ngram else None}`",
            *([extra] if extra else []),
            f"- TF-IDF vocabulary size: {r['vocab_size']}",
            f"- Tuned decision threshold: {r['tuned_threshold']['threshold']:.3f} "
            f"(CV cost {r['tuned_threshold']['cost']:.1f})",
            f"- Training accuracy: {r['train']['accuracy']:.3f} (for over-fitting check only, never the headline number)",
            "",
            "Held-out metrics at the **tuned** threshold:",
            "",
            "```text",
            format_metrics(r["test"]),
            "```",
            "",
            "Held-out metrics at 0.5 (reference):",
            "",
            "```text",
            format_metrics(r["test_at_0_5"]),
            "```",
            "",
        ]
    lines += [
        "## Conclusion",
        "",
        f"Selected configuration: **{best['description']}** "
        f"(test F1 {best['test']['f1']:.3f}, CV F1 {best['cv_f1_mean']:.3f}, "
        f"decision threshold {best['tuned_threshold']['threshold']:.3f}).",
        "",
        "Accuracy alone is not enough for profanity detection. Watch the FP column "
        "(polite users wrongly blocked) and the FN column (profanity that slipped through) "
        "and retune `PROFANITY_FP_COST` / `PROFANITY_FN_COST` according to which error is more costly.",
        "",
        "Inference also applies a lexicon + context allowlist on top of this pipeline.",
        "",
    ]
    # drop empty extra lines from optional char ngram
    cleaned = []
    for line in lines:
        if line == "":
            if cleaned and cleaned[-1] == "":
                continue
        cleaned.append(line)
    config.EVALUATION_REPORT_PATH.write_text("\n".join(cleaned), encoding="utf-8")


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
        print(f"Tuned decision threshold: {r['tuned_threshold']['threshold']:.3f}")
        print("Held-out test set (tuned threshold):")
        print(format_metrics(r["test"]))
        print()

    best = choose_best(results)
    print(f">>> Selected: {best['name']} ({best['description']})")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], config.MODEL_PATH)
    tuned = {k: v for k, v in best["tuned_threshold"].items()}
    metadata = {
        "selected_config": best["name"],
        "description": best["description"],
        "ngram_range": best["ngram_range"],
        "word_ngram": best["word_ngram"],
        "use_char": best["use_char"],
        "char_ngram": best["char_ngram"],
        "tuned_decision_threshold": tuned["threshold"],
        "threshold_tuning": tuned,
        "fp_cost": config.get_fp_cost(),
        "fn_cost": config.get_fn_cost(),
        "review_margin": config.get_review_margin(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "random_state": config.RANDOM_STATE,
        "default_confidence_threshold": config.get_confidence_threshold(),
        "results": [{k: v for k, v in r.items() if k != "pipeline"} for r in results],
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, best, len(train_df), len(test_df))

    print(f"Saved model    -> {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Saved metadata -> {config.METADATA_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Saved report   -> {config.EVALUATION_REPORT_PATH.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
