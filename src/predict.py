"""Prediction API + interactive CLI demo.

    python -m src.predict                 # interactive prompt
    python -m src.predict "ไอ้สัส" "สวัสดี"  # one-shot

`ProfanityPredictor` loads the joblib pipeline once; the FastAPI app reuses a
single instance created at startup.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib

from src import config
from src.lexicon import apply_hybrid
from src.threshold import needs_review as near_decision_boundary


def _load_trained_decision_threshold() -> Optional[float]:
    if not config.METADATA_PATH.exists():
        return None
    try:
        meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    tuned = meta.get("tuned_decision_threshold")
    return float(tuned) if tuned is not None else None


class ProfanityPredictor:
    def __init__(
        self,
        model_path: Optional[Path] = None,
        threshold: Optional[float] = None,
        decision_threshold: Optional[float] = None,
        review_margin: Optional[float] = None,
        use_lexicon: bool = True,
    ):
        self.model_path = Path(model_path or config.MODEL_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train it first with `python -m src.train`."
            )
        self.pipeline = joblib.load(self.model_path)
        self.use_lexicon = use_lexicon
        self.decision_threshold = (
            decision_threshold
            if decision_threshold is not None
            else config.get_decision_threshold(_load_trained_decision_threshold())
        )
        self.review_margin = review_margin if review_margin is not None else config.get_review_margin()
        # Legacy field: winning-class confidence below this used to flag review.
        self.threshold = threshold if threshold is not None else (1.0 - self.review_margin)
        classes = list(self.pipeline.classes_)
        self._idx_profanity = classes.index(config.LABEL_PROFANITY)
        self._idx_polite = classes.index(config.LABEL_POLITE)

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        if not texts:
            return []
        ml_probas = self.pipeline.predict_proba(texts)
        ml_p_prof = [float(p[self._idx_profanity]) for p in ml_probas]
        if self.use_lexicon:
            hybrid = apply_hybrid(texts, ml_p_prof)
        else:
            hybrid = [(p, "ml", []) for p in ml_p_prof]
        return [
            self._to_result(text, p_prof, source, hits)
            for text, (p_prof, source, hits) in zip(texts, hybrid)
        ]

    def predict(self, text: str) -> Dict:
        return self.predict_batch([text])[0]

    def _to_result(self, text: str, p_prof: float, source: str, hits: List[str]) -> Dict:
        p_polite = 1.0 - p_prof
        label = config.LABEL_PROFANITY if p_prof >= self.decision_threshold else config.LABEL_POLITE
        confidence = max(p_prof, p_polite)
        review = near_decision_boundary(p_prof, self.decision_threshold, self.review_margin)
        return {
            "text": text,
            "label": label,
            "category": config.CATEGORY_NAMES[label],
            "confidence": round(confidence, 4),
            "needs_review": bool(review),
            "threshold": round(self.threshold, 4),
            "decision_threshold": round(self.decision_threshold, 4),
            "profanity_probability": round(p_prof, 4),
            "polite_probability": round(p_polite, 4),
            "decision_source": source,
            "lexicon_hits": hits,
        }


_predictor: Optional[ProfanityPredictor] = None


def get_predictor() -> ProfanityPredictor:
    """Process-wide lazily-created singleton."""
    global _predictor
    if _predictor is None:
        _predictor = ProfanityPredictor()
    return _predictor


def predict(text: str) -> Dict:
    """Convenience function matching the plan: predict(text) -> dict."""
    return get_predictor().predict(text)


def format_result(result: Dict) -> str:
    status = result["category"].upper()
    if result["needs_review"]:
        status += " (uncertain — near decision threshold, needs review)"
    extra = ""
    if result.get("decision_source") and result["decision_source"] != "ml":
        extra = f"\nSource: {result['decision_source']}"
    return f"Prediction: {status}\nConfidence: {result['confidence'] * 100:.0f}%{extra}"


def main(argv: List[str]) -> None:
    predictor = get_predictor()
    if argv:
        for text in argv:
            print(f"> {text}")
            print(format_result(predictor.predict(text)))
            print()
        return

    print("Thai profanity detector — type a message, Ctrl-D / Ctrl-C or 'q' to quit.")
    print(f"Decision threshold: {predictor.decision_threshold:.2f}")
    print(f"Review margin: {predictor.review_margin:.2f}\n")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"q", "quit", "exit"}:
            break
        print(format_result(predictor.predict(text)))
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
