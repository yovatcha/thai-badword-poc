"""Prediction API + interactive CLI demo.

    python -m src.predict                 # interactive prompt
    python -m src.predict "ไอ้สัส" "สวัสดี"  # one-shot

`ProfanityPredictor` loads the joblib pipeline once; the FastAPI app reuses a
single instance created at startup.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib

from src import config


class ProfanityPredictor:
    def __init__(self, model_path: Optional[Path] = None, threshold: Optional[float] = None):
        self.model_path = Path(model_path or config.MODEL_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train it first with `python -m src.train`."
            )
        self.pipeline = joblib.load(self.model_path)
        self.threshold = threshold if threshold is not None else config.get_confidence_threshold()
        classes = list(self.pipeline.classes_)
        self._idx_profanity = classes.index(config.LABEL_PROFANITY)
        self._idx_polite = classes.index(config.LABEL_POLITE)

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        if not texts:
            return []
        probas = self.pipeline.predict_proba(texts)
        return [self._to_result(text, p) for text, p in zip(texts, probas)]

    def predict(self, text: str) -> Dict:
        return self.predict_batch([text])[0]

    def _to_result(self, text: str, proba) -> Dict:
        p_prof = float(proba[self._idx_profanity])
        p_polite = float(proba[self._idx_polite])
        label = config.LABEL_PROFANITY if p_prof >= 0.5 else config.LABEL_POLITE
        confidence = max(p_prof, p_polite)
        return {
            "text": text,
            "label": label,
            "category": config.CATEGORY_NAMES[label],
            "confidence": round(confidence, 4),
            "needs_review": confidence < self.threshold,
            "threshold": self.threshold,
            "profanity_probability": round(p_prof, 4),
            "polite_probability": round(p_polite, 4),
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
        status += " (uncertain — below threshold, needs review)"
    return f"Prediction: {status}\nConfidence: {result['confidence'] * 100:.0f}%"


def main(argv: List[str]) -> None:
    predictor = get_predictor()
    if argv:
        for text in argv:
            print(f"> {text}")
            print(format_result(predictor.predict(text)))
            print()
        return

    print("Thai profanity detector — type a message, Ctrl-D / Ctrl-C or 'q' to quit.")
    print(f"Confidence threshold: {predictor.threshold:.2f}\n")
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
