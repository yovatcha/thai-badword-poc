"""FastAPI REST API for Thai profanity detection.

Run:  uvicorn api.main:app --reload

The model is loaded exactly once at application startup (lifespan) and
reused for every request.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.predict import ProfanityPredictor

MAX_TEXT_LENGTH = 2000
MAX_BATCH_SIZE = 100


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = ProfanityPredictor()
    yield
    app.state.predictor = None


app = FastAPI(
    title="Thai Profanity Detection API",
    description="POC: TF-IDF + Logistic Regression binary classifier for Thai text.",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, examples=["มึงนี่โง่จริงๆ"])


class PredictResponse(BaseModel):
    text: str
    label: int = Field(..., description="0 = polite, 1 = profanity")
    category: str = Field(..., description="'polite' or 'profanity'")
    confidence: float = Field(..., description="Probability of the predicted class (0-1)")
    needs_review: bool = Field(..., description="True when P(profanity) is near the decision threshold")
    threshold: float
    decision_threshold: float = Field(..., description="Cut on P(profanity); tuned at train time")
    profanity_probability: float
    polite_probability: float
    decision_source: str = Field("ml", description="'ml', 'hybrid', or 'allowlist'")
    lexicon_hits: List[str] = Field(default_factory=list)


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    predictor: ProfanityPredictor = app.state.predictor
    meta = {}
    if config.METADATA_PATH.exists():
        import json

        meta = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "model_path": str(config.MODEL_PATH.relative_to(config.PROJECT_ROOT)),
        "threshold": predictor.threshold,
        "decision_threshold": predictor.decision_threshold,
        "review_margin": predictor.review_margin,
        "selected_config": meta.get("selected_config"),
        "ngram_range": meta.get("ngram_range"),
        "trained_at": meta.get("trained_at"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be blank")
    predictor: ProfanityPredictor = app.state.predictor
    return PredictResponse(**predictor.predict(req.text))


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    texts = [t for t in req.texts if t and t.strip()]
    if not texts:
        raise HTTPException(status_code=422, detail="texts must contain at least one non-blank item")
    if any(len(t) > MAX_TEXT_LENGTH for t in texts):
        raise HTTPException(status_code=422, detail=f"each text must be <= {MAX_TEXT_LENGTH} characters")
    predictor: ProfanityPredictor = app.state.predictor
    return BatchPredictResponse(results=[PredictResponse(**r) for r in predictor.predict_batch(texts)])
