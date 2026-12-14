"""Model-level tests. Skipped if the model has not been trained yet."""
import pytest

from src import config
from src.evaluate import PROBE_CASES
from tests.conftest import requires_model

pytestmark = requires_model


@pytest.fixture(scope="module")
def predictor():
    from src.predict import ProfanityPredictor

    return ProfanityPredictor()


def test_result_schema(predictor):
    r = predictor.predict("สวัสดีครับ")
    assert set(r) >= {
        "text", "label", "category", "confidence", "needs_review",
        "threshold", "profanity_probability", "polite_probability",
    }
    assert r["label"] in (0, 1)
    assert r["category"] == config.CATEGORY_NAMES[r["label"]]
    assert 0.0 <= r["confidence"] <= 1.0
    assert abs(r["profanity_probability"] + r["polite_probability"] - 1.0) < 1e-6


@pytest.mark.parametrize("text", ["สวัสดีครับ", "ขอบคุณครับ", "วันนี้อากาศดี", "ช่วยผมหน่อยครับ"])
def test_polite(predictor, text):
    assert predictor.predict(text)["label"] == 0


@pytest.mark.parametrize("text", ["ไอ้สัส", "เหี้ยมาก", "มึงโง่จริงๆ"])
def test_profanity(predictor, text):
    assert predictor.predict(text)["label"] == 1


def test_obfuscated_cases_are_reported_not_enforced(predictor, capsys):
    """Plan section 11: try obfuscated inputs and REPORT the result."""
    rows = []
    for text, expected, group in PROBE_CASES:
        if group != "obfuscated":
            continue
        r = predictor.predict(text)
        rows.append((text, expected, r["label"], r["confidence"]))
    with capsys.disabled():
        print("\n\nObfuscated probe results (text, expected, predicted, confidence):")
        for row in rows:
            mark = "OK " if row[1] == row[2] else "MISS"
            print(f"  [{mark}] {row[0]!r:20} expected={row[1]} predicted={row[2]} conf={row[3]:.2f}")
    assert rows  # at least ran


def test_threshold_flags_low_confidence():
    from src.predict import ProfanityPredictor

    strict = ProfanityPredictor(threshold=0.99)
    r = strict.predict("ok")
    assert r["threshold"] == 0.99
    assert isinstance(r["needs_review"], bool)


def test_batch_matches_single(predictor):
    texts = ["สวัสดีครับ", "ไอ้สัส"]
    batch = predictor.predict_batch(texts)
    assert [b["label"] for b in batch] == [predictor.predict(t)["label"] for t in texts]
