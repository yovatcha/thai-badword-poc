from src.lexicon import allowlisted, blend_probability, inspect, lexicon_hits
from src.preprocessing import normalize_text


def test_lexicon_catches_rare_stems():
    assert "ระยำ" in lexicon_hits("ระยำ")
    assert "อีดอก" in lexicon_hits("อีดอก") or "อีดอก" in "".join(lexicon_hits("อีดอก"))


def test_lexicon_after_lookalike_normalize():
    hits = lexicon_hits("เหี้e")
    assert "เหี้ย" in hits


def test_allowlist_biological_hia():
    text = "ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง"
    hits, is_allow = inspect(text)
    assert is_allow
    p, source = blend_probability(0.56, hits, is_allow)
    assert source == "allowlist"
    assert p <= 0.40


def test_hybrid_boosts_oov_swear():
    hits, is_allow = inspect("ระยำ")
    assert hits
    assert not is_allow
    p, source = blend_probability(0.12, hits, is_allow)
    assert source == "hybrid"
    assert p >= 0.92


def test_allowlist_uses_normalized_text():
    assert allowlisted(normalize_text("คำว่าเหี้ยในบริบททางชีววิทยาหมายถึงสัตว์ชนิดหนึ่ง"))
