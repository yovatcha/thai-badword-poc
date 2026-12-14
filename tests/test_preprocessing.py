from src.preprocessing import (
    PROTECTED_WORDS,
    get_stopwords,
    normalize_text,
    preprocess,
    preprocess_batch,
    preprocess_tokens,
    remove_stopwords,
    tokenize,
)


class TestNormalizeText:
    def test_closes_gap_between_thai_characters(self):
        assert normalize_text("ไอ้ สัส") == "ไอ้สัส"
        assert normalize_text("สั ส") == "สัส"

    def test_removes_punctuation_between_thai_characters(self):
        assert normalize_text("ไอ-สัส") == "ไอสัส"
        assert normalize_text("ส.ั.ส") == "สัส"

    def test_collapses_repeated_characters(self):
        assert normalize_text("มึงงง") == "มึง"
        assert normalize_text("ไอ้สัสสสส") == "ไอ้สัส"

    def test_strips_trailing_punctuation_and_emoji(self):
        assert normalize_text("เหี้ย!!!") == "เหี้ย"
        assert normalize_text("ขอบคุณค่ะ 😊") == "ขอบคุณค่ะ"

    def test_lookalike_latin_after_thai(self):
        assert normalize_text("เหี้e") == "เหี้ย"

    def test_lookalike_does_not_rewrite_english_words(self):
        assert normalize_text("OK ครับ") == "ok ครับ"

    def test_keeps_rude_emoji_as_token(self):
        assert "emoji_rude" in normalize_text("มึง 🖕")

    def test_lowercases_latin(self):
        assert normalize_text("OK ครับ") == "ok ครับ"

    def test_handles_none_and_empty(self):
        assert normalize_text(None) == ""
        assert normalize_text("   ") == ""


class TestTokenize:
    def test_examples_from_plan(self):
        assert tokenize("ไอสัส") == ["ไอ", "สัส"]
        assert "ขอความกรุณา" in tokenize("ขอความกรุณาด้วยครับ")

    def test_no_whitespace_tokens(self):
        assert all(t.strip() for t in tokenize("สวัสดี ครับ ผม"))

    def test_empty(self):
        assert tokenize("") == []


class TestStopwords:
    def test_protected_words_are_kept(self):
        stopwords = get_stopwords()
        for w in PROTECTED_WORDS:
            assert w not in stopwords

    def test_rude_pronouns_survive(self):
        tokens = preprocess_tokens("มึงนี่โง่จริงๆ")
        assert "มึง" in tokens
        assert "โง่" in tokens

    def test_polite_particles_survive(self):
        assert "ครับ" in preprocess_tokens("ขอความกรุณาด้วยครับ")

    def test_generic_stopword_removed(self):
        assert remove_stopwords(["ของ", "สัส"]) == ["สัส"]


class TestPipeline:
    def test_preprocess_returns_space_joined_tokens(self):
        out = preprocess("ไอ้ สัส")
        assert out == "ไอ้ สัส"
        assert out.split() == preprocess_tokens("ไอ้ สัส")

    def test_obfuscated_variants_map_to_same_tokens(self):
        base = preprocess_tokens("ไอ้สัส")
        assert preprocess_tokens("ไอ้ สัส") == base
        assert preprocess_tokens("ไอ้สัสสส") == base
        assert preprocess_tokens("ไอ้-สัส!!!") == base

    def test_batch_matches_single(self):
        texts = ["สวัสดีครับ", "ไอ้ สัส", ""]
        assert preprocess_batch(texts) == [preprocess(t) for t in texts]

    def test_deterministic(self):
        assert preprocess("มึงงง โง่") == preprocess("มึงงง โง่")
