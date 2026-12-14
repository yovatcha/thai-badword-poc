"""Shared Thai text preprocessing pipeline.

The SAME functions are used for training and inference. `preprocess_batch`
is wrapped in a scikit-learn FunctionTransformer inside the saved Pipeline,
so a loaded model always applies exactly the preprocessing it was trained with.

Steps
-----
1. normalize_text  : Unicode/Thai normalization, lowercase, collapse repeated
                     characters, strip punctuation, close gaps between Thai
                     characters (defeats common filter-evasion tricks).
2. tokenize        : PyThaiNLP `newmm` dictionary-based word segmentation.
3. remove_stopwords: PyThaiNLP stopword list MINUS a protected set of words
                     that carry strong polite / profane signal.
4. tokens_to_text  : join tokens with a single space so TfidfVectorizer can
                     split them back with `str.split`.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, List

from pythainlp import word_tokenize
from pythainlp.corpus import thai_stopwords
from pythainlp.util import normalize as thai_normalize

TOKENIZER_ENGINE = "newmm"

# Words that ARE in PyThaiNLP's stopword list but that we must keep, because
# they are strong signals for this task. Removing "ครับ"/"ค่ะ" would delete
# the main politeness markers; removing "กู"/"มึง" would delete the most
# common rude pronouns.
PROTECTED_WORDS = frozenset(
    {
        # polite particles
        "ครับ", "ค่ะ", "คะ", "นะ", "นะคะ", "นะครับ", "จ้ะ", "จ้า", "ครับผม",
        "กรุณา", "รบกวน", "ขอโทษ", "ขอบคุณ", "ขออนุญาต", "โปรด",
        # rude pronouns / particles / high-signal swear stems
        "กู", "มึง", "ไอ้", "อี", "แม่ง", "ห่า", "เวร", "ว่ะ", "วะ", "เอ๊ย",
        "ตาย", "ซะ", "โคตร",
        "สัส", "เหี้ย", "ควาย", "ระยำ", "เชี่ย", "ชิบหาย", "ฉิบหาย",
        "emoji_rude",
    }
)

_THAI = "฀-๿"
_RE_REPEATED = re.compile(r"(.)\1{2,}", flags=re.UNICODE)  # 3+ repeats -> 1
_RE_REPEATED_ALL = re.compile(r"(.)\1+", flags=re.UNICODE)
_RE_THAI_GAP = re.compile(rf"(?<=[{_THAI}])[\s\-_.,!?*'\"~/|+·]+(?=[{_THAI}])")
_RE_KEEP = re.compile(rf"[^{_THAI}a-z0-9_\s]")  # drop symbols / leftover emoji
_RE_WS = re.compile(r"\s+")

# Latin/digit lookalikes applied only when the char sits next to Thai.
# Keep this map tight — broad replacements wreck English tokens like "ok".
_LOOKALIKE_NEXT_TO_THAI = {
    "e": "ย",  # เหี้e → เหี้ย (e stands in for ย, not the vowel ี)
    "3": "ย",
    "y": "ย",
    "a": "า",
    "u": "ู",
    "v": "ว",
    "0": "อ",
    "x": "",
    "s": "ส",
}
_RE_LOOKALIKE = re.compile(rf"(?<=[{_THAI}])([a-z0-9])")

# Profanity-bearing emoji kept as an explicit token (everything else is dropped).
RUDE_EMOJI = frozenset("🖕")
EMOJI_RUDE_TOKEN = "emoji_rude"


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset:
    """Stopword list actually used: PyThaiNLP list minus PROTECTED_WORDS."""
    return frozenset(thai_stopwords()) - PROTECTED_WORDS


def collapse_all_repeats(text: str) -> str:
    """Collapse every run of 2+ identical characters. Used for lexicon matching."""
    return _RE_REPEATED_ALL.sub(r"\1", text)


def apply_lookalikes(text: str) -> str:
    """Map leet/latin stand-ins that sit after a Thai character (เหี้e → เหี้ย)."""

    def _repl(match: re.Match) -> str:
        ch = match.group(1)
        return _LOOKALIKE_NEXT_TO_THAI.get(ch, ch)

    return _RE_LOOKALIKE.sub(_repl, text)


def _preserve_rude_emoji(text: str) -> str:
    if not any(ch in RUDE_EMOJI for ch in text):
        return text
    return "".join(f" {EMOJI_RUDE_TOKEN} " if ch in RUDE_EMOJI else ch for ch in text)


def normalize_text(text: str) -> str:
    """Normalize raw user text before tokenization.

    >>> normalize_text("ไอ้ สัส")
    'ไอ้สัส'
    >>> normalize_text("มึงงง")
    'มึง'
    >>> normalize_text("ไอ-สัส!!!")
    'ไอสัส'
    >>> normalize_text("เหี้e")
    'เหี้ย'  # latin e → ย when it follows Thai script
    """
    if text is None:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = thai_normalize(text)  # fixes duplicated vowels/tone marks, ordering
    text = text.lower()
    text = _preserve_rude_emoji(text)
    text = _RE_REPEATED.sub(r"\1", text)  # "สัสสส" -> "สัส", "!!!" -> "!"
    text = _RE_THAI_GAP.sub("", text)  # "สั ส" -> "สัส", "ไอ-สัส" -> "ไอสัส"
    text = apply_lookalikes(text)
    text = _RE_KEEP.sub(" ", text)  # remove punctuation / leftover emoji
    text = _RE_WS.sub(" ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Thai word segmentation (dictionary-based newmm)."""
    if not text:
        return []
    tokens = word_tokenize(text, engine=TOKENIZER_ENGINE, keep_whitespace=False)
    return [t for t in tokens if t.strip()]


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    stopwords = get_stopwords()
    return [t for t in tokens if t not in stopwords]


def preprocess_tokens(text: str) -> List[str]:
    """Full pipeline returning tokens (useful for debugging / tests)."""
    return remove_stopwords(tokenize(normalize_text(text)))


def tokens_to_text(tokens: Iterable[str]) -> str:
    return " ".join(tokens)


def preprocess(text: str) -> str:
    """Full pipeline returning a space-joined token string for TF-IDF."""
    return tokens_to_text(preprocess_tokens(text))


def preprocess_batch(texts: Iterable[str]) -> List[str]:
    """Vectorized entry point used inside the sklearn Pipeline."""
    return [preprocess(t) for t in texts]


if __name__ == "__main__":  # quick manual check
    import sys

    for sample in sys.argv[1:] or ["ขอความกรุณาด้วยครับ", "ไอสัส", "ไอ้ สัส", "มึงงง"]:
        print(f"{sample!r:30} -> {preprocess_tokens(sample)}")
