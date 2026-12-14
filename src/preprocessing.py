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
        # rude pronouns / particles
        "กู", "มึง", "ไอ้", "อี", "แม่ง", "ห่า", "เวร", "ว่ะ", "วะ", "เอ๊ย",
        "ตาย", "ซะ", "โคตร",
    }
)

_THAI = "฀-๿"
_RE_REPEATED = re.compile(r"(.)\1{2,}", flags=re.UNICODE)  # 3+ repeats -> 1
_RE_THAI_GAP = re.compile(rf"(?<=[{_THAI}])[\s\-_.,!?*'\"~/|+·]+(?=[{_THAI}])")
_RE_KEEP = re.compile(rf"[^{_THAI}a-z0-9\s]")  # drop symbols / emoji / punctuation
_RE_WS = re.compile(r"\s+")


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset:
    """Stopword list actually used: PyThaiNLP list minus PROTECTED_WORDS."""
    return frozenset(thai_stopwords()) - PROTECTED_WORDS


def normalize_text(text: str) -> str:
    """Normalize raw user text before tokenization.

    >>> normalize_text("ไอ้ สัส")
    'ไอ้สัส'
    >>> normalize_text("มึงงง")
    'มึง'
    >>> normalize_text("ไอ-สัส!!!")
    'ไอสัส'
    """
    if text is None:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = thai_normalize(text)  # fixes duplicated vowels/tone marks, ordering
    text = text.lower()
    text = _RE_REPEATED.sub(r"\1", text)  # "สัสสส" -> "สัส", "!!!" -> "!"
    text = _RE_THAI_GAP.sub("", text)  # "สั ส" -> "สัส", "ไอ-สัส" -> "ไอสัส"
    text = _RE_KEEP.sub(" ", text)  # remove punctuation / emoji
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
