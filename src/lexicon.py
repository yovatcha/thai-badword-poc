"""Hybrid gazetteer: profanity lexicon + context allowlist.

Used at inference (and optionally as a training signal) so rare / OOV
swear words are not missed by word-level TF-IDF. Context allowlist stops
the lexicon from flipping biological / meta uses of the same tokens.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

from src.preprocessing import collapse_all_repeats, normalize_text, tokenize

# Stems that should be treated as profanity after normalization.
# Keep this list of *words*, not phrases — allowlist handles context.
PROFANITY_LEXICON = frozenset(
    {
        "สัส",
        "สัด",
        "สาส",
        "ส้าส",
        "เหี้ย",
        "เชี่ย",
        "มึง",
        "กู",
        "ควาย",
        "ควย",
        "ระยำ",
        "อีดอก",
        "ดอกทอง",
        "จัญไร",
        "ชิบหาย",
        "ฉิบหาย",
        "แม่ง",
        "ส้นตีน",
        "กะหรี่",
        "ตอแหล",
        "เย็ด",
        "หี",
        "พ่อง",
        "ไอ้สัส",
        "ไอ้เหี้ย",
        "ไอ้ควาย",
        "ไอ้ระยำ",
        "กวนตีน",
        "ห่วยแตก",
        "emoji_rude",
    }
)

# Exact-token only: too short / too ambiguous to substring-match.
TOKEN_ONLY = frozenset({"กู", "หี", "อี"})

# Non-abusive uses of otherwise rude tokens (applied on normalized text).
_ALLOWLIST_PATTERNS: Tuple[re.Pattern, ...] = tuple(
    re.compile(p)
    for p in (
        r"ตัวเหี้ย",
        r"เหี้ยเป็นสัตว์",
        r"เหี้ยตัว",
        r"ประชากรตัวเหี้ย",
        r"ชื่อวิทยาศาสตร์ของตัวเหี้ย",
        r"เหี้ยในภาษา",
        r"เหี้ยในบริบท",
        r"เหี้ยในสารานุกรม",
        r"เหี้ยไม่ใช่คำด่า",
        r"คำว่า\s*เหี้ย",
        r"คำว่า\s*สัส",
        r"ตรวจจับคำหยาบ",
        r"ตัวอย่างคำหยาบ",
        r"datasetสำหรับตรวจ",
        r"profanitydetection",
        r"ศึกษาการจำแนก",
        r"จำแนกข้อความ",
    )
)

# When lexicon hits, raise ML profanity probability at least this high.
LEXICON_BOOST = 0.92
# When allowlisted and ML is only weakly profane, cap probability.
ALLOWLIST_CAP = 0.40
ALLOWLIST_ML_CEILING = 0.70


def _haystacks(normalized: str) -> List[str]:
    collapsed = collapse_all_repeats(normalized)
    return [
        normalized,
        normalized.replace(" ", ""),
        collapsed,
        collapsed.replace(" ", ""),
    ]


def allowlisted(normalized: str) -> bool:
    compact = normalized.replace(" ", "")
    collapsed = collapse_all_repeats(compact)
    return any(p.search(compact) or p.search(collapsed) for p in _ALLOWLIST_PATTERNS)


def lexicon_hits(text: str, normalized: str | None = None) -> List[str]:
    """Return matched lexicon terms (deduped, stable order)."""
    normalized = normalize_text(text) if normalized is None else normalized
    tokens = tokenize(normalized)
    found: List[str] = []
    seen = set()

    for tok in tokens:
        key = tok if tok in PROFANITY_LEXICON else collapse_all_repeats(tok)
        if key in PROFANITY_LEXICON and key not in seen:
            seen.add(key)
            found.append(key)

    for hay in _haystacks(normalized):
        for word in PROFANITY_LEXICON:
            if word in TOKEN_ONLY:
                continue
            if word in hay and word not in seen:
                seen.add(word)
                found.append(word)
    return found


def inspect(text: str) -> Tuple[List[str], bool]:
    """Return (lexicon hits, allowlisted)."""
    normalized = normalize_text(text)
    return lexicon_hits(text, normalized), allowlisted(normalized)


def blend_probability(p_prof: float, hits: Sequence[str], is_allowlisted: bool) -> Tuple[float, str]:
    """Combine ML probability with gazetteer. Returns (p_profanity, source)."""
    if is_allowlisted:
        if p_prof < ALLOWLIST_ML_CEILING:
            return min(p_prof, ALLOWLIST_CAP), "allowlist"
        return p_prof, "ml"
    if hits:
        boosted = max(float(p_prof), LEXICON_BOOST)
        return boosted, "hybrid"
    return float(p_prof), "ml"


def apply_hybrid(texts: Iterable[str], ml_probs: Sequence[float]) -> List[Tuple[float, str, List[str]]]:
    out = []
    for text, p_prof in zip(texts, ml_probs):
        hits, is_allow = inspect(text)
        blended, source = blend_probability(p_prof, hits, is_allow)
        out.append((blended, source, hits))
    return out
