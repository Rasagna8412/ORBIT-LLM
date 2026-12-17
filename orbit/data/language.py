"""Script-aware language identification and unusual-character inspection for en/te/hi/ta."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class LanguageAnalysis:
    """Character script counts and detected language classification for a document."""

    language: str
    script_counts: Dict[str, int]
    total_script_chars: int


@dataclass
class UnusualCharStats:
    """Counts of potentially corrupted, control, or unusual characters."""

    replacement_chars: int
    control_chars: int
    private_use_chars: int
    surrogate_chars: int

    @property
    def total_suspicious(self) -> int:
        return (
            self.replacement_chars
            + self.control_chars
            + self.private_use_chars
            + self.surrogate_chars
        )


def analyze_language(text: str) -> LanguageAnalysis:
    """Classify text among 'en', 'te', 'hi', 'ta', 'mixed', or 'unknown' via Unicode blocks."""
    counts = {"en": 0, "te": 0, "hi": 0, "ta": 0}
    for ch in text:
        cp = ord(ch)
        if (65 <= cp <= 90) or (97 <= cp <= 122):
            counts["en"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["te"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["hi"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] += 1

    total = sum(counts.values())
    if total == 0:
        return LanguageAnalysis(language="unknown", script_counts=counts, total_script_chars=0)

    active_langs = [lang for lang, cnt in counts.items() if (cnt / total) >= 0.15]
    top_lang, top_cnt = max(counts.items(), key=lambda kv: kv[1])

    if len(active_langs) >= 2 and (top_cnt / total) < 0.80:
        detected = "mixed"
    elif (top_cnt / total) >= 0.65:
        detected = top_lang
    else:
        detected = "mixed"

    return LanguageAnalysis(language=detected, script_counts=counts, total_script_chars=total)


def detect_unusual_characters(text: str) -> UnusualCharStats:
    """Count replacement, non-whitespace control, private-use, and surrogate code points."""
    repl = 0
    ctrl = 0
    pua = 0
    surr = 0
    for ch in text:
        cp = ord(ch)
        if cp == 0xFFFD:
            repl += 1
        elif 0xD800 <= cp <= 0xDFFF:
            surr += 1
        elif (cp < 32 and ch not in ("\n", "\r", "\t")) or cp == 127:
            ctrl += 1
        elif (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD):
            pua += 1
    return UnusualCharStats(
        replacement_chars=repl,
        control_chars=ctrl,
        private_use_chars=pua,
        surrogate_chars=surr,
    )
