"""Reversible UTF-8 byte-to-unicode encoding and lossless Unicode pre-tokenization."""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List


@lru_cache(maxsize=1)
def bytes_to_unicode() -> Dict[int, str]:
    """Map every byte value 0..255 to a unique printable, non-whitespace Unicode character.

    This guarantees 100% byte-level fallback for arbitrary UTF-8 input while keeping
    every base token single-character and free of spaces or newlines so merge rules
    serialize cleanly.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> Dict[str, int]:
    """Inverse mapping of bytes_to_unicode()."""
    return {ch: b for b, ch in bytes_to_unicode().items()}


def _char_class(ch: str) -> str:
    """Classify a Unicode character for lossless script-aware pre-tokenization."""
    if ch == "\n" or ch == "\r":
        return "NL"
    if ch.isspace():
        return "WS"
    cat = unicodedata.category(ch)
    major = cat[0]
    if major in ("L", "M"):
        # Keep letters and combining marks (e.g. Telugu/Hindi vowel signs) together.
        return "WORD"
    if major == "N":
        return "NUM"
    return "PUNCT"


def pretokenize(text: str) -> List[str]:
    """Split text into lossless chunks preserving spaces, Indic aksharas, digits, and symbols.

    Invariant: ``"".join(pretokenize(text)) == text`` for any valid Python string.
    """
    if not text:
        return []

    chunks: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        cls = _char_class(ch)

        if cls == "NL":
            j = i + 1
            while j < n and _char_class(text[j]) == "NL":
                j += 1
            chunks.append(text[i:j])
            i = j
        elif cls == "WS":
            # Attach a single leading space to an immediately following WORD/NUM chunk
            # (GPT-2 style) when not followed by another space, otherwise keep whitespace run.
            if i + 1 < n and ch == " " and _char_class(text[i + 1]) in ("WORD", "NUM"):
                target_cls = _char_class(text[i + 1])
                j = i + 2
                while j < n and _char_class(text[j]) == target_cls:
                    j += 1
                chunks.append(text[i:j])
                i = j
            else:
                j = i + 1
                while j < n and _char_class(text[j]) == "WS":
                    j += 1
                chunks.append(text[i:j])
                i = j
        elif cls in ("WORD", "NUM"):
            j = i + 1
            while j < n and _char_class(text[j]) == cls:
                j += 1
            chunks.append(text[i:j])
            i = j
        else:
            # Keep punctuation/operators as individual tokens (except repeated identical punctuation? No, single chars allow flexible code BPE).
            chunks.append(ch)
            i += 1

    return chunks


def text_to_byte_tokens(text: str) -> List[str]:
    """Convert arbitrary text into a sequence of byte-level Unicode symbols."""
    b2u = bytes_to_unicode()
    raw_bytes = text.encode("utf-8", errors="replace")
    return [b2u[b] for b in raw_bytes]


def byte_tokens_to_text(tokens: Iterable[str]) -> str:
    """Convert byte-level Unicode symbols back into a UTF-8 string safely."""
    u2b = unicode_to_bytes()
    buf = bytearray()
    for tok in tokens:
        for ch in tok:
            b = u2b.get(ch)
            if b is not None:
                buf.append(b)
    return buf.decode("utf-8", errors="replace")
