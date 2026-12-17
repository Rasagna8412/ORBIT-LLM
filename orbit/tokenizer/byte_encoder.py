"""Reversible UTF-8 byte-to-unicode encoding and lossless Unicode pre-tokenization."""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List

MAX_PRETOKEN_CHUNK_CHARS = 256
_INDIC_JOINERS = ("\u200c", "\u200d")

# Memoized character classes preserve exact _char_class() semantics while eliminating
# repeated unicodedata.category() / str.isspace() lookups across large corpora.
_CAT = unicodedata.category
_CHAR_CLASS_CACHE: Dict[str, str] = {}


def _classify_char_uncached(ch: str) -> str:
    if ch == "\n" or ch == "\r":
        return "NL"
    if ch.isspace():
        return "WS"
    major = _CAT(ch)[0]
    if major in ("L", "M"):
        # Keep letters and combining marks (Telugu/Hindi/Tamil vowel signs, virama, etc.) together.
        return "WORD"
    if major == "N":
        return "NUM"
    return "PUNCT"


for _cp in range(128):
    _ch = chr(_cp)
    _CHAR_CLASS_CACHE[_ch] = _classify_char_uncached(_ch)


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
    cls = _CHAR_CLASS_CACHE.get(ch)
    if cls is not None:
        return cls
    cls = _classify_char_uncached(ch)
    if len(_CHAR_CLASS_CACHE) < 65_536:
        _CHAR_CLASS_CACHE[ch] = cls
    return cls


def _continues_word(text: str, idx: int) -> bool:
    """Keep ZWNJ/ZWJ inside a WORD run when followed immediately by a letter/mark."""
    ch = text[idx]
    cls = _char_class(ch)
    if cls == "WORD":
        return True
    if ch in _INDIC_JOINERS and idx + 1 < len(text) and _char_class(text[idx + 1]) == "WORD":
        return True
    return False


def pretokenize(text: str, max_chunk_chars: int = MAX_PRETOKEN_CHUNK_CHARS) -> List[str]:
    """Split text into lossless chunks preserving spaces, Indic aksharas, digits, and symbols.

    Invariant: ``"".join(pretokenize(text)) == text`` for any valid Python string.
    Chunks are bounded by ``max_chunk_chars`` to prevent quadratic BPE blowup on
    extremely long uninterrupted tokens.
    """
    if not text:
        return []
    if max_chunk_chars < 2:
        raise ValueError(f"max_chunk_chars must be >= 2, got {max_chunk_chars}")

    chunks: List[str] = []
    n = len(text)
    cls_cache = _CHAR_CLASS_CACHE
    joiners = _INDIC_JOINERS
    i = 0

    while i < n:
        ch = text[i]
        cls = cls_cache.get(ch) or _char_class(ch)
        limit = n if i + max_chunk_chars > n else i + max_chunk_chars

        if cls == "NL":
            j = i + 1
            while j < limit and (cls_cache.get(text[j]) or _char_class(text[j])) == "NL":
                j += 1
            chunks.append(text[i:j])
            i = j
        elif cls == "WS":
            # Attach a single leading space to an immediately following WORD/NUM chunk
            # (GPT-2 style) when not followed by another space, otherwise keep whitespace run.
            if i + 1 < n and ch == " ":
                nxt_ch = text[i + 1]
                target_cls = cls_cache.get(nxt_ch) or _char_class(nxt_ch)
                if target_cls == "WORD":
                    j = i + 2
                    while j < limit:
                        c2 = text[j]
                        c2_cls = cls_cache.get(c2) or _char_class(c2)
                        if c2_cls == "WORD":
                            j += 1
                        elif (
                            c2 in joiners
                            and j + 1 < n
                            and (cls_cache.get(text[j + 1]) or _char_class(text[j + 1])) == "WORD"
                        ):
                            j += 1
                        else:
                            break
                    chunks.append(text[i:j])
                    i = j
                    continue
                if target_cls == "NUM":
                    j = i + 2
                    while j < limit and (cls_cache.get(text[j]) or _char_class(text[j])) == "NUM":
                        j += 1
                    chunks.append(text[i:j])
                    i = j
                    continue
            j = i + 1
            while j < limit and (cls_cache.get(text[j]) or _char_class(text[j])) == "WS":
                j += 1
            chunks.append(text[i:j])
            i = j
        elif cls == "WORD":
            j = i + 1
            while j < limit:
                c2 = text[j]
                c2_cls = cls_cache.get(c2) or _char_class(c2)
                if c2_cls == "WORD":
                    j += 1
                elif (
                    c2 in joiners
                    and j + 1 < n
                    and (cls_cache.get(text[j + 1]) or _char_class(text[j + 1])) == "WORD"
                ):
                    j += 1
                else:
                    break
            chunks.append(text[i:j])
            i = j
        elif cls == "NUM":
            j = i + 1
            while j < limit and (cls_cache.get(text[j]) or _char_class(text[j])) == "NUM":
                j += 1
            chunks.append(text[i:j])
            i = j
        else:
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
    parts: List[str] = []
    buf = bytearray()
    for tok in tokens:
        for ch in tok:
            b = u2b.get(ch)
            if b is not None:
                buf.append(b)
            else:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append("\ufffd")
    if buf:
        parts.append(buf.decode("utf-8", errors="replace"))
    return "".join(parts)
