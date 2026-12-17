"""Streaming UTF-8 text cleaning and corruption filtering preserving Indic scripts."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, Optional

from orbit.data.ingestion import RawDocument
from orbit.data.language import analyze_language, detect_unusual_characters

_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class CleanedDocument:
    """Cleaned document enriched with detected language, provenance, and character metrics."""

    doc_id: str
    text: str
    source_id: str
    license: str
    source_origin: str
    declared_language: str
    detected_language: str
    char_count: int
    word_count: int
    source_path: str
    dataset_name: str = ""
    dataset_revision: str = ""
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CleaningStats:
    """Counters describing documents kept vs rejected during streaming cleaning."""

    input_documents: int = 0
    kept_documents: int = 0
    dropped_empty_or_short: int = 0
    dropped_too_long: int = 0
    dropped_corrupted_chars: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class StreamingTextCleaner:
    """Cleans UTF-8 multilingual documents incrementally in O(1) memory."""

    def __init__(
        self,
        min_chars: int = 16,
        max_chars: int = 200_000,
        max_replacement_ratio: float = 0.02,
        collapse_whitespace: bool = True,
        unicode_normalization: Optional[str] = None,
    ) -> None:
        if unicode_normalization is not None and unicode_normalization not in {"NFC", "NFD"}:
            raise ValueError(
                f"Only lossless 'NFC'/'NFD' or None permitted for Indic preservation; got {unicode_normalization!r}"
            )
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_replacement_ratio = max_replacement_ratio
        self.collapse_whitespace = collapse_whitespace
        self.unicode_normalization = unicode_normalization

    def clean_text(self, text: str) -> str:
        """Normalize line endings and strip control bytes while preserving UTF-8 scripts."""
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.unicode_normalization is not None:
            cleaned = unicodedata.normalize(self.unicode_normalization, cleaned)

        # Strip NUL, C0/C1 control chars (except \n/\t), surrogates, and embedded UTF-8 BOMs
        # while preserving Indic ZWNJ (U+200C) and ZWJ (U+200D).
        cleaned = "".join(
            " " if ch == "\u00a0" else ch
            for ch in cleaned
            if not (
                (ord(ch) < 32 and ch not in ("\n", "\t"))
                or ord(ch) == 127
                or ord(ch) == 0xFEFF
                or (0xD800 <= ord(ch) <= 0xDFFF)
            )
        )

        if self.collapse_whitespace:
            lines = [_MULTI_SPACE_RE.sub(" ", ln).strip(" \t") for ln in cleaned.split("\n")]
            cleaned = "\n".join(lines)
            cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)

        return cleaned.strip()

    def process_stream(
        self,
        documents: Iterator[RawDocument],
        stats: Optional[CleaningStats] = None,
    ) -> Iterator[CleanedDocument]:
        tracker = stats if stats is not None else CleaningStats()

        for doc in documents:
            tracker.input_documents += 1
            unusual = detect_unusual_characters(doc.text)
            raw_len = max(1, len(doc.text))
            if (unusual.replacement_chars / raw_len) > self.max_replacement_ratio or unusual.surrogate_chars > 0:
                tracker.dropped_corrupted_chars += 1
                continue

            cleaned = self.clean_text(doc.text)
            if len(cleaned) < self.min_chars:
                tracker.dropped_empty_or_short += 1
                continue
            if self.max_chars > 0 and len(cleaned) > self.max_chars:
                tracker.dropped_too_long += 1
                continue

            lang_info = analyze_language(cleaned)
            tracker.kept_documents += 1
            yield CleanedDocument(
                doc_id=doc.doc_id,
                text=cleaned,
                source_id=doc.source_id,
                license=doc.license,
                source_origin=doc.source_origin,
                declared_language=doc.declared_language,
                detected_language=lang_info.language,
                char_count=len(cleaned),
                word_count=len(cleaned.split()),
                source_path=doc.source_path,
                dataset_name=doc.dataset_name,
                dataset_revision=doc.dataset_revision,
                source_metadata=dict(doc.metadata) if isinstance(doc.metadata, dict) else {},
            )
