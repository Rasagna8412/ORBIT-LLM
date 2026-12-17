"""Streaming dataset quality validation and reporting for ORBIT-LLM."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from orbit.data.deduplication import canonical_doc_hash
from orbit.data.language import analyze_language, detect_unusual_characters
from orbit.tokenizer import ORBITTokenizer

# Conservative script-aware bytes-per-token estimates when no trained tokenizer is provided
_EST_BYTES_PER_TOKEN = {
    "en": 4.0,
    "te": 3.5,
    "hi": 3.5,
    "ta": 3.5,
    "mixed": 3.5,
    "unknown": 3.0,
}


@dataclass
class DatasetQualityReport:
    """Comprehensive streaming quality metrics for a dataset directory or file."""

    target_path: str
    files_scanned: int
    total_documents: int
    total_characters: int
    total_words: int
    estimated_tokens: int
    token_estimation_method: str
    language_distribution: Dict[str, Dict[str, Any]]
    exact_duplicate_documents: int
    duplicate_percentage: float
    empty_or_corrupted_documents: int
    unusual_character_summary: Dict[str, int]
    size_bytes: int
    size_mb: float
    size_gb: float
    clean_text_bytes: int = 0
    clean_text_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path


class DatasetValidator:
    """Validates TXT/JSONL datasets in a single streaming pass with bounded memory."""

    def __init__(self, tokenizer: Optional[ORBITTokenizer] = None) -> None:
        self.tokenizer = tokenizer

    def _iter_docs_from_path(self, path: Path) -> Iterable[tuple[Optional[str], bool]]:
        """Yield (text, is_corrupted_or_empty) pairs lazily from .jsonl, .txt, or .md."""
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jsonl", ".txt", ".md"}
            )
        else:
            raise FileNotFoundError(f"Validation target not found: {path}")

        for f in files:
            suffix = f.suffix.lower()
            if suffix == ".jsonl":
                with f.open("rb") as fb:
                    for raw_line in fb:
                        if not raw_line.strip():
                            continue
                        try:
                            line_str = raw_line.decode("utf-8", errors="strict")
                            obj = json.loads(line_str)
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            yield None, True
                            continue
                        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                            yield None, True
                            continue
                        txt = obj["text"]
                        if not txt.strip():
                            yield None, True
                        else:
                            yield txt, False
            else:
                # Stream blank-line delimited paragraphs in .txt/.md
                buf: list[str] = []
                had_doc = False
                with f.open("rb") as fb:
                    for raw_line in fb:
                        try:
                            line_str = raw_line.decode("utf-8", errors="strict")
                        except UnicodeDecodeError:
                            buf.clear()
                            yield None, True
                            continue
                        if not line_str.strip():
                            if buf:
                                had_doc = True
                                yield "".join(buf).strip(), False
                                buf.clear()
                        else:
                            buf.append(line_str)
                    if buf:
                        had_doc = True
                        yield "".join(buf).strip(), False
                if not had_doc and f.stat().st_size == 0:
                    yield None, True

    def validate_path(self, target: str | Path) -> DatasetQualityReport:
        root = Path(target)
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = sorted(
                p
                for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jsonl", ".txt", ".md"}
            )
        else:
            raise FileNotFoundError(f"Validation path not found: {root}")

        size_bytes = sum(f.stat().st_size for f in files)
        total_text_bytes = 0
        total_docs = 0
        total_chars = 0
        total_words = 0
        est_tokens = 0
        empty_or_corrupted = 0
        dup_count = 0
        seen_hashes: set[bytes] = set()

        lang_docs: Counter[str] = Counter()
        lang_chars: Counter[str] = Counter()
        unusual_totals = Counter(
            replacement_chars=0,
            control_chars=0,
            private_use_chars=0,
            surrogate_chars=0,
            documents_with_unusual_chars=0,
        )

        for f in files:
            for text, is_bad in self._iter_docs_from_path(f):
                if is_bad or text is None:
                    empty_or_corrupted += 1
                    continue

                total_docs += 1
                c_len = len(text)
                total_chars += c_len
                total_words += len(text.split())

                h_key = bytes.fromhex(canonical_doc_hash(text, normalize=True))
                if h_key in seen_hashes:
                    dup_count += 1
                else:
                    seen_hashes.add(h_key)

                lang = analyze_language(text).language
                lang_docs[lang] += 1
                lang_chars[lang] += c_len

                utf8_len = len(text.encode("utf-8", errors="replace"))
                total_text_bytes += utf8_len
                if self.tokenizer is not None:
                    est_tokens += len(self.tokenizer.encode(text, parse_special_tokens=False))
                else:
                    bpt = _EST_BYTES_PER_TOKEN.get(lang, 3.5)
                    est_tokens += max(1, int(round(utf8_len / bpt)))

                u = detect_unusual_characters(text)
                unusual_totals["replacement_chars"] += u.replacement_chars
                unusual_totals["control_chars"] += u.control_chars
                unusual_totals["private_use_chars"] += u.private_use_chars
                unusual_totals["surrogate_chars"] += u.surrogate_chars
                if u.total_suspicious > 0:
                    unusual_totals["documents_with_unusual_chars"] += 1

        lang_dist: Dict[str, Dict[str, Any]] = {}
        for lang in sorted(lang_docs.keys()):
            lang_dist[lang] = {
                "documents": lang_docs[lang],
                "document_percent": round((lang_docs[lang] / total_docs) * 100.0, 2) if total_docs else 0.0,
                "characters": lang_chars[lang],
                "character_percent": round((lang_chars[lang] / total_chars) * 100.0, 2) if total_chars else 0.0,
            }

        dup_pct = round((dup_count / total_docs) * 100.0, 4) if total_docs else 0.0
        method = (
            f"exact_tokenizer({self.tokenizer.vocab_size})"
            if self.tokenizer is not None
            else "utf8_script_heuristic_estimate"
        )

        return DatasetQualityReport(
            target_path=str(root),
            files_scanned=len(files),
            total_documents=total_docs,
            total_characters=total_chars,
            total_words=total_words,
            estimated_tokens=est_tokens,
            token_estimation_method=method,
            language_distribution=lang_dist,
            exact_duplicate_documents=dup_count,
            duplicate_percentage=dup_pct,
            empty_or_corrupted_documents=empty_or_corrupted,
            unusual_character_summary=dict(unusual_totals),
            size_bytes=size_bytes,
            size_mb=round(size_bytes / (1024**2), 4),
            size_gb=round(size_bytes / (1024**3), 6),
            clean_text_bytes=total_text_bytes,
            clean_text_mb=round(total_text_bytes / (1024**2), 4),
        )
