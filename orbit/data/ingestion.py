"""Streaming multilingual document ingestion with encoding detection and corruption reporting."""

from __future__ import annotations

import codecs
import csv
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from orbit.data.manifest import DatasetSourceRecord


@dataclass
class RawDocument:
    """A single streamed document record with source and encoding provenance."""

    doc_id: str
    text: str
    source_id: str
    license: str
    source_origin: str
    declared_language: str
    source_path: str
    detected_encoding: str
    encoding_warning: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    dataset_name: str = ""
    dataset_revision: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EncodingIssue:
    """Record of an encoding error, fallback, or malformed record during ingestion."""

    file_path: str
    line_or_offset: str
    issue_type: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IngestionStats:
    """Summary counters collected during streaming ingestion."""

    files_processed: int = 0
    documents_yielded: int = 0
    empty_documents: int = 0
    corrupted_documents: int = 0
    encoding_issues: List[EncodingIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files_processed": self.files_processed,
            "documents_yielded": self.documents_yielded,
            "empty_documents": self.empty_documents,
            "corrupted_documents": self.corrupted_documents,
            "encoding_issues": [e.to_dict() for e in self.encoding_issues],
        }


def detect_file_encoding(file_path: Path) -> str:
    """Inspect BOM / initial bytes to detect UTF-8, UTF-8-SIG, or UTF-16 encoding."""
    with file_path.open("rb") as fb:
        head = fb.read(4)
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if head.startswith(codecs.BOM_UTF16_LE) or head.startswith(codecs.BOM_UTF16_BE):
        return "utf-16"
    return "utf-8"


def _decode_raw_line(
    raw_bytes: bytes,
    primary_encoding: str,
    allow_fallback: bool,
    file_path: str,
    line_num: int,
    stats: IngestionStats,
) -> tuple[Optional[str], Optional[str]]:
    """Decode one binary line strictly first; record encoding issues or fallback warnings."""
    try:
        return raw_bytes.decode(primary_encoding, errors="strict"), None
    except UnicodeDecodeError as exc:
        if not allow_fallback:
            stats.corrupted_documents += 1
            stats.encoding_issues.append(
                EncodingIssue(
                    file_path=file_path,
                    line_or_offset=f"line {line_num}",
                    issue_type="utf8_decode_error",
                    detail=str(exc),
                )
            )
            return None, None
        decoded = raw_bytes.decode("utf-8", errors="replace")
        warn = f"UTF-8 decode fallback with replacement at line {line_num}: {exc}"
        stats.encoding_issues.append(
            EncodingIssue(
                file_path=file_path,
                line_or_offset=f"line {line_num}",
                issue_type="utf8_replacement_fallback",
                detail=str(exc),
            )
        )
        return decoded, warn


class StreamingDataIngestor:
    """Streams TXT, MD, JSONL, CSV, and TSV files without loading full files into RAM."""

    def __init__(
        self,
        txt_split_mode: str = "blankline",
        max_stream_doc_chars: int = 500_000,
        encoding_fallback: bool = False,
        default_text_field: str = "text",
    ) -> None:
        if txt_split_mode not in {"blankline", "line", "file"}:
            raise ValueError(
                f"txt_split_mode must be 'blankline', 'line', or 'file', got {txt_split_mode!r}"
            )
        self.txt_split_mode = txt_split_mode
        self.max_stream_doc_chars = max_stream_doc_chars
        self.encoding_fallback = encoding_fallback
        self.default_text_field = default_text_field

    def stream_file(
        self,
        file_path: str | Path,
        source: DatasetSourceRecord,
        stats: Optional[IngestionStats] = None,
    ) -> Iterator[RawDocument]:
        """Yield RawDocument objects one at a time from a verified dataset file."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        tracker = stats if stats is not None else IngestionStats()
        tracker.files_processed += 1
        fmt = path.suffix.lstrip(".").lower() or source.format
        enc = detect_file_encoding(path)

        if fmt in {"txt", "md"}:
            yield from self._stream_text_file(path, source, enc, tracker)
        elif fmt == "jsonl":
            yield from self._stream_jsonl_file(path, source, enc, tracker)
        elif fmt in {"csv", "tsv"}:
            delimiter = "\t" if fmt == "tsv" else ","
            yield from self._stream_delimited_file(path, source, enc, delimiter, tracker)
        else:
            raise ValueError(f"Unsupported file extension {path.suffix!r} for {path}")

    def _stream_text_file(
        self,
        path: Path,
        source: DatasetSourceRecord,
        encoding: str,
        stats: IngestionStats,
    ) -> Iterator[RawDocument]:
        doc_idx = 0
        buf: List[str] = []
        buf_chars = 0
        had_warning: Optional[str] = None

        def _emit_buffer() -> Optional[RawDocument]:
            nonlocal doc_idx, buf, buf_chars, had_warning
            text = "".join(buf)
            buf.clear()
            buf_chars = 0
            warn = had_warning
            had_warning = None
            if not text.strip():
                stats.empty_documents += 1
                return None
            doc_idx += 1
            stats.documents_yielded += 1
            return RawDocument(
                doc_id=f"{source.dataset_id}:{path.name}:{doc_idx}",
                text=text,
                source_id=source.dataset_id,
                license=source.license,
                source_origin=source.source_url_or_origin,
                declared_language=source.language,
                source_path=str(path),
                detected_encoding=encoding,
                encoding_warning=warn,
                dataset_name=source.name,
            )

        with path.open("rb") as fb:
            for line_num, raw_line in enumerate(fb, start=1):
                if line_num == 1 and encoding == "utf-8-sig" and raw_line.startswith(codecs.BOM_UTF8):
                    raw_line = raw_line[len(codecs.BOM_UTF8) :]
                    decode_enc = "utf-8"
                else:
                    decode_enc = "utf-8" if encoding == "utf-8-sig" else encoding

                line_str, warn = _decode_raw_line(
                    raw_line,
                    decode_enc,
                    self.encoding_fallback,
                    str(path),
                    line_num,
                    stats,
                )
                if line_str is None:
                    # Drop buffered incomplete chunk on strict encoding corruption
                    buf.clear()
                    buf_chars = 0
                    continue
                if warn:
                    had_warning = warn

                if self.txt_split_mode == "line":
                    if not line_str.strip():
                        stats.empty_documents += 1
                        continue
                    doc_idx += 1
                    stats.documents_yielded += 1
                    yield RawDocument(
                        doc_id=f"{source.dataset_id}:{path.name}:{doc_idx}",
                        text=line_str.rstrip("\r\n"),
                        source_id=source.dataset_id,
                        license=source.license,
                        source_origin=source.source_url_or_origin,
                        declared_language=source.language,
                        source_path=str(path),
                        detected_encoding=encoding,
                        encoding_warning=warn,
                        dataset_name=source.name,
                    )
                elif self.txt_split_mode == "blankline":
                    if not line_str.strip():
                        if buf:
                            doc = _emit_buffer()
                            if doc is not None:
                                yield doc
                        continue
                    buf.append(line_str)
                    buf_chars += len(line_str)
                    if buf_chars >= self.max_stream_doc_chars:
                        doc = _emit_buffer()
                        if doc is not None:
                            yield doc
                else:  # "file" mode, bounded by max_stream_doc_chars
                    buf.append(line_str)
                    buf_chars += len(line_str)
                    if buf_chars >= self.max_stream_doc_chars:
                        doc = _emit_buffer()
                        if doc is not None:
                            yield doc

        if buf:
            doc = _emit_buffer()
            if doc is not None:
                yield doc
        elif doc_idx == 0 and stats.empty_documents == 0 and stats.corrupted_documents == 0:
            stats.empty_documents += 1

    def _stream_jsonl_file(
        self,
        path: Path,
        source: DatasetSourceRecord,
        encoding: str,
        stats: IngestionStats,
    ) -> Iterator[RawDocument]:
        text_key = source.text_field or self.default_text_field
        with path.open("rb") as fb:
            for line_num, raw_line in enumerate(fb, start=1):
                if not raw_line.strip():
                    continue
                decode_enc = "utf-8" if encoding == "utf-8-sig" else encoding
                if line_num == 1 and encoding == "utf-8-sig" and raw_line.startswith(codecs.BOM_UTF8):
                    raw_line = raw_line[len(codecs.BOM_UTF8) :]

                line_str, warn = _decode_raw_line(
                    raw_line,
                    decode_enc,
                    self.encoding_fallback,
                    str(path),
                    line_num,
                    stats,
                )
                if line_str is None:
                    continue

                try:
                    obj = json.loads(line_str)
                except json.JSONDecodeError as exc:
                    stats.corrupted_documents += 1
                    stats.encoding_issues.append(
                        EncodingIssue(
                            file_path=str(path),
                            line_or_offset=f"line {line_num}",
                            issue_type="json_parse_error",
                            detail=str(exc),
                        )
                    )
                    continue

                if not isinstance(obj, dict) or text_key not in obj:
                    stats.corrupted_documents += 1
                    stats.encoding_issues.append(
                        EncodingIssue(
                            file_path=str(path),
                            line_or_offset=f"line {line_num}",
                            issue_type="missing_text_field",
                            detail=f"Expected dict containing key {text_key!r}",
                        )
                    )
                    continue

                val = obj.get(text_key)
                if not isinstance(val, str) or not val.strip():
                    stats.empty_documents += 1
                    continue

                raw_doc_id = obj.get("doc_id")
                if raw_doc_id is None or not str(raw_doc_id).strip():
                    raw_doc_id = obj.get("id")
                doc_id = (
                    str(raw_doc_id)
                    if raw_doc_id is not None and str(raw_doc_id).strip()
                    else f"{source.dataset_id}:{path.name}:{line_num}"
                )
                lang = str(obj.get("language") or source.language)
                doc_origin = str(obj.get("original_source") or source.source_url_or_origin)
                doc_dataset_name = str(obj.get("dataset_name") or source.name)
                doc_revision = str(obj.get("dataset_revision") or "")
                doc_license = str(obj.get("license") or source.license)

                raw_src_meta = obj.get("source_metadata")
                preserved_meta: Dict[str, Any] = (
                    dict(raw_src_meta) if isinstance(raw_src_meta, dict) else {}
                )
                reserved = {
                    text_key,
                    "doc_id",
                    "id",
                    "language",
                    "dataset_name",
                    "original_source",
                    "dataset_revision",
                    "license",
                    "source_metadata",
                }
                for k, v in obj.items():
                    if k not in reserved:
                        preserved_meta[k] = v

                stats.documents_yielded += 1
                yield RawDocument(
                    doc_id=doc_id,
                    text=val,
                    source_id=source.dataset_id,
                    license=doc_license,
                    source_origin=doc_origin,
                    declared_language=lang,
                    source_path=str(path),
                    detected_encoding=encoding,
                    encoding_warning=warn,
                    metadata=preserved_meta,
                    dataset_name=doc_dataset_name,
                    dataset_revision=doc_revision,
                )

    def _stream_delimited_file(
        self,
        path: Path,
        source: DatasetSourceRecord,
        encoding: str,
        delimiter: str,
        stats: IngestionStats,
    ) -> Iterator[RawDocument]:
        text_key = source.text_field or self.default_text_field
        with path.open("rb") as fb:
            raw_wrapper = io.TextIOWrapper(
                fb,
                encoding=encoding,
                errors="replace" if self.encoding_fallback else "strict",
                newline="",
            )
            reader = csv.DictReader(raw_wrapper, delimiter=delimiter)
            row_num = 1
            while True:
                try:
                    row = next(reader)
                    row_num += 1
                except StopIteration:
                    break
                except (UnicodeDecodeError, csv.Error) as exc:
                    stats.corrupted_documents += 1
                    stats.encoding_issues.append(
                        EncodingIssue(
                            file_path=str(path),
                            line_or_offset=f"row {row_num}",
                            issue_type="csv_or_encoding_error",
                            detail=str(exc),
                        )
                    )
                    break

                val = row.get(text_key)
                if not isinstance(val, str) or not val.strip():
                    stats.empty_documents += 1
                    continue
                stats.documents_yielded += 1
                yield RawDocument(
                    doc_id=f"{source.dataset_id}:{path.name}:{row_num}",
                    text=val,
                    source_id=source.dataset_id,
                    license=source.license,
                    source_origin=source.source_url_or_origin,
                    declared_language=str(row.get("language") or source.language),
                    source_path=str(path),
                    detected_encoding=encoding,
                    encoding_warning=None,
                    dataset_name=source.name,
                )
