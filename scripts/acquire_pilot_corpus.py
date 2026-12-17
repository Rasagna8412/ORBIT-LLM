"""Controlled incremental acquisition of ~400 MB clean multilingual pilot corpus.

Uses Hugging Face Hub HTTP range requests + selective Parquet row-group reads via
HfFileSystem and PyArrow without downloading complete multi-gigabyte shards.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.language import analyze_language, detect_unusual_characters
from orbit.data.manifest import DatasetManifest, DatasetSourceRecord
from orbit.data.validator import DatasetValidator

DEFAULT_HF_CACHE = Path(r"C:\Users\LOQ\hf_pilot_cache")

SOURCE_SPECS: List[Dict[str, Any]] = [
    # Stage 1: Wikimedia Wikipedia (rev b04c8d1ceb2f)
    {
        "group": "wikipedia",
        "dataset_id": "wiki_te_pilot",
        "dataset_name": "wikimedia/wikipedia",
        "config": "20231101.te",
        "revision": "b04c8d1ceb2f",
        "language": "te",
        "license": "cc-by-sa-3.0 OR gfdl",
        "target_text_mb": 35.0,
        "shards": [
            "20231101.te/train-00000-of-00002.parquet",
            "20231101.te/train-00001-of-00002.parquet",
        ],
        "columns": ["id", "url", "title", "text"],
        "text_col": "text",
        "id_col": "id",
        "out_rel": "te/wikipedia_te_pilot.jsonl",
    },
    {
        "group": "wikipedia",
        "dataset_id": "wiki_ta_pilot",
        "dataset_name": "wikimedia/wikipedia",
        "config": "20231101.ta",
        "revision": "b04c8d1ceb2f",
        "language": "ta",
        "license": "cc-by-sa-3.0 OR gfdl",
        "target_text_mb": 35.0,
        "shards": [
            "20231101.ta/train-00000-of-00002.parquet",
            "20231101.ta/train-00001-of-00002.parquet",
        ],
        "columns": ["id", "url", "title", "text"],
        "text_col": "text",
        "id_col": "id",
        "out_rel": "ta/wikipedia_ta_pilot.jsonl",
    },
    {
        "group": "wikipedia",
        "dataset_name": "wikimedia/wikipedia",
        "dataset_id": "wiki_hi_pilot",
        "config": "20231101.hi",
        "revision": "b04c8d1ceb2f",
        "language": "hi",
        "license": "cc-by-sa-3.0 OR gfdl",
        "target_text_mb": 50.0,
        "shards": [
            "20231101.hi/train-00000-of-00002.parquet",
            "20231101.hi/train-00001-of-00002.parquet",
        ],
        "columns": ["id", "url", "title", "text"],
        "text_col": "text",
        "id_col": "id",
        "out_rel": "hi/wikipedia_hi_pilot.jsonl",
    },
    {
        "group": "wikipedia",
        "dataset_id": "wiki_en_pilot",
        "dataset_name": "wikimedia/wikipedia",
        "config": "20231101.en",
        "revision": "b04c8d1ceb2f",
        "language": "en",
        "license": "cc-by-sa-3.0 OR gfdl",
        "target_text_mb": 40.0,
        "shards": [
            "20231101.en/train-00000-of-00041.parquet",
        ],
        "columns": ["id", "url", "title", "text"],
        "text_col": "text",
        "id_col": "id",
        "out_rel": "en/wikipedia_en_pilot.jsonl",
    },
    # Stage 2: AI4Bharat Sangraha — verified subsets ONLY (rev 8b813c3f62d3)
    {
        "group": "sangraha",
        "dataset_id": "sangraha_verified_te_pilot",
        "dataset_name": "ai4bharat/sangraha",
        "config": "verified/tel",
        "revision": "8b813c3f62d3",
        "language": "te",
        "license": "cc-by-4.0",
        "target_text_mb": 35.0,
        "shards": [
            "verified/tel/data-0.parquet",
            "verified/tel/data-1.parquet",
        ],
        "columns": ["doc_id", "type", "text"],
        "text_col": "text",
        "id_col": "doc_id",
        "out_rel": "te/sangraha_verified_te_pilot.jsonl",
    },
    {
        "group": "sangraha",
        "dataset_id": "sangraha_verified_ta_pilot",
        "dataset_name": "ai4bharat/sangraha",
        "config": "verified/tam",
        "revision": "8b813c3f62d3",
        "language": "ta",
        "license": "cc-by-4.0",
        "target_text_mb": 35.0,
        "shards": [
            "verified/tam/data-0.parquet",
            "verified/tam/data-1.parquet",
        ],
        "columns": ["doc_id", "type", "text"],
        "text_col": "text",
        "id_col": "doc_id",
        "out_rel": "ta/sangraha_verified_ta_pilot.jsonl",
    },
    {
        "group": "sangraha",
        "dataset_id": "sangraha_verified_hi_pilot",
        "dataset_name": "ai4bharat/sangraha",
        "config": "verified/hin",
        "revision": "8b813c3f62d3",
        "language": "hi",
        "license": "cc-by-4.0",
        "target_text_mb": 50.0,
        "shards": [
            "verified/hin/data-0.parquet",
            "verified/hin/data-1.parquet",
        ],
        "columns": ["doc_id", "type", "text"],
        "text_col": "text",
        "id_col": "doc_id",
        "out_rel": "hi/sangraha_verified_hi_pilot.jsonl",
    },
    {
        "group": "sangraha",
        "dataset_id": "sangraha_verified_en_pilot",
        "dataset_name": "ai4bharat/sangraha",
        "config": "verified/eng",
        "revision": "8b813c3f62d3",
        "language": "en",
        "license": "cc-by-4.0",
        "target_text_mb": 40.0,
        "shards": [
            "verified/eng/data-0.parquet",
        ],
        "columns": ["doc_id", "type", "text"],
        "text_col": "text",
        "id_col": "doc_id",
        "out_rel": "en/sangraha_verified_en_pilot.jsonl",
    },
    # Stage 3: FineWeb-Edu English-only (rev 87f09149ef47)
    {
        "group": "fineweb_edu",
        "dataset_id": "fineweb_edu_en_pilot",
        "dataset_name": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "revision": "87f09149ef47",
        "language": "en",
        "license": "odc-by",
        "target_text_mb": 80.0,
        "shards": [
            "sample/10BT/000_00000.parquet",
        ],
        "columns": ["id", "url", "dump", "date", "language_score", "score", "int_score", "text"],
        "text_col": "text",
        "id_col": "id",
        "out_rel": "en/fineweb_edu_en_pilot.jsonl",
    },
]


class _ByteCountingStream:
    """Wraps a seekable fsspec binary stream with 8 MiB chunking, retry, and byte counting."""

    def __init__(self, fs: HfFileSystem, hf_path: str, chunk_bytes: int = 8 * 1024 * 1024) -> None:
        self._fs = fs
        self._hf_path = hf_path
        self._chunk_bytes = chunk_bytes
        self._inner = fs.open(hf_path, "rb")
        self._pos = 0
        self.bytes_read = 0

    def _reopen_at_pos(self) -> None:
        try:
            self._inner.close()
        except Exception:
            pass
        self._inner = self._fs.open(self._hf_path, "rb")
        self._inner.seek(self._pos, 0)

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size < 0:
            parts: List[bytes] = []
            while True:
                chunk = self.read(self._chunk_bytes)
                if not chunk:
                    break
                parts.append(chunk)
            return b"".join(parts)

        buf = bytearray()
        remaining = size
        while remaining > 0:
            to_read = min(remaining, self._chunk_bytes)
            last_err: Optional[Exception] = None
            chunk = b""
            for attempt in range(5):
                try:
                    chunk = self._inner.read(to_read)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    self._reopen_at_pos()
            if last_err is not None:
                raise last_err
            if not chunk:
                break
            buf.extend(chunk)
            n = len(chunk)
            self._pos += n
            self.bytes_read += n
            remaining -= n
        return bytes(buf)

    def seek(self, offset: int, whence: int = 0) -> int:
        pos = self._inner.seek(offset, whence)
        self._pos = pos
        return pos

    def tell(self) -> int:
        return self._pos

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass
class SourceAcquisitionMetrics:
    dataset_id: str
    dataset_name: str
    config: str
    revision: str
    language: str
    license: str
    output_file: str
    target_text_mb: float
    exported_text_bytes: int
    exported_text_mb: float
    exported_jsonl_bytes: int
    exported_jsonl_mb: float
    http_bytes_transferred: int
    http_mb_transferred: float
    row_groups_read: int
    rows_scanned: int
    documents_accepted: int
    rejected_empty_or_short: int
    rejected_unusual_or_ocr_corrupt: int
    rejected_language_mismatch: int
    rejected_within_source_dup: int
    elapsed_seconds: float
    peak_rss_mb: float
    hf_cache_bytes_after: int
    c_drive_free_gb_after: float
    shards_touched: List[str]
    sample_documents: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _guard_resources(
    proc: psutil.Process,
    hf_cache_dir: Path,
    raw_dir: Path,
    min_free_gb: float = 48.0,
    max_added_gb: float = 4.0,
    max_rss_mb: float = 4096.0,
) -> float:
    disk = psutil.disk_usage("C:\\")
    free_gb = disk.free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Disk safety limit triggered: C: free {free_gb:.2f} GB < {min_free_gb:.2f} GB"
        )
    added_gb = (_dir_bytes(hf_cache_dir) + _dir_bytes(raw_dir)) / (1024**3)
    if added_gb > max_added_gb:
        raise RuntimeError(
            f"Acquisition disk budget exceeded: cache+raw={added_gb:.2f} GB > {max_added_gb:.2f} GB"
        )
    rss_mb = proc.memory_info().rss / (1024**2)
    if rss_mb > max_rss_mb:
        raise RuntimeError(f"RAM safety limit exceeded: RSS {rss_mb:.1f} MB > {max_rss_mb:.1f} MB")
    return rss_mb


def _passes_quality_gate(text: str, target_lang: str, min_chars: int = 80) -> tuple[bool, str]:
    if not isinstance(text, str):
        return False, "empty_or_short"
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False, "empty_or_short"

    # Reject UTF-8 replacement chars, control chars, PUA, or surrogates (OCR/encoding corruption)
    unusual = detect_unusual_characters(stripped)
    if unusual.total_suspicious > 0:
        return False, "unusual_or_ocr"

    # Script-block verification prevents non-Unicode legacy fonts (KrutiDev/Anu/Bamini) and foreign docs
    lang_info = analyze_language(stripped)
    if lang_info.total_script_chars == 0:
        return False, "lang_mismatch"

    target_ratio = lang_info.script_counts.get(target_lang, 0) / lang_info.total_script_chars
    if lang_info.language != target_lang and target_ratio < 0.65:
        return False, "lang_mismatch"

    return True, "ok"


def acquire_source(
    spec: Dict[str, Any],
    fs: HfFileSystem,
    raw_root: Path,
    hf_cache_dir: Path,
    proc: psutil.Process,
) -> SourceAcquisitionMetrics:
    # Enforce strict exclusion of synthetic / unverified Sangraha subsets
    if "sangraha" in spec["dataset_name"].lower():
        for shard in spec["shards"]:
            if not shard.startswith("verified/"):
                raise ValueError(f"Forbidden Sangraha shard outside verified/: {shard!r}")

    out_path = raw_root / spec["out_rel"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(spec["target_text_mb"] * 1024 * 1024)

    t0 = time.perf_counter()
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    exported_text_bytes = 0
    rows_scanned = 0
    docs_accepted = 0
    rej_empty = 0
    rej_unusual = 0
    rej_lang = 0
    rej_dup = 0
    row_groups_read = 0
    http_bytes_total = 0
    shards_touched: List[str] = []
    samples: List[Dict[str, Any]] = []
    seen_hashes: set[bytes] = set()

    text_col = spec["text_col"]
    id_col = spec["id_col"]
    meta_cols = [c for c in spec["columns"] if c not in {text_col, id_col}]

    with out_path.open("w", encoding="utf-8") as out_f:
        for shard_rel in spec["shards"]:
            if exported_text_bytes >= target_bytes:
                break
            hf_path = f"datasets/{spec['dataset_name']}@{spec['revision']}/{shard_rel}"
            shards_touched.append(shard_rel)
            source_url = (
                f"https://huggingface.co/datasets/{spec['dataset_name']}/blob/"
                f"{spec['revision']}/{shard_rel}"
            )

            counted = _ByteCountingStream(fs, hf_path)
            try:
                pf = pq.ParquetFile(counted)
                available_cols = set(pf.schema_arrow.names)
                read_cols = [c for c in spec["columns"] if c in available_cols]
                shard_meta_cols = [c for c in meta_cols if c in available_cols]
                if text_col not in available_cols or id_col not in available_cols:
                    raise KeyError(
                        f"Required column missing in {hf_path}; schema={sorted(available_cols)}"
                    )

                for rg_idx in range(pf.num_row_groups):
                    if exported_text_bytes >= target_bytes:
                        break
                    rss_now = _guard_resources(proc, hf_cache_dir, raw_root)
                    if rss_now > peak_rss_mb:
                        peak_rss_mb = rss_now

                    table = pf.read_row_group(rg_idx, columns=read_cols)
                    row_groups_read += 1
                    col_data = {name: table[name].to_pylist() for name in read_cols}
                    num_rows = len(col_data[text_col])

                    for i in range(num_rows):
                        rows_scanned += 1
                        txt = col_data[text_col][i]
                        ok, reason = _passes_quality_gate(txt, spec["language"])
                        if not ok:
                            if reason == "empty_or_short":
                                rej_empty += 1
                            elif reason == "unusual_or_ocr":
                                rej_unusual += 1
                            else:
                                rej_lang += 1
                            continue

                        clean_txt = txt.strip()
                        h = hashlib.sha256(clean_txt.encode("utf-8")).digest()[:8]
                        if h in seen_hashes:
                            rej_dup += 1
                            continue
                        seen_hashes.add(h)

                        raw_id = col_data[id_col][i]
                        doc_id = str(raw_id) if raw_id is not None else f"{spec['dataset_id']}:{rows_scanned}"
                        src_meta = {mc: col_data[mc][i] for mc in shard_meta_cols if col_data[mc][i] is not None}

                        record = {
                            "doc_id": doc_id,
                            "text": clean_txt,
                            "dataset_name": spec["dataset_name"],
                            "original_source": source_url,
                            "dataset_revision": spec["revision"],
                            "language": spec["language"],
                            "license": spec["license"],
                            "source_metadata": src_meta,
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        exported_text_bytes += len(clean_txt.encode("utf-8"))
                        docs_accepted += 1

                        if len(samples) < 2:
                            samples.append(
                                {
                                    "doc_id": doc_id,
                                    "chars": len(clean_txt),
                                    "preview": clean_txt[:220],
                                    "source_metadata": src_meta,
                                }
                            )

                        if exported_text_bytes >= target_bytes:
                            break

                    del table, col_data
                    gc.collect()

                http_bytes_total += counted.bytes_read
            finally:
                counted.close()

    elapsed = round(time.perf_counter() - t0, 3)
    rss_end = proc.memory_info().rss / (1024**2)
    peak_rss_mb = max(peak_rss_mb, rss_end)
    jsonl_bytes = out_path.stat().st_size
    cache_bytes = _dir_bytes(hf_cache_dir)
    free_gb = psutil.disk_usage("C:\\").free / (1024**3)

    return SourceAcquisitionMetrics(
        dataset_id=spec["dataset_id"],
        dataset_name=spec["dataset_name"],
        config=spec["config"],
        revision=spec["revision"],
        language=spec["language"],
        license=spec["license"],
        output_file=str(out_path.relative_to(PROJECT_ROOT)),
        target_text_mb=spec["target_text_mb"],
        exported_text_bytes=exported_text_bytes,
        exported_text_mb=round(exported_text_bytes / (1024**2), 3),
        exported_jsonl_bytes=jsonl_bytes,
        exported_jsonl_mb=round(jsonl_bytes / (1024**2), 3),
        http_bytes_transferred=http_bytes_total,
        http_mb_transferred=round(http_bytes_total / (1024**2), 3),
        row_groups_read=row_groups_read,
        rows_scanned=rows_scanned,
        documents_accepted=docs_accepted,
        rejected_empty_or_short=rej_empty,
        rejected_unusual_or_ocr_corrupt=rej_unusual,
        rejected_language_mismatch=rej_lang,
        rejected_within_source_dup=rej_dup,
        elapsed_seconds=elapsed,
        peak_rss_mb=round(peak_rss_mb, 2),
        hf_cache_bytes_after=cache_bytes,
        c_drive_free_gb_after=round(free_gb, 3),
        shards_touched=shards_touched,
        sample_documents=samples,
    )


def _save_state(
    existing_metrics: Dict[str, Any],
    raw_root: Path,
    manifests_dir: Path,
    hf_cache: Path,
) -> Dict[str, Any]:
    report_path = manifests_dir / "pilot_acquisition_report.json"
    manifest_path = manifests_dir / "pilot_corpus_manifest.json"

    validator = DatasetValidator()
    lang_reports: Dict[str, Any] = {}
    for lang in ("en", "hi", "te", "ta"):
        lang_dir = raw_root / lang
        jsonl_files = list(lang_dir.glob("*.jsonl"))
        if jsonl_files:
            lang_reports[lang] = validator.validate_path(lang_dir).to_dict()

    manifest = DatasetManifest(
        description="ORBIT-LLM Phase 10 controlled multilingual pilot corpus manifest (en/hi/te/ta).",
        sources=[
            DatasetSourceRecord(
                dataset_id=s["dataset_id"],
                name=f"{s['dataset_name']} ({s['config']})",
                language=s["language"],
                source_url_or_origin=f"https://huggingface.co/datasets/{s['dataset_name']}@{s['revision']}",
                license=s["license"],
                format="jsonl",
                relative_path=s["out_rel"],
                text_field="text",
                description=f"Controlled row-group streamed slice (~{s['target_text_mb']} MB target clean text).",
                date_added="2026-12-17",
            )
            for s in SOURCE_SPECS
            if s["dataset_id"] in existing_metrics
        ],
    )
    manifest.save(manifest_path)

    all_sources = [existing_metrics[s["dataset_id"]] for s in SOURCE_SPECS if s["dataset_id"] in existing_metrics]
    total_text_mb = round(sum(x["exported_text_bytes"] for x in all_sources) / (1024**2), 3)
    total_jsonl_mb = round(sum(x["exported_jsonl_bytes"] for x in all_sources) / (1024**2), 3)
    total_http_mb = round(sum(x["http_bytes_transferred"] for x in all_sources) / (1024**2), 3)
    total_docs = sum(x["documents_accepted"] for x in all_sources)

    full_report = {
        "totals": {
            "sources_acquired": len(all_sources),
            "total_documents": total_docs,
            "total_exported_text_mb": total_text_mb,
            "total_exported_jsonl_mb": total_jsonl_mb,
            "total_http_mb_transferred": total_http_mb,
            "hf_cache_bytes": _dir_bytes(hf_cache),
            "c_drive_free_gb": round(psutil.disk_usage("C:\\").free / (1024**3), 3),
        },
        "sources": all_sources,
        "per_language_validation": lang_reports,
    }
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return full_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled incremental ORBIT-LLM pilot dataset acquisition.")
    parser.add_argument(
        "--group",
        type=str,
        default="all",
        choices=["wikipedia", "sangraha", "fineweb_edu", "all"],
        help="Acquisition stage group to execute.",
    )
    parser.add_argument(
        "--ids",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit dataset_id list to acquire.",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=DEFAULT_HF_CACHE,
        help="Isolated HF_HOME cache directory.",
    )
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(args.hf_cache)
    args.hf_cache.mkdir(parents=True, exist_ok=True)
    raw_root = PROJECT_ROOT / "data" / "raw"
    manifests_dir = PROJECT_ROOT / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    report_path = manifests_dir / "pilot_acquisition_report.json"

    existing_metrics: Dict[str, Any] = {}
    if report_path.is_file():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        for item in prev.get("sources", []):
            existing_metrics[item["dataset_id"]] = item

    proc = psutil.Process(os.getpid())
    _guard_resources(proc, args.hf_cache, raw_root, min_free_gb=55.0 if not existing_metrics else 48.0)

    fs = HfFileSystem()
    if args.ids:
        id_set = set(args.ids)
        selected = [s for s in SOURCE_SPECS if s["dataset_id"] in id_set]
    else:
        selected = [s for s in SOURCE_SPECS if args.group == "all" or s["group"] == args.group]

    full_report: Dict[str, Any] = {}
    for spec in selected:
        print(f"--- Acquiring {spec['dataset_id']} ({spec['dataset_name']} / {spec['config']}) target={spec['target_text_mb']} MB ---")
        m = acquire_source(spec, fs, raw_root, args.hf_cache, proc)
        existing_metrics[m.dataset_id] = m.to_dict()
        print(
            f"    exported={m.exported_text_mb} MB text ({m.exported_jsonl_mb} MB JSONL) | "
            f"http={m.http_mb_transferred} MB | docs={m.documents_accepted} | "
            f"rejected(short={m.rejected_empty_or_short}, ocr={m.rejected_unusual_or_ocr_corrupt}, lang={m.rejected_language_mismatch}, dup={m.rejected_within_source_dup}) | "
            f"rss_peak={m.peak_rss_mb} MB | free_C={m.c_drive_free_gb_after} GB | time={m.elapsed_seconds}s"
        )
        full_report = _save_state(existing_metrics, raw_root, manifests_dir, args.hf_cache)

    print(f"\nSaved manifest -> {manifests_dir / 'pilot_corpus_manifest.json'}")
    print(f"Saved report   -> {report_path}")
    print(json.dumps(full_report.get("totals", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
