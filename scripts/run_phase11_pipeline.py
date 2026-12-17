"""Phase 11 — Cross-source cleaning, deduplication, splitting, and integrity verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.deduplication import canonical_doc_hash
from orbit.data.language import analyze_language, detect_unusual_characters
from orbit.data.pipeline import run_dataset_pipeline
from orbit.data.validator import DatasetValidator


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_directory_hashes(dirs: Iterable[Path], exclude_names: Set[str] | None = None) -> Dict[str, str]:
    excluded = exclude_names or set()
    snap: Dict[str, str] = {}
    for root_dir in dirs:
        if not root_dir.exists():
            continue
        for p in sorted(root_dir.rglob("*")):
            if p.is_file() and p.name != ".gitkeep" and p.name not in excluded:
                rel = str(p.relative_to(PROJECT_ROOT))
                snap[rel] = _sha256_file(p)
    return snap


def inspect_jsonl_tree(root_dir: Path, require_doc_hash: bool) -> Dict[str, Any]:
    """Validate UTF-8, provenance preservation, scripts, and collect per-language metrics."""
    files = sorted(p for p in root_dir.rglob("*.jsonl") if p.is_file())
    utf8_errors = 0
    json_errors = 0
    empty_docs = 0
    missing_provenance = 0
    unusual_totals = Counter(
        replacement_chars=0,
        control_chars=0,
        private_use_chars=0,
        surrogate_chars=0,
        documents_with_unusual_chars=0,
    )

    total_docs = 0
    total_chars = 0
    total_words = 0
    total_text_bytes = 0
    total_jsonl_bytes = sum(f.stat().st_size for f in files)

    by_declared: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "documents": 0,
            "characters": 0,
            "words": 0,
            "text_bytes": 0,
            "unusual_char_docs": 0,
            "target_script_chars": 0,
            "total_script_chars": 0,
            "detected_breakdown": Counter(),
        }
    )
    by_detected: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "documents": 0,
            "characters": 0,
            "words": 0,
            "text_bytes": 0,
            "unusual_char_docs": 0,
            "total_script_chars": 0,
        }
    )
    by_source: Counter[str] = Counter()

    text_sha_set: Set[str] = set()
    norm_hash_set: Set[str] = set()
    src_docid_set: Set[Tuple[str, str]] = set()
    required_fields = (
        "doc_id",
        "text",
        "source_id",
        "dataset_name",
        "dataset_revision",
        "source_origin",
        "license",
        "declared_language",
        "detected_language",
    )

    for fp in files:
        with fp.open("rb") as fb:
            for raw_line in fb:
                if not raw_line.strip():
                    continue
                try:
                    line = raw_line.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    utf8_errors += 1
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    json_errors += 1
                    continue

                txt = rec.get("text")
                if not isinstance(txt, str) or not txt.strip():
                    empty_docs += 1
                    continue

                total_docs += 1
                txt_bytes = len(txt.encode("utf-8"))
                c_len = len(txt)
                w_len = len(txt.split())
                total_text_bytes += txt_bytes
                total_chars += c_len
                total_words += w_len

                missing = any(
                    k not in rec or rec[k] is None or (isinstance(rec[k], str) and not rec[k].strip())
                    for k in required_fields
                )
                if "source_metadata" not in rec or not isinstance(rec["source_metadata"], dict):
                    missing = True
                if require_doc_hash and not str(rec.get("doc_hash", "")).strip():
                    missing = True
                if missing:
                    missing_provenance += 1

                u = detect_unusual_characters(txt)
                unusual_totals["replacement_chars"] += u.replacement_chars
                unusual_totals["control_chars"] += u.control_chars
                unusual_totals["private_use_chars"] += u.private_use_chars
                unusual_totals["surrogate_chars"] += u.surrogate_chars
                if u.total_suspicious > 0:
                    unusual_totals["documents_with_unusual_chars"] += 1

                dec_lang = str(rec.get("declared_language", "unknown"))
                lang_analysis = analyze_language(txt)
                det_lang = lang_analysis.language
                by_source[str(rec.get("source_id", "unknown"))] += 1

                d_bucket = by_declared[dec_lang]
                d_bucket["documents"] += 1
                d_bucket["characters"] += c_len
                d_bucket["words"] += w_len
                d_bucket["text_bytes"] += txt_bytes
                d_bucket["unusual_char_docs"] += 1 if u.total_suspicious > 0 else 0
                d_bucket["target_script_chars"] += lang_analysis.script_counts.get(dec_lang, 0)
                d_bucket["total_script_chars"] += lang_analysis.total_script_chars
                d_bucket["detected_breakdown"][det_lang] += 1

                t_bucket = by_detected[det_lang]
                t_bucket["documents"] += 1
                t_bucket["characters"] += c_len
                t_bucket["words"] += w_len
                t_bucket["text_bytes"] += txt_bytes
                t_bucket["unusual_char_docs"] += 1 if u.total_suspicious > 0 else 0
                t_bucket["total_script_chars"] += lang_analysis.total_script_chars

                text_sha_set.add(hashlib.sha256(txt.encode("utf-8")).hexdigest())
                norm_hash_set.add(str(rec.get("doc_hash") or canonical_doc_hash(txt, normalize=True)))
                src_docid_set.add((str(rec.get("source_id")), str(rec.get("doc_id"))))

    declared_summary = {
        k: {
            "documents": v["documents"],
            "document_percent": round((v["documents"] / total_docs) * 100.0, 2) if total_docs else 0.0,
            "characters": v["characters"],
            "words": v["words"],
            "clean_text_bytes": v["text_bytes"],
            "clean_text_mb": round(v["text_bytes"] / (1024**2), 3),
            "clean_text_percent": round((v["text_bytes"] / total_text_bytes) * 100.0, 2) if total_text_bytes else 0.0,
            "unusual_char_docs": v["unusual_char_docs"],
            "target_script_ratio": round(v["target_script_chars"] / v["total_script_chars"], 4)
            if v["total_script_chars"]
            else 0.0,
            "detected_breakdown": dict(sorted(v["detected_breakdown"].items())),
        }
        for k, v in sorted(by_declared.items())
    }
    detected_summary = {
        k: {
            "documents": v["documents"],
            "document_percent": round((v["documents"] / total_docs) * 100.0, 2) if total_docs else 0.0,
            "characters": v["characters"],
            "words": v["words"],
            "clean_text_bytes": v["text_bytes"],
            "clean_text_mb": round(v["text_bytes"] / (1024**2), 3),
            "clean_text_percent": round((v["text_bytes"] / total_text_bytes) * 100.0, 2) if total_text_bytes else 0.0,
            "unusual_char_docs": v["unusual_char_docs"],
        }
        for k, v in sorted(by_detected.items())
    }

    return {
        "files": [str(f.relative_to(PROJECT_ROOT)) for f in files],
        "total_documents": total_docs,
        "total_characters": total_chars,
        "total_words": total_words,
        "clean_text_bytes": total_text_bytes,
        "clean_text_mb": round(total_text_bytes / (1024**2), 3),
        "jsonl_bytes": total_jsonl_bytes,
        "jsonl_mb": round(total_jsonl_bytes / (1024**2), 3),
        "utf8_decode_errors": utf8_errors,
        "json_parse_errors": json_errors,
        "empty_documents": empty_docs,
        "missing_provenance_records": missing_provenance,
        "unusual_character_summary": dict(unusual_totals),
        "by_declared_language": declared_summary,
        "by_detected_language": detected_summary,
        "by_source": dict(sorted(by_source.items())),
        "_text_sha_set": text_sha_set,
        "_norm_hash_set": norm_hash_set,
        "_src_docid_set": src_docid_set,
    }


def _clean_stale_outputs(dirs: Iterable[Path]) -> None:
    for d in dirs:
        if d.exists():
            for p in d.rglob("*.jsonl"):
                if p.is_file():
                    p.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 11 corpus pipeline and validation.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "pilot_corpus_manifest.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset_phase11_config.json",
    )
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    raw_dir = args.data_root / "raw"
    cleaned_dir = args.data_root / "cleaned"
    dedup_dir = args.data_root / "deduplicated"
    train_dir = args.data_root / "training"
    val_dir = args.data_root / "validation"
    manifests_dir = args.data_root / "manifests"

    protected_dirs = [raw_dir, PROJECT_ROOT / "checkpoints", PROJECT_ROOT / "configs"]
    hashes_before = snapshot_directory_hashes(protected_dirs)

    _clean_stale_outputs([cleaned_dir, dedup_dir, train_dir, val_dir])

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)
    stop_mon = threading.Event()

    def _mon() -> None:
        nonlocal peak_rss_mb
        while not stop_mon.is_set():
            rss = proc.memory_info().rss / (1024**2)
            if rss > peak_rss_mb:
                peak_rss_mb = rss
            stop_mon.wait(0.25)

    mon_thread = threading.Thread(target=_mon, daemon=True)
    mon_thread.start()
    t0 = time.perf_counter()
    try:
        summary = run_dataset_pipeline(
            manifest_path=args.manifest,
            raw_root=raw_dir,
            cleaned_root=cleaned_dir,
            dedup_root=dedup_dir,
            train_dir=train_dir,
            val_dir=val_dir,
            manifests_dir=manifests_dir,
            config=cfg,
        )
    finally:
        stop_mon.set()
        mon_thread.join(timeout=2)

    pipeline_seconds = round(time.perf_counter() - t0, 3)

    # Validate each language folder separately + splits
    validator = DatasetValidator()
    per_dir_validation: Dict[str, Any] = {}
    for stage_name, stage_dir in (("cleaned", cleaned_dir), ("deduplicated", dedup_dir)):
        stage_reports: Dict[str, Any] = {}
        for lang_sub in ("en", "hi", "te", "ta", "mixed"):
            sub_path = stage_dir / lang_sub
            if any(sub_path.glob("*.jsonl")):
                stage_reports[lang_sub] = validator.validate_path(sub_path).to_dict()
        per_dir_validation[stage_name] = stage_reports

    train_inspect = inspect_jsonl_tree(train_dir, require_doc_hash=True)
    val_inspect = inspect_jsonl_tree(val_dir, require_doc_hash=True)
    cleaned_inspect = inspect_jsonl_tree(cleaned_dir, require_doc_hash=False)
    dedup_inspect = inspect_jsonl_tree(dedup_dir, require_doc_hash=True)

    raw_text_overlap = len(train_inspect["_text_sha_set"] & val_inspect["_text_sha_set"])
    norm_hash_overlap = len(train_inspect["_norm_hash_set"] & val_inspect["_norm_hash_set"])
    src_docid_overlap = len(train_inspect["_src_docid_set"] & val_inspect["_src_docid_set"])

    for d in (train_inspect, val_inspect, cleaned_inspect, dedup_inspect):
        d.pop("_text_sha_set", None)
        d.pop("_norm_hash_set", None)
        d.pop("_src_docid_set", None)

    hashes_after = snapshot_directory_hashes(protected_dirs)
    hash_mismatches = [
        k for k in set(hashes_before) | set(hashes_after) if hashes_before.get(k) != hashes_after.get(k)
    ]

    peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)
    final_peak_rss_mb = round(max(peak_rss_mb, summary.peak_rss_mb), 2)

    phase11_report = {
        "phase": "phase_11_validation",
        "config_path": str(args.config.relative_to(PROJECT_ROOT)),
        "manifest_path": str(args.manifest.relative_to(PROJECT_ROOT)),
        "execution": {
            "pipeline_elapsed_seconds": pipeline_seconds,
            "polled_peak_rss_mb": final_peak_rss_mb,
            "os_peak_working_set_mb": peak_wset_mb,
            "c_drive_free_gb": round(psutil.disk_usage("C:\\").free / (1024**3), 3),
        },
        "counts_summary": {
            "original_documents": summary.ingestion["documents_yielded"],
            "cleaning_dropped_empty_or_short": summary.cleaning["dropped_empty_or_short"],
            "cleaning_dropped_too_long": summary.cleaning["dropped_too_long"],
            "cleaning_dropped_corrupted_chars": summary.cleaning["dropped_corrupted_chars"],
            "cleaned_documents": summary.cleaning["kept_documents"],
            "exact_duplicates_removed": summary.deduplication["exact_duplicates_removed"],
            "near_duplicate_candidates_checked": summary.deduplication["near_duplicate_candidates_checked"],
            "near_duplicate_candidates_preserved": summary.deduplication["near_duplicate_candidates_preserved"],
            "near_duplicates_removed": summary.deduplication["near_duplicates_removed"],
            "final_deduplicated_documents": summary.deduplication["unique_kept"],
            "final_clean_text_bytes": dedup_inspect["clean_text_bytes"],
            "final_clean_text_mb": dedup_inspect["clean_text_mb"],
            "final_dedup_jsonl_mb": dedup_inspect["jsonl_mb"],
            "training_documents": summary.split["train_documents"],
            "validation_documents": summary.split["val_documents"],
        },
        "overlap_checks": {
            "splitter_doc_hash_overlap": summary.split["leakage_overlap_count"],
            "full_raw_text_sha256_overlap": raw_text_overlap,
            "full_normalized_hash_overlap": norm_hash_overlap,
            "source_id_doc_id_overlap": src_docid_overlap,
        },
        "integrity_checks": {
            "protected_files_checked": len(hashes_before),
            "protected_files_mismatch_count": len(hash_mismatches),
            "protected_file_mismatches": hash_mismatches,
            "protected_sha256_baseline": hashes_before,
        },
        "cleaned_inspection": cleaned_inspect,
        "deduplicated_inspection": dedup_inspect,
        "training_inspection": train_inspect,
        "validation_inspection": val_inspect,
        "per_directory_validator": per_dir_validation,
        "deduplication_audit_summary": summary.deduplication_audit,
        "split_metadata": summary.split,
    }

    report_out = manifests_dir / "phase11_validation_report.json"
    report_out.write_text(json.dumps(phase11_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 11 validation report -> {report_out}")
    print(json.dumps(phase11_report["counts_summary"], indent=2))
    print(json.dumps(phase11_report["overlap_checks"], indent=2))
    print(
        json.dumps(
            {
                "protected_files_checked": len(hashes_before),
                "protected_files_mismatch_count": len(hash_mismatches),
                "pipeline_elapsed_seconds": pipeline_seconds,
                "polled_peak_rss_mb": final_peak_rss_mb,
                "os_peak_working_set_mb": peak_wset_mb,
            },
            indent=2,
        )
    )
    if hash_mismatches or raw_text_overlap or norm_hash_overlap or src_docid_overlap:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
