"""End-to-end streaming multilingual dataset preparation orchestrator."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from orbit.data.cleaning import CleaningStats, StreamingTextCleaner
from orbit.data.deduplication import DeduplicationAudit, DeduplicationStats, StreamingDeduplicator
from orbit.data.ingestion import IngestionStats, StreamingDataIngestor
from orbit.data.manifest import DatasetManifest
from orbit.data.memory_guard import MemoryGuard
from orbit.data.splitter import DocumentSplitter, SplitReport
from orbit.data.storage import ShardedJSONLWriter
from orbit.data.validator import DatasetQualityReport, DatasetValidator


@dataclass
class PipelineSummary:
    """Complete telemetry produced by running the dataset preparation pipeline."""

    manifest_path: str
    sources_processed: int
    ingestion: Dict[str, Any]
    cleaning: Dict[str, Any]
    deduplication: Dict[str, Any]
    split: Dict[str, Any]
    train_quality: Dict[str, Any]
    val_quality: Dict[str, Any]
    rss_start_mb: float
    rss_end_mb: float
    peak_rss_mb: float = 0.0
    deduplication_audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out


def run_dataset_pipeline(
    manifest_path: str | Path,
    raw_root: str | Path,
    cleaned_root: str | Path,
    dedup_root: str | Path,
    train_dir: str | Path,
    val_dir: str | Path,
    manifests_dir: str | Path,
    config: Optional[Dict[str, Any]] = None,
) -> PipelineSummary:
    """Execute streaming ingest -> clean -> deduplicate -> split -> validate."""
    cfg = config or {}
    ing_cfg = cfg.get("ingestion", {})
    cln_cfg = cfg.get("cleaning", {})
    ded_cfg = cfg.get("deduplication", {})
    spl_cfg = cfg.get("splitting", {})
    mem_cfg = cfg.get("memory_safety", {})

    guard = MemoryGuard(
        max_rss_mb=mem_cfg.get("max_rss_mb", 8192.0),
        max_system_ram_percent=mem_cfg.get("max_system_ram_percent", 92.0),
        check_every=int(mem_cfg.get("check_every_docs", 500)),
    )
    proc = psutil.Process(os.getpid())
    rss_start_mb = guard.check(force=True)

    manifest = DatasetManifest.load(manifest_path)
    if not manifest.sources:
        raise ValueError(f"Manifest {manifest_path} contains 0 registered sources.")

    ingestor = StreamingDataIngestor(
        txt_split_mode=ing_cfg.get("txt_split_mode", "blankline"),
        max_stream_doc_chars=int(ing_cfg.get("max_stream_doc_chars", 500_000)),
        encoding_fallback=bool(ing_cfg.get("encoding_fallback", False)),
        default_text_field=str(ing_cfg.get("default_text_field", "text")),
    )
    cleaner = StreamingTextCleaner(
        min_chars=int(cln_cfg.get("min_chars", 16)),
        max_chars=int(cln_cfg.get("max_chars", 200_000)),
        max_replacement_ratio=float(cln_cfg.get("max_replacement_ratio", 0.02)),
        collapse_whitespace=bool(cln_cfg.get("collapse_whitespace", True)),
        unicode_normalization=cln_cfg.get("unicode_normalization"),
    )
    deduplicator = StreamingDeduplicator(
        exact_normalize=bool(ded_cfg.get("exact_normalize", True)),
        use_disk_index=bool(ded_cfg.get("use_disk_index", False)),
        disk_index_path=Path(manifests_dir) / "dedup_index.sqlite" if ded_cfg.get("use_disk_index") else None,
        enable_near_dedup=bool(ded_cfg.get("enable_near_dedup", False)),
        near_dedup_max_hamming=int(ded_cfg.get("near_dedup_max_hamming", 3)),
        near_dedup_ngram_size=int(ded_cfg.get("near_dedup_ngram_size", 5)),
        near_dedup_method=str(ded_cfg.get("near_dedup_method", "char_simhash")),
        near_dedup_min_jaccard=ded_cfg.get("near_dedup_min_jaccard"),
        near_dedup_min_len_ratio=ded_cfg.get("near_dedup_min_len_ratio"),
        near_dedup_min_chars=int(ded_cfg.get("near_dedup_min_chars", 0)),
    )

    ing_stats = IngestionStats()
    cln_stats = CleaningStats()
    ded_stats = DeduplicationStats()
    ded_audit = DeduplicationAudit()

    max_docs = int(spl_cfg.get("shard_max_docs", 50_000))
    max_mb = float(spl_cfg.get("shard_max_mb", 128.0))

    raw_base = Path(raw_root).resolve()
    cleaned_writers: Dict[str, ShardedJSONLWriter] = {}
    dedup_writers: Dict[str, ShardedJSONLWriter] = {}

    def _get_cleaned_writer(lang: str) -> ShardedJSONLWriter:
        bucket = lang if lang in {"en", "te", "hi", "ta"} else "mixed"
        if bucket not in cleaned_writers:
            cleaned_writers[bucket] = ShardedJSONLWriter(
                Path(cleaned_root) / bucket,
                prefix=f"cleaned_{bucket}",
                max_docs_per_shard=max_docs,
                max_mb_per_shard=max_mb,
            )
        return cleaned_writers[bucket]

    def _get_dedup_writer(lang: str) -> ShardedJSONLWriter:
        bucket = lang if lang in {"en", "te", "hi", "ta"} else "mixed"
        if bucket not in dedup_writers:
            dedup_writers[bucket] = ShardedJSONLWriter(
                Path(dedup_root) / bucket,
                prefix=f"dedup_{bucket}",
                max_docs_per_shard=max_docs,
                max_mb_per_shard=max_mb,
            )
        return dedup_writers[bucket]

    def _stream_cleaned_across_sources():
        for src in manifest.sources:
            src_path = (raw_base / src.relative_path).resolve()
            if raw_base not in src_path.parents and src_path != raw_base:
                raise ValueError(f"Source path {src.relative_path!r} escapes raw_root.")
            raw_stream = ingestor.stream_file(src_path, src, stats=ing_stats)
            for c_doc in cleaner.process_stream(raw_stream, stats=cln_stats):
                guard.check()
                _get_cleaned_writer(c_doc.detected_language).write(c_doc.to_dict())
                yield c_doc

    dedup_files: List[str] = []
    try:
        for d_doc in deduplicator.deduplicate_stream(
            _stream_cleaned_across_sources(), stats=ded_stats, audit=ded_audit
        ):
            _get_dedup_writer(d_doc.detected_language).write(d_doc.to_dict())
    finally:
        for w in cleaned_writers.values():
            w.close()
        for w in dedup_writers.values():
            dedup_files.extend(w.close())

    if not dedup_files:
        raise ValueError("Zero unique documents survived cleaning and deduplication.")

    splitter = DocumentSplitter(
        seed=int(spl_cfg.get("seed", 42)),
        val_ratio=float(spl_cfg.get("val_ratio", 0.05)),
        language_proportions=spl_cfg.get("language_proportions"),
        shard_max_docs=max_docs,
        shard_max_mb=max_mb,
    )
    manifests_out = Path(manifests_dir)
    ded_audit.save_json(manifests_out / "deduplication_audit.json")
    split_report: SplitReport = splitter.split_jsonl_files(
        input_files=dedup_files,
        train_dir=train_dir,
        val_dir=val_dir,
        metadata_output_path=manifests_out / "split_metadata.json",
    )

    validator = DatasetValidator()
    train_quality: DatasetQualityReport = validator.validate_path(train_dir)
    val_quality: DatasetQualityReport = validator.validate_path(val_dir)
    train_quality.save_json(manifests_out / "train_quality_report.json")
    val_quality.save_json(manifests_out / "val_quality_report.json")

    rss_end_mb = guard.check(force=True)
    summary = PipelineSummary(
        manifest_path=str(manifest_path),
        sources_processed=len(manifest.sources),
        ingestion=ing_stats.to_dict(),
        cleaning=cln_stats.to_dict(),
        deduplication=ded_stats.to_dict(),
        split=split_report.to_dict(),
        train_quality=train_quality.to_dict(),
        val_quality=val_quality.to_dict(),
        rss_start_mb=rss_start_mb,
        rss_end_mb=rss_end_mb,
        peak_rss_mb=guard.peak_rss_mb,
        deduplication_audit={
            "exact_duplicate_count": len(ded_audit.exact_duplicate_relationships),
            "near_duplicate_group_count": len(ded_audit.near_duplicate_groups),
            "near_duplicate_removed_count": ded_stats.near_duplicates_removed,
            "near_duplicate_preserved_count": len(ded_audit.near_duplicate_preserved_candidates),
            "audit_file": str(manifests_out / "deduplication_audit.json"),
        },
    )
    summary.save_json(manifests_out / "pipeline_summary.json")
    return summary
