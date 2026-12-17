"""Reproducible document-level train/validation splitting with zero leakage."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from orbit.data.storage import ShardedJSONLWriter


def _seeded_score(doc_hash: str, seed: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{doc_hash}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


@dataclass
class SplitReport:
    """Metadata summarizing a reproducible document-level train/validation split."""

    seed: int
    val_ratio: float
    language_proportions: Optional[Dict[str, float]]
    total_input_documents: int
    total_retained_documents: int
    train_documents: int
    val_documents: int
    per_language_counts: Dict[str, Dict[str, int]]
    source_breakdown: Dict[str, Dict[str, int]]
    leakage_overlap_count: int
    train_files: List[str]
    val_files: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path


class DocumentSplitter:
    """Two-pass streaming document-level splitter guaranteeing zero hash overlap."""

    def __init__(
        self,
        seed: int = 42,
        val_ratio: float = 0.05,
        language_proportions: Optional[Dict[str, float]] = None,
        shard_max_docs: int = 50_000,
        shard_max_mb: float = 128.0,
    ) -> None:
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in (0.0, 1.0), got {val_ratio}")
        if language_proportions is not None:
            positive = {k: float(v) for k, v in language_proportions.items() if float(v) > 0}
            if not positive:
                raise ValueError("language_proportions must contain at least one positive weight.")
            total_w = sum(positive.values())
            self.language_proportions: Optional[Dict[str, float]] = {
                k: v / total_w for k, v in positive.items()
            }
        else:
            self.language_proportions = None

        self.seed = seed
        self.val_ratio = val_ratio
        self.shard_max_docs = shard_max_docs
        self.shard_max_mb = shard_max_mb

    def split_jsonl_files(
        self,
        input_files: Sequence[str | Path],
        train_dir: str | Path,
        val_dir: str | Path,
        metadata_output_path: Optional[str | Path] = None,
    ) -> SplitReport:
        files = [Path(p) for p in input_files]
        if not files:
            raise ValueError("No input deduplicated files provided for splitting.")

        # Pass 1: collect lightweight metadata only (doc_hash, language, source_id)
        # Keep unique doc_hashes so duplicate content can never straddle train and val.
        by_lang: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
        seen_hashes: set[str] = set()
        total_input_docs = 0

        for fp in files:
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    total_input_docs += 1
                    doc_hash = str(rec["doc_hash"])
                    if doc_hash in seen_hashes:
                        continue
                    seen_hashes.add(doc_hash)
                    lang = str(rec.get("detected_language") or rec.get("declared_language") or "unknown")
                    source_id = str(rec.get("source_id") or "unknown")
                    score = _seeded_score(doc_hash, self.seed)
                    by_lang[lang].append((score, doc_hash, source_id))

        # Apply configurable language proportions by deterministic downsampling when configured
        retained_by_lang: Dict[str, List[Tuple[int, str, str]]] = {}
        if self.language_proportions is not None:
            active_props = {
                lang: prop for lang, prop in self.language_proportions.items() if len(by_lang.get(lang, [])) > 0
            }
            if active_props:
                norm_sum = sum(active_props.values())
                norm_props = {k: v / norm_sum for k, v in active_props.items()}
                max_total = min(int(len(by_lang[lang]) / prop) for lang, prop in norm_props.items())
                max_total = max(max_total, len(active_props))
                for lang, prop in norm_props.items():
                    items = sorted(by_lang[lang], key=lambda x: (x[0], x[1]))
                    target_n = min(len(items), max(1, round(max_total * prop)))
                    retained_by_lang[lang] = items[:target_n]
            else:
                retained_by_lang = {lang: sorted(items, key=lambda x: (x[0], x[1])) for lang, items in by_lang.items()}
        else:
            retained_by_lang = {lang: sorted(items, key=lambda x: (x[0], x[1])) for lang, items in by_lang.items()}

        # Assign split deterministically per language while ensuring >=1 train doc when >=2 docs exist
        assignments: Dict[str, str] = {}
        per_lang_counts: Dict[str, Dict[str, int]] = {}
        train_hashes: set[str] = set()
        val_hashes: set[str] = set()

        for lang in sorted(retained_by_lang.keys()):
            items = retained_by_lang[lang]
            n = len(items)
            if n == 0:
                continue
            if n == 1:
                n_val = 0
            else:
                n_val = max(1, min(n - 1, int(round(n * self.val_ratio))))
            n_train = n - n_val

            for _, h, _ in items[:n_val]:
                assignments[h] = "val"
                val_hashes.add(h)
            for _, h, _ in items[n_val:]:
                assignments[h] = "train"
                train_hashes.add(h)

            per_lang_counts[lang] = {"train": n_train, "val": n_val, "total": n}

        overlap = len(train_hashes & val_hashes)
        assert overlap == 0, f"Leakage detected: {overlap} overlapping document hashes!"

        # Pass 2: stream records into train/ and val/ sharded JSONL files
        source_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})
        written_hashes: set[str] = set()

        with (
            ShardedJSONLWriter(
                train_dir, prefix="train", max_docs_per_shard=self.shard_max_docs, max_mb_per_shard=self.shard_max_mb
            ) as train_writer,
            ShardedJSONLWriter(
                val_dir, prefix="val", max_docs_per_shard=self.shard_max_docs, max_mb_per_shard=self.shard_max_mb
            ) as val_writer,
        ):
            for fp in files:
                with fp.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        doc_hash = str(rec["doc_hash"])
                        split = assignments.get(doc_hash)
                        if split is None or doc_hash in written_hashes:
                            continue
                        written_hashes.add(doc_hash)
                        src_id = str(rec.get("source_id") or "unknown")
                        if split == "train":
                            train_writer.write(rec)
                            source_counts[src_id]["train"] += 1
                        else:
                            val_writer.write(rec)
                            source_counts[src_id]["val"] += 1

            train_files = list(train_writer.written_files)
            val_files = list(val_writer.written_files)
            n_train_total = train_writer.total_docs
            n_val_total = val_writer.total_docs

        report = SplitReport(
            seed=self.seed,
            val_ratio=self.val_ratio,
            language_proportions=self.language_proportions,
            total_input_documents=total_input_docs,
            total_retained_documents=n_train_total + n_val_total,
            train_documents=n_train_total,
            val_documents=n_val_total,
            per_language_counts=per_lang_counts,
            source_breakdown={k: dict(v) for k, v in sorted(source_counts.items())},
            leakage_overlap_count=overlap,
            train_files=train_files,
            val_files=val_files,
        )
        if metadata_output_path is not None:
            report.save_json(metadata_output_path)
        return report
