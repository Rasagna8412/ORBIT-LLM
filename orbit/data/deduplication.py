"""Memory-efficient exact SHA-256 and conservative verified near-duplicate removal."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import numpy as np

from orbit.data.cleaning import CleanedDocument

_SPACE_COLLAPSE_RE = re.compile(r"\s+")
_WORD_STRIP_CHARS = ".,!?;:\"'()[]{}<>-_/\\|`~*+=@#$%^&"


def canonical_doc_hash(text: str, normalize: bool = True) -> str:
    """Compute a deterministic SHA-256 hex digest for exact deduplication."""
    payload = _SPACE_COLLAPSE_RE.sub(" ", text.strip()).lower() if normalize else text
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _simhash64_from_digests(digests: List[bytes]) -> int:
    """Pack majority-vote bits over precomputed 8-byte digests into a 64-bit integer."""
    if not digests:
        return 0
    byte_arr = np.frombuffer(b"".join(digests), dtype=np.uint8).reshape(len(digests), 8)
    bits = np.unpackbits(byte_arr, axis=1, bitorder="big")
    mask_bits = (bits.sum(axis=0) * 2 >= len(digests)).astype(np.uint8)
    packed = np.packbits(mask_bits, bitorder="big")
    return int.from_bytes(packed.tobytes(), "big")


def compute_char_simhash64(text: str, ngram_size: int = 5, max_ngrams: int = 2048) -> int:
    """Compute a vectorized 64-bit SimHash over character n-grams."""
    norm = _SPACE_COLLAPSE_RE.sub(" ", text.strip().lower())
    n_len = len(norm)
    if n_len <= ngram_size:
        grams = {norm}
    else:
        total_windows = n_len - ngram_size + 1
        step = max(1, total_windows // max_ngrams)
        grams = {norm[i : i + ngram_size] for i in range(0, total_windows, step)}

    blake = hashlib.blake2b
    digests = [blake(g.encode("utf-8"), digest_size=8).digest() for g in grams]
    return _simhash64_from_digests(digests)


def compute_word_simhash64(text: str, ngram_size: int = 4, max_ngrams: int = 4096) -> int:
    """Compute a 64-bit SimHash over word n-grams using deterministic hash truncation."""
    tokens = [tok.strip(_WORD_STRIP_CHARS) for tok in text.lower().split()]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        grams = {""}
    elif len(tokens) <= ngram_size:
        grams = {" ".join(tokens)}
    else:
        grams = {" ".join(tokens[i : i + ngram_size]) for i in range(len(tokens) - ngram_size + 1)}

    blake = hashlib.blake2b
    digests = [blake(g.encode("utf-8"), digest_size=8).digest() for g in grams]
    if len(digests) > max_ngrams:
        digests = sorted(digests)[:max_ngrams]
    return _simhash64_from_digests(digests)


def char_ngram_jaccard(text_a: str, text_b: str, ngram_size: int = 5) -> float:
    """Compute normalized character n-gram Jaccard similarity between two documents."""
    na = _SPACE_COLLAPSE_RE.sub(" ", text_a.strip().lower())
    nb = _SPACE_COLLAPSE_RE.sub(" ", text_b.strip().lower())
    grams_a = {na[i : i + ngram_size] for i in range(max(1, len(na) - ngram_size + 1))}
    grams_b = {nb[i : i + ngram_size] for i in range(max(1, len(nb) - ngram_size + 1))}
    union_size = len(grams_a | grams_b)
    if union_size == 0:
        return 1.0
    return len(grams_a & grams_b) / union_size


def _doc_provenance_summary(doc: CleanedDocument) -> Dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "source_id": doc.source_id,
        "dataset_name": doc.dataset_name,
        "dataset_revision": doc.dataset_revision,
        "source_origin": doc.source_origin,
        "license": doc.license,
        "declared_language": doc.declared_language,
        "detected_language": doc.detected_language,
        "char_count": doc.char_count,
    }


class _HashIndex:
    """Exact-hash index supporting RAM or SQLite storage and provenance lookup."""

    def __init__(self, use_disk: bool = False, disk_path: Optional[Path] = None) -> None:
        self.use_disk = use_disk
        self._mem_meta: Dict[bytes, Dict[str, Any]] = {}
        self._conn: Optional[sqlite3.Connection] = None
        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None

        if use_disk:
            if disk_path is None:
                self._temp_dir = tempfile.TemporaryDirectory()
                db_file = Path(self._temp_dir.name) / "dedup_hashes.sqlite"
            else:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                if disk_path.exists():
                    disk_path.unlink()
                db_file = disk_path
            self._conn = sqlite3.connect(str(db_file))
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("CREATE TABLE IF NOT EXISTS hashes (h BLOB PRIMARY KEY, meta TEXT)")

    def _to_key(self, hex_hash: str) -> bytes:
        try:
            return bytes.fromhex(hex_hash)
        except ValueError:
            return hex_hash.encode("utf-8")

    def insert_or_get_retained(
        self,
        hex_hash: str,
        summary: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Insert new hash and return None; if duplicate, return retained doc metadata."""
        key = self._to_key(hex_hash)
        if not self.use_disk:
            existing = self._mem_meta.get(key)
            if existing is not None:
                return existing
            self._mem_meta[key] = summary
            return None

        assert self._conn is not None
        meta_json = json.dumps(summary, ensure_ascii=False)
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO hashes (h, meta) VALUES (?, ?)",
            (key, meta_json),
        )
        if cur.rowcount == 1:
            return None
        row = self._conn.execute("SELECT meta FROM hashes WHERE h = ?", (key,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


class _LSHBandIndex:
    """4-band 64-bit SimHash index with Hamming distance candidate lookup."""

    def __init__(self, method_name: str, max_hamming: int, max_bucket_size: int = 128) -> None:
        self.method_name = method_name
        self.max_hamming = max_hamming
        self.max_bucket_size = max_bucket_size
        self._fingerprints: Dict[int, int] = {}
        self._bands: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(4)]

    def query(self, simhash: int) -> Iterable[Tuple[int, int]]:
        """Yield unique (anchor_idx, hamming_distance) matches <= max_hamming."""
        seen_candidates: Set[int] = set()
        for band_idx in range(4):
            band_key = (simhash >> (band_idx * 16)) & 0xFFFF
            for anchor_idx in self._bands[band_idx].get(band_key, ()):
                if anchor_idx in seen_candidates:
                    continue
                seen_candidates.add(anchor_idx)
                dist = (simhash ^ self._fingerprints[anchor_idx]).bit_count()
                if dist <= self.max_hamming:
                    yield anchor_idx, dist

    def add(self, anchor_idx: int, simhash: int) -> None:
        self._fingerprints[anchor_idx] = simhash
        for band_idx in range(4):
            band_key = (simhash >> (band_idx * 16)) & 0xFFFF
            bucket = self._bands[band_idx][band_key]
            if len(bucket) < self.max_bucket_size:
                bucket.append(anchor_idx)


@dataclass
class DeduplicationStats:
    """Summary counts from exact + optional near-duplicate filtering."""

    total_seen: int = 0
    unique_kept: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    near_duplicate_candidates_checked: int = 0
    near_duplicate_candidates_preserved: int = 0

    @property
    def duplicate_percentage(self) -> float:
        if self.total_seen == 0:
            return 0.0
        dups = self.exact_duplicates_removed + self.near_duplicates_removed
        return round((dups / self.total_seen) * 100.0, 4)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duplicate_percentage"] = self.duplicate_percentage
        return d


@dataclass
class DeduplicationAudit:
    """Provenance-preserving audit log of exact duplicates and near-duplicate checks."""

    exact_duplicate_relationships: List[Dict[str, Any]] = field(default_factory=list)
    near_duplicate_groups: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    near_duplicate_preserved_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def record_exact_duplicate(
        self,
        doc_hash: str,
        retained: Dict[str, Any],
        dropped: Dict[str, Any],
    ) -> None:
        self.exact_duplicate_relationships.append(
            {
                "normalized_hash": doc_hash,
                "retained": retained,
                "dropped": dropped,
            }
        )

    def record_near_duplicate_removal(
        self,
        anchor_hash: str,
        anchor: Dict[str, Any],
        removed: Dict[str, Any],
        hamming_distance: int,
        matched_method: str,
        char_5gram_jaccard: Optional[float],
        length_ratio: float,
    ) -> None:
        group = self.near_duplicate_groups.get(anchor_hash)
        if group is None:
            group = {"anchor_hash": anchor_hash, "retained": anchor, "removed_members": []}
            self.near_duplicate_groups[anchor_hash] = group
        group["removed_members"].append(
            {
                "dropped": removed,
                "matched_method": matched_method,
                "hamming_distance": hamming_distance,
                "char_5gram_jaccard": round(char_5gram_jaccard, 4) if char_5gram_jaccard is not None else None,
                "length_ratio": round(length_ratio, 4),
            }
        )

    def record_preserved_candidate(
        self,
        anchor: Dict[str, Any],
        candidate: Dict[str, Any],
        matched_method: str,
        hamming_distance: int,
        char_5gram_jaccard: Optional[float],
        length_ratio: float,
        reason: str,
    ) -> None:
        self.near_duplicate_preserved_candidates.append(
            {
                "anchor": anchor,
                "candidate": candidate,
                "matched_method": matched_method,
                "hamming_distance": hamming_distance,
                "char_5gram_jaccard": round(char_5gram_jaccard, 4) if char_5gram_jaccard is not None else None,
                "length_ratio": round(length_ratio, 4),
                "decision": "preserved",
                "reason": reason,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        groups_list = list(self.near_duplicate_groups.values())
        return {
            "exact_duplicate_count": len(self.exact_duplicate_relationships),
            "exact_duplicate_relationships": self.exact_duplicate_relationships,
            "near_duplicate_group_count": len(groups_list),
            "near_duplicate_removed_count": sum(len(g["removed_members"]) for g in groups_list),
            "near_duplicate_groups": groups_list,
            "near_duplicate_preserved_count": len(self.near_duplicate_preserved_candidates),
            "near_duplicate_preserved_candidates": self.near_duplicate_preserved_candidates,
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path


@dataclass
class DeduplicatedDocument:
    """Document retained after deduplication with its deterministic content hash and provenance."""

    doc_id: str
    text: str
    doc_hash: str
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


class StreamingDeduplicator:
    """Streaming exact deduplicator with optional verified LSH SimHash near-dedup."""

    def __init__(
        self,
        exact_normalize: bool = True,
        use_disk_index: bool = False,
        disk_index_path: Optional[Path] = None,
        enable_near_dedup: bool = False,
        near_dedup_max_hamming: int = 3,
        near_dedup_ngram_size: int = 5,
        near_dedup_method: str = "char_simhash",
        near_dedup_min_jaccard: Optional[float] = None,
        near_dedup_min_len_ratio: Optional[float] = None,
        near_dedup_min_chars: int = 0,
    ) -> None:
        if near_dedup_method not in {"char_simhash", "word_simhash", "dual_simhash"}:
            raise ValueError(
                f"near_dedup_method must be 'char_simhash', 'word_simhash', or 'dual_simhash'; got {near_dedup_method!r}"
            )
        self.exact_normalize = exact_normalize
        self.use_disk_index = use_disk_index
        self.disk_index_path = disk_index_path
        self.enable_near_dedup = enable_near_dedup
        self.near_dedup_max_hamming = near_dedup_max_hamming
        self.near_dedup_ngram_size = near_dedup_ngram_size
        self.near_dedup_method = near_dedup_method
        self.near_dedup_min_jaccard = near_dedup_min_jaccard
        self.near_dedup_min_len_ratio = near_dedup_min_len_ratio
        self.near_dedup_min_chars = near_dedup_min_chars

    def _compute_anchor_hashes(self, text: str) -> Dict[str, int]:
        hashes: Dict[str, int] = {}
        if self.near_dedup_method in {"char_simhash", "dual_simhash"}:
            hashes["char_simhash"] = compute_char_simhash64(text, ngram_size=self.near_dedup_ngram_size)
        if self.near_dedup_method in {"word_simhash", "dual_simhash"}:
            hashes["word_simhash"] = compute_word_simhash64(text)
        return hashes

    def _check_and_index_near_duplicate(
        self,
        doc: CleanedDocument,
        doc_hash: str,
        doc_summary: Dict[str, Any],
        lsh_indices: Dict[str, _LSHBandIndex],
        anchors: List[Tuple[str, Dict[str, Any], Optional[bytes]]],
        tracker: DeduplicationStats,
        audit: Optional[DeduplicationAudit],
    ) -> bool:
        """Return True iff doc is verified as a near-duplicate of an indexed anchor."""
        if doc.char_count < self.near_dedup_min_chars:
            return False

        sh_map = self._compute_anchor_hashes(doc.text)
        candidates: Dict[int, Tuple[str, int]] = {}
        for method_name, lsh in lsh_indices.items():
            sh = sh_map[method_name]
            for anchor_idx, dist in lsh.query(sh):
                prev = candidates.get(anchor_idx)
                if prev is None or dist < prev[1]:
                    candidates[anchor_idx] = (method_name, dist)

        if candidates:
            for anchor_idx in sorted(candidates.keys()):
                matched_method, dist = candidates[anchor_idx]
                tracker.near_duplicate_candidates_checked += 1
                anchor_hash, anchor_summary, anchor_ztext = anchors[anchor_idx]
                anchor_len = max(1, int(anchor_summary["char_count"]))
                len_ratio = min(doc.char_count, anchor_len) / max(doc.char_count, anchor_len)

                if self.near_dedup_min_len_ratio is not None and len_ratio < self.near_dedup_min_len_ratio:
                    tracker.near_duplicate_candidates_preserved += 1
                    if audit is not None:
                        audit.record_preserved_candidate(
                            anchor=anchor_summary,
                            candidate=doc_summary,
                            matched_method=matched_method,
                            hamming_distance=dist,
                            char_5gram_jaccard=None,
                            length_ratio=len_ratio,
                            reason=f"length_ratio {len_ratio:.4f} < {self.near_dedup_min_len_ratio}",
                        )
                    continue

                jac: Optional[float] = None
                if self.near_dedup_min_jaccard is not None:
                    assert anchor_ztext is not None
                    anchor_text = zlib.decompress(anchor_ztext).decode("utf-8")
                    jac = char_ngram_jaccard(anchor_text, doc.text, ngram_size=self.near_dedup_ngram_size)
                    if jac < self.near_dedup_min_jaccard:
                        tracker.near_duplicate_candidates_preserved += 1
                        if audit is not None:
                            audit.record_preserved_candidate(
                                anchor=anchor_summary,
                                candidate=doc_summary,
                                matched_method=matched_method,
                                hamming_distance=dist,
                                char_5gram_jaccard=jac,
                                length_ratio=len_ratio,
                                reason=f"char_{self.near_dedup_ngram_size}gram_jaccard {jac:.4f} < {self.near_dedup_min_jaccard}",
                            )
                        continue

                if audit is not None:
                    audit.record_near_duplicate_removal(
                        anchor_hash=anchor_hash,
                        anchor=anchor_summary,
                        removed=doc_summary,
                        hamming_distance=dist,
                        matched_method=matched_method,
                        char_5gram_jaccard=jac,
                        length_ratio=len_ratio,
                    )
                return True

        anchor_idx = len(anchors)
        compressed = (
            zlib.compress(doc.text.encode("utf-8"), level=1)
            if self.near_dedup_min_jaccard is not None
            else None
        )
        anchors.append((doc_hash, doc_summary, compressed))
        for method_name, lsh in lsh_indices.items():
            lsh.add(anchor_idx, sh_map[method_name])
        return False

    def deduplicate_stream(
        self,
        documents: Iterator[CleanedDocument],
        stats: Optional[DeduplicationStats] = None,
        audit: Optional[DeduplicationAudit] = None,
    ) -> Iterator[DeduplicatedDocument]:
        tracker = stats if stats is not None else DeduplicationStats()
        index = _HashIndex(use_disk=self.use_disk_index, disk_path=self.disk_index_path)

        lsh_indices: Dict[str, _LSHBandIndex] = {}
        if self.enable_near_dedup:
            if self.near_dedup_method in {"char_simhash", "dual_simhash"}:
                lsh_indices["char_simhash"] = _LSHBandIndex("char_simhash", self.near_dedup_max_hamming)
            if self.near_dedup_method in {"word_simhash", "dual_simhash"}:
                lsh_indices["word_simhash"] = _LSHBandIndex("word_simhash", self.near_dedup_max_hamming)
        anchors: List[Tuple[str, Dict[str, Any], Optional[bytes]]] = []

        try:
            for doc in documents:
                tracker.total_seen += 1
                doc_hash = canonical_doc_hash(doc.text, normalize=self.exact_normalize)
                summary = _doc_provenance_summary(doc)
                retained = index.insert_or_get_retained(doc_hash, summary)
                if retained is not None:
                    tracker.exact_duplicates_removed += 1
                    if audit is not None:
                        audit.record_exact_duplicate(doc_hash=doc_hash, retained=retained, dropped=summary)
                    continue

                if self.enable_near_dedup and self._check_and_index_near_duplicate(
                    doc=doc,
                    doc_hash=doc_hash,
                    doc_summary=summary,
                    lsh_indices=lsh_indices,
                    anchors=anchors,
                    tracker=tracker,
                    audit=audit,
                ):
                    tracker.near_duplicates_removed += 1
                    continue

                tracker.unique_kept += 1
                yield DeduplicatedDocument(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    doc_hash=doc_hash,
                    source_id=doc.source_id,
                    license=doc.license,
                    source_origin=doc.source_origin,
                    declared_language=doc.declared_language,
                    detected_language=doc.detected_language,
                    char_count=doc.char_count,
                    word_count=doc.word_count,
                    source_path=doc.source_path,
                    dataset_name=doc.dataset_name,
                    dataset_revision=doc.dataset_revision,
                    source_metadata=dict(doc.source_metadata) if isinstance(doc.source_metadata, dict) else {},
                )
        finally:
            index.close()
