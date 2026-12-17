"""Multilingual dataset ingestion, cleaning, deduplication, validation, and splitting."""

from orbit.data.cleaning import CleanedDocument, CleaningStats, StreamingTextCleaner
from orbit.data.deduplication import (
    DeduplicatedDocument,
    DeduplicationAudit,
    DeduplicationStats,
    StreamingDeduplicator,
    canonical_doc_hash,
    char_ngram_jaccard,
    compute_char_simhash64,
    compute_word_simhash64,
)
from orbit.data.ingestion import (
    EncodingIssue,
    IngestionStats,
    RawDocument,
    StreamingDataIngestor,
    detect_file_encoding,
)
from orbit.data.language import (
    LanguageAnalysis,
    UnusualCharStats,
    analyze_language,
    detect_unusual_characters,
)
from orbit.data.manifest import (
    SUPPORTED_FORMATS,
    SUPPORTED_LANGUAGES,
    DatasetManifest,
    DatasetSourceRecord,
)
from orbit.data.memory_guard import MemoryGuard, MemoryLimitExceededError
from orbit.data.splitter import DocumentSplitter, SplitReport
from orbit.data.storage import (
    DocumentMemmapDataset,
    MemmapShardWriter,
    MemmapTokenDataset,
    MultiShardMemmapDataset,
    ShardedJSONLWriter,
    ShardedMemmapWriter,
    build_document_causal_mask,
)
from orbit.data.validator import DatasetQualityReport, DatasetValidator

__all__ = [
    "CleanedDocument",
    "CleaningStats",
    "DatasetManifest",
    "DatasetQualityReport",
    "DatasetSourceRecord",
    "DatasetValidator",
    "DeduplicatedDocument",
    "DeduplicationAudit",
    "DeduplicationStats",
    "DocumentMemmapDataset",
    "DocumentSplitter",
    "EncodingIssue",
    "IngestionStats",
    "LanguageAnalysis",
    "MemmapShardWriter",
    "MemmapTokenDataset",
    "MultiShardMemmapDataset",
    "MemoryGuard",
    "MemoryLimitExceededError",
    "RawDocument",
    "SUPPORTED_FORMATS",
    "SUPPORTED_LANGUAGES",
    "ShardedJSONLWriter",
    "ShardedMemmapWriter",
    "SplitReport",
    "build_document_causal_mask",
    "StreamingDataIngestor",
    "StreamingDeduplicator",
    "StreamingTextCleaner",
    "UnusualCharStats",
    "analyze_language",
    "canonical_doc_hash",
    "char_ngram_jaccard",
    "compute_char_simhash64",
    "compute_word_simhash64",
    "detect_file_encoding",
    "detect_unusual_characters",
]
