"""Dataset source and license manifest management for ORBIT-LLM."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SUPPORTED_LANGUAGES = ("en", "te", "hi", "ta", "mixed")
SUPPORTED_FORMATS = ("txt", "md", "jsonl", "csv", "tsv")


@dataclass
class DatasetSourceRecord:
    """Metadata describing a verified dataset source and its license."""

    dataset_id: str
    name: str
    language: str
    source_url_or_origin: str
    license: str
    format: str
    relative_path: str
    text_field: str = "text"
    description: str = ""
    date_added: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string.")
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language {self.language!r}; expected one of {SUPPORTED_LANGUAGES}."
            )
        if not self.source_url_or_origin.strip():
            raise ValueError(
                f"Dataset '{self.dataset_id}' must specify source_url_or_origin."
            )
        if not self.license.strip():
            raise ValueError(
                f"Dataset '{self.dataset_id}' must specify an explicit license."
            )
        if self.format.lower() not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format {self.format!r}; expected one of {SUPPORTED_FORMATS}."
            )
        self.format = self.format.lower()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetManifest:
    """Collection of verified DatasetSourceRecord entries."""

    manifest_version: str = "0.1"
    description: str = ""
    sources: List[DatasetSourceRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        seen_ids: set[str] = set()
        for src in self.sources:
            if src.dataset_id in seen_ids:
                raise ValueError(f"Duplicate dataset_id in manifest: {src.dataset_id!r}")
            seen_ids.add(src.dataset_id)

    def get(self, dataset_id: str) -> Optional[DatasetSourceRecord]:
        for src in self.sources:
            if src.dataset_id == dataset_id:
                return src
        return None

    def add_source(self, record: DatasetSourceRecord) -> None:
        if self.get(record.dataset_id) is not None:
            raise ValueError(f"Dataset '{record.dataset_id}' is already registered.")
        self.sources.append(record)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "description": self.description,
            "sources": [s.to_dict() for s in self.sources],
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DatasetManifest":
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        sources = [DatasetSourceRecord(**item) for item in raw.get("sources", [])]
        return cls(
            manifest_version=str(raw.get("manifest_version", "0.1")),
            description=str(raw.get("description", "")),
            sources=sources,
        )
