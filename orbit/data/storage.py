"""Memory-efficient sharded JSONL, sharded uint16/uint32 memmap storage, and document boundary helpers."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedJSONLWriter:
    """Writes streamed document dicts into size- and count-bounded JSONL shards."""

    def __init__(
        self,
        output_dir: str | Path,
        prefix: str = "shard",
        max_docs_per_shard: int = 50_000,
        max_mb_per_shard: float = 128.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_docs = max_docs_per_shard
        self.max_bytes = int(max_mb_per_shard * 1024 * 1024)

        self._shard_idx = 0
        self._docs_in_shard = 0
        self._bytes_in_shard = 0
        self._file = None
        self.written_files: List[str] = []
        self.total_docs = 0

    def _open_next_shard(self) -> None:
        if self._file is not None:
            self._file.close()
        shard_path = self.output_dir / f"{self.prefix}_{self._shard_idx:05d}.jsonl"
        self._file = shard_path.open("w", encoding="utf-8")
        self.written_files.append(str(shard_path))
        self._shard_idx += 1
        self._docs_in_shard = 0
        self._bytes_in_shard = 0

    def write(self, record: Dict[str, Any]) -> None:
        if self._file is None or self._docs_in_shard >= self.max_docs or self._bytes_in_shard >= self.max_bytes:
            self._open_next_shard()
        assert self._file is not None
        line = json.dumps(record, ensure_ascii=False) + "\n"
        self._file.write(line)
        self._docs_in_shard += 1
        self._bytes_in_shard += len(line.encode("utf-8"))
        self.total_docs += 1

    def close(self) -> List[str]:
        if self._file is not None:
            self._file.close()
            self._file = None
        return list(self.written_files)

    def __enter__(self) -> "ShardedJSONLWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class MemmapShardWriter:
    """Appends tokenized integer sequences directly to a flat binary shard on disk.

    Uses ``uint16`` for vocab_size <= 65,535 (2 bytes/token) and ``uint32`` otherwise,
    preparing ORBIT-LLM for billion-token streaming without loading tokens into RAM.
    """

    def __init__(
        self,
        bin_path: str | Path,
        vocab_size: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self.vocab_size = vocab_size
        self.dtype = np.uint16 if vocab_size <= 65_535 else np.uint32
        self.dtype_name = "uint16" if self.dtype is np.uint16 else "uint32"
        self.total_tokens = 0
        self.metadata = dict(metadata or {})
        self._fh = self.bin_path.open("wb")

    def append_tokens(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        arr = np.asarray(token_ids, dtype=np.int64)
        if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise ValueError(
                f"Token IDs out of vocab bounds [0, {self.vocab_size - 1}]: "
                f"min={int(arr.min())}, max={int(arr.max())}"
            )
        self._fh.write(arr.astype(self.dtype).tobytes())
        self.total_tokens += int(arr.size)

    def close(self) -> Path:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
        meta_path = self.bin_path.with_suffix(".meta.json")
        payload = {
            "bin_file": self.bin_path.name,
            "dtype": self.dtype_name,
            "vocab_size": self.vocab_size,
            "total_tokens": self.total_tokens,
            **self.metadata,
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return meta_path

    def __enter__(self) -> "MemmapShardWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class ShardedMemmapWriter:
    """Streams documents into size-bounded ``.bin`` + ``.idx.npy`` + ``.docs.jsonl`` memmap shards.

    Each document stays contiguous within a single shard so document boundaries never tear
    across shard files.
    """

    def __init__(
        self,
        output_dir: str | Path,
        prefix: str,
        vocab_size: int,
        max_tokens_per_shard: int = 25_000_000,
        special_token_ids: Optional[Dict[str, int]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.vocab_size = vocab_size
        self.max_tokens_per_shard = max(1024, int(max_tokens_per_shard))
        self.dtype = np.uint16 if vocab_size <= 65_535 else np.uint32
        self.dtype_name = "uint16" if self.dtype is np.uint16 else "uint32"
        self.special_token_ids = dict(special_token_ids or {})
        self.extra_meta = dict(extra_meta or {})

        self._shard_idx = 0
        self._bin_fh = None
        self._docs_fh = None
        self._bin_path: Optional[Path] = None
        self._idx_path: Optional[Path] = None
        self._docs_path: Optional[Path] = None
        self._meta_path: Optional[Path] = None
        self._shard_tokens = 0
        self._shard_bounds: List[Tuple[int, int]] = []
        self._shard_min_id: Optional[int] = None
        self._shard_max_id: Optional[int] = None

        self.total_tokens = 0
        self.total_documents = 0
        self.shard_summaries: List[Dict[str, Any]] = []

    def _open_next_shard(self) -> None:
        self._finalize_current_shard()
        stem = f"{self.prefix}_{self._shard_idx:05d}"
        self._bin_path = self.output_dir / f"{stem}.bin"
        self._idx_path = self.output_dir / f"{stem}.idx.npy"
        self._docs_path = self.output_dir / f"{stem}.docs.jsonl"
        self._meta_path = self.output_dir / f"{stem}.meta.json"
        self._bin_fh = self._bin_path.open("wb")
        self._docs_fh = self._docs_path.open("w", encoding="utf-8")
        self._shard_tokens = 0
        self._shard_bounds = []
        self._shard_min_id = None
        self._shard_max_id = None
        self._shard_idx += 1

    def _finalize_current_shard(self) -> None:
        if self._bin_fh is None:
            return
        assert self._bin_path is not None and self._idx_path is not None
        assert self._docs_fh is not None and self._docs_path is not None and self._meta_path is not None

        self._bin_fh.flush()
        self._bin_fh.close()
        self._bin_fh = None

        self._docs_fh.flush()
        self._docs_fh.close()
        self._docs_fh = None

        idx_arr = np.asarray(self._shard_bounds, dtype=np.int64).reshape(-1, 2)
        np.save(self._idx_path, idx_arr)

        meta_payload = {
            "bin_file": self._bin_path.name,
            "idx_file": self._idx_path.name,
            "docs_file": self._docs_path.name,
            "dtype": self.dtype_name,
            "vocab_size": self.vocab_size,
            "total_tokens": self._shard_tokens,
            "num_documents": len(self._shard_bounds),
            "min_token_id": self._shard_min_id,
            "max_token_id": self._shard_max_id,
            **self.special_token_ids,
            **self.extra_meta,
        }
        with self._meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta_payload, f, ensure_ascii=False, indent=2)

        self.shard_summaries.append(
            {
                "shard_index": self._shard_idx - 1,
                "bin_path": str(self._bin_path),
                "idx_path": str(self._idx_path),
                "docs_path": str(self._docs_path),
                "meta_path": str(self._meta_path),
                "bin_bytes": self._bin_path.stat().st_size,
                "dtype": self.dtype_name,
                "total_tokens": self._shard_tokens,
                "num_documents": len(self._shard_bounds),
                "min_token_id": self._shard_min_id,
                "max_token_id": self._shard_max_id,
            }
        )

    def append_document(self, token_ids: Sequence[int], doc_meta: Optional[Dict[str, Any]] = None) -> None:
        """Append one complete tokenized document, preserving its boundary in the shard index."""
        n_toks = len(token_ids)
        if n_toks == 0:
            raise ValueError("Cannot append an empty token sequence as a document.")

        arr = np.asarray(token_ids, dtype=np.int64)
        min_id = int(arr.min())
        max_id = int(arr.max())
        if min_id < 0 or max_id >= self.vocab_size:
            raise ValueError(
                f"Document token IDs out of vocabulary range [0, {self.vocab_size - 1}]: "
                f"min={min_id}, max={max_id}"
            )

        if self._bin_fh is None or (
            self._shard_tokens > 0 and (self._shard_tokens + n_toks) > self.max_tokens_per_shard
        ):
            self._open_next_shard()

        assert self._bin_fh is not None and self._docs_fh is not None
        start_tok = self._shard_tokens
        self._bin_fh.write(arr.astype(self.dtype).tobytes())
        self._shard_bounds.append((start_tok, n_toks))
        self._shard_tokens += n_toks

        self._shard_min_id = min_id if self._shard_min_id is None else min(self._shard_min_id, min_id)
        self._shard_max_id = max_id if self._shard_max_id is None else max(self._shard_max_id, max_id)

        record = {
            "global_doc_index": self.total_documents,
            "shard_index": self._shard_idx - 1,
            "shard_doc_index": len(self._shard_bounds) - 1,
            "start_token": start_tok,
            "end_token": start_tok + n_toks,
            "token_count": n_toks,
            **(doc_meta or {}),
        }
        self._docs_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.total_tokens += n_toks
        self.total_documents += 1

    def close(self) -> List[Dict[str, Any]]:
        self._finalize_current_shard()
        return list(self.shard_summaries)

    def __enter__(self) -> "ShardedMemmapWriter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class MemmapTokenDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset backed by numpy.memmap for near-zero-RAM training over a binary shard."""

    def __init__(
        self,
        bin_path: str | Path,
        context_length: int,
        stride: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        ignore_index: int = -100,
    ) -> None:
        self.bin_path = Path(bin_path)
        meta_path = self.bin_path.with_suffix(".meta.json")
        if not self.bin_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"Expected both binary shard '{self.bin_path}' and sidecar '{meta_path}'."
            )

        with meta_path.open("r", encoding="utf-8") as f:
            self.meta = json.load(f)

        dtype = np.uint16 if self.meta["dtype"] == "uint16" else np.uint32
        self.total_tokens = int(self.meta["total_tokens"])
        self.context_length = context_length
        self.stride = stride if stride is not None else context_length
        self.eos_token_id = eos_token_id
        self.ignore_index = ignore_index
        if self.total_tokens < 2:
            raise ValueError(f"Memmap shard requires >= 2 tokens, got {self.total_tokens}")

        self._mmap: Optional[np.memmap] = np.memmap(
            self.bin_path, dtype=dtype, mode="r", shape=(self.total_tokens,)
        )
        window = context_length + 1
        if self.total_tokens <= window:
            self._num_samples = 1
        else:
            self._num_samples = 1 + ((self.total_tokens - window) // self.stride)

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._mmap is None:
            raise RuntimeError("MemmapTokenDataset has been closed.")
        if index < 0 or index >= self._num_samples:
            raise IndexError(index)
        window = self.context_length + 1
        start = index * self.stride
        end = min(start + window, self.total_tokens)
        arr = np.array(self._mmap[start:end], dtype=np.int64)
        t = torch.from_numpy(arr)
        x = t[:-1]
        y = t[1:].clone()
        if self.eos_token_id is not None:
            # Never compute cross-entropy loss forcing <eos> of doc A to predict <bos> of doc B.
            y[x == self.eos_token_id] = self.ignore_index
        return x, y

    def close(self) -> None:
        """Close the underlying OS memory-map handle (required on Windows before deleting .bin)."""
        if self._mmap is not None:
            mmap_obj = getattr(self._mmap, "_mmap", None)
            self._mmap = None
            if mmap_obj is not None:
                mmap_obj.close()

    def __enter__(self) -> "MemmapTokenDataset":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _resolve_bin_paths(target: str | Path | Sequence[str | Path]) -> List[Path]:
    if isinstance(target, (str, Path)):
        p = Path(target)
        if p.is_dir():
            paths = sorted(p.glob("*.bin"))
        elif p.is_file():
            paths = [p]
        else:
            raise FileNotFoundError(f"Tokenized memmap path not found: {p}")
    else:
        paths = [Path(x) for x in target]
    if not paths:
        raise FileNotFoundError(f"No .bin memmap shards found at {target!r}")
    return paths


class MultiShardMemmapDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Packs multiple ``.bin`` shards into a single memory-mapped PyTorch Dataset.

    Handles cross-document boundary target masking (``eos -> next_bos`` masked to
    ``ignore_index``) and exposes document segment IDs for packed 4D block-causal attention.
    """

    def __init__(
        self,
        shards_or_dir: str | Path | Sequence[str | Path],
        context_length: int,
        stride: Optional[int] = None,
        eos_token_id: Optional[int] = 2,
        ignore_index: int = -100,
    ) -> None:
        self.bin_paths = _resolve_bin_paths(shards_or_dir)
        self.context_length = context_length
        self.stride = stride if stride is not None else context_length
        self.eos_token_id = eos_token_id
        self.ignore_index = ignore_index

        self._shards: List[MemmapTokenDataset] = []
        self._cum_samples: List[int] = []
        total_samples = 0
        self.total_tokens = 0

        for bp in self.bin_paths:
            ds = MemmapTokenDataset(
                bp,
                context_length=context_length,
                stride=self.stride,
                eos_token_id=eos_token_id,
                ignore_index=ignore_index,
            )
            self._shards.append(ds)
            self.total_tokens += ds.total_tokens
            total_samples += len(ds)
            self._cum_samples.append(total_samples)

    def __len__(self) -> int:
        return self._cum_samples[-1]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_idx = bisect_right(self._cum_samples, index)
        prev_end = self._cum_samples[shard_idx - 1] if shard_idx > 0 else 0
        return self._shards[shard_idx][index - prev_end]

    def get_with_document_ids(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(x, y, doc_segment_ids)`` for verifying or applying 4D block-causal masks."""
        x, y = self[index]
        # Segment increments after every EOS token inside x so each packed document gets a distinct ID >= 0.
        seg_ids = torch.zeros_like(x, dtype=torch.long)
        if self.eos_token_id is not None and x.numel() > 1:
            is_eos_prev = torch.zeros_like(x, dtype=torch.long)
            is_eos_prev[1:] = (x[:-1] == self.eos_token_id).long()
            seg_ids = torch.cumsum(is_eos_prev, dim=0)
        return x, y, seg_ids

    def close(self) -> None:
        for ds in self._shards:
            ds.close()

    def __enter__(self) -> "MultiShardMemmapDataset":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class DocumentMemmapDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Document-aligned memmap Dataset guaranteeing zero cross-document attention leakage.

    Slices windows strictly within each document's ``.idx.npy`` boundaries so unmodified
    models accepting only 2D ``(B, T)`` padding masks never attend across documents.
    """

    def __init__(
        self,
        shards_or_dir: str | Path | Sequence[str | Path],
        context_length: int,
        stride: Optional[int] = None,
    ) -> None:
        if context_length <= 0:
            raise ValueError(f"context_length must be > 0, got {context_length}")
        self.bin_paths = _resolve_bin_paths(shards_or_dir)
        self.context_length = context_length
        self.stride = stride if stride is not None else context_length

        self._mmaps: List[Optional[np.memmap]] = []
        self._windows: List[Tuple[int, int, int]] = []  # (shard_idx, start_tok, end_tok_incl_target)
        self.total_documents = 0
        self.total_tokens = 0

        window = context_length + 1
        for shard_idx, bp in enumerate(self.bin_paths):
            meta_path = bp.with_suffix(".meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            idx_name = meta.get("idx_file") or f"{bp.stem}.idx.npy"
            idx_path = bp.parent / idx_name
            if not idx_path.is_file():
                raise FileNotFoundError(f"Document boundary index not found: {idx_path}")

            dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
            n_toks = int(meta["total_tokens"])
            self.total_tokens += n_toks
            self._mmaps.append(np.memmap(bp, dtype=dtype, mode="r", shape=(n_toks,)))

            bounds = np.load(idx_path)
            for row in bounds:
                doc_start = int(row[0])
                doc_len = int(row[1])
                if doc_len < 2:
                    continue
                self.total_documents += 1
                doc_end = doc_start + doc_len
                if doc_len <= window:
                    self._windows.append((shard_idx, doc_start, doc_end))
                else:
                    pos = doc_start
                    while pos + window <= doc_end:
                        self._windows.append((shard_idx, pos, pos + window))
                        pos += self.stride
                    if pos < doc_end - 1:
                        tail_start = max(doc_start, doc_end - window)
                        if (shard_idx, tail_start, doc_end) != self._windows[-1]:
                            self._windows.append((shard_idx, tail_start, doc_end))

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        shard_idx, start, end = self._windows[index]
        mm = self._mmaps[shard_idx]
        if mm is None:
            raise RuntimeError("DocumentMemmapDataset has been closed.")
        arr = np.array(mm[start:end], dtype=np.int64)
        t = torch.from_numpy(arr)
        return t[:-1], t[1:]

    def close(self) -> None:
        for i, mm in enumerate(self._mmaps):
            if mm is not None:
                mmap_obj = getattr(mm, "_mmap", None)
                self._mmaps[i] = None
                if mmap_obj is not None:
                    mmap_obj.close()

    def __enter__(self) -> "DocumentMemmapDataset":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def build_document_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build causal + same-document block-diagonal attention mask for packed sequences.

    Args:
        doc_ids: Integer tensor of shape ``(T,)`` or ``(B, T)`` where ``>= 0`` marks active
            document segment IDs and ``< 0`` marks padded positions.

    Returns:
        Boolean tensor of shape ``(T, T)`` or ``(B, 1, T, T)`` where True permits attention.
    """
    if doc_ids.ndim == 1:
        seq_len = doc_ids.size(0)
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=doc_ids.device))
        valid = doc_ids >= 0
        same_doc = (doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)) & valid.unsqueeze(1) & valid.unsqueeze(0)
        # Keep diagonal True on padded queries to prevent all-masked NaN rows in softmax.
        pad_self = torch.eye(seq_len, dtype=torch.bool, device=doc_ids.device) & (~valid).unsqueeze(1)
        return (causal & same_doc) | pad_self
    if doc_ids.ndim == 2:
        bsz, seq_len = doc_ids.shape
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=doc_ids.device)).view(
            1, 1, seq_len, seq_len
        )
        valid = doc_ids >= 0
        same_doc = (
            (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        ).unsqueeze(1)
        pad_self = (
            torch.eye(seq_len, dtype=torch.bool, device=doc_ids.device).view(1, 1, seq_len, seq_len)
            & (~valid).view(bsz, 1, seq_len, 1)
        )
        return (causal & same_doc) | pad_self
    raise ValueError(f"Expected 1D or 2D doc_ids tensor, got shape {tuple(doc_ids.shape)}")
