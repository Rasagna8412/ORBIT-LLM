"""Phase 13 — Tokenize data/training/ and data/validation/ into uint16 memmap shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import (
    DocumentMemmapDataset,
    MemmapTokenDataset,
    MultiShardMemmapDataset,
    ShardedMemmapWriter,
    build_document_causal_mask,
)
from orbit.model.orbit_model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.dataloader import create_dataloader


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_hashes(paths: Iterable[Path]) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    for target in paths:
        if target.is_file():
            snap[str(target.relative_to(PROJECT_ROOT))] = _sha256_file(target)
        elif target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and p.name != ".gitkeep":
                    snap[str(p.relative_to(PROJECT_ROOT))] = _sha256_file(p)
    return snap


def _clean_stale_tokenized_dir(out_dir: Path) -> None:
    if not out_dir.exists():
        return
    for ext in ("*.bin", "*.meta.json", "*.idx.npy", "*.docs.jsonl"):
        for p in out_dir.glob(ext):
            if p.is_file():
                p.unlink()


def _compute_length_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {"count": 0, "total_tokens": 0}
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "count": int(arr.size),
        "total_tokens": int(arr.sum()),
        "min_tokens": int(arr.min()),
        "mean_tokens": round(float(arr.mean()), 2),
        "p50_tokens": int(np.percentile(arr, 50)),
        "p95_tokens": int(np.percentile(arr, 95)),
        "p99_tokens": int(np.percentile(arr, 99)),
        "max_tokens": int(arr.max()),
    }


_WORKER_TOKENIZER: Optional[ORBITTokenizer] = None


def _init_worker_tokenizer(tokenizer_dir: str) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = ORBITTokenizer.load(tokenizer_dir)


def _encode_doc_batch_worker(texts: List[str]) -> List[List[int]]:
    assert _WORKER_TOKENIZER is not None
    tok = _WORKER_TOKENIZER
    return [tok.encode(t, add_bos=True, add_eos=True, parse_special_tokens=False) for t in texts]


def _iter_jsonl_batches(
    input_files: List[Path],
    batch_size: int = 128,
) -> Iterator[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    for fp in input_files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                batch.append(json.loads(line))
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def _tokenize_split(
    split_name: str,
    input_files: List[Path],
    out_dir: Path,
    prefix: str,
    tokenizer: ORBITTokenizer,
    tokenizer_dir: Path,
    max_tokens_per_shard: int,
    workers: int = 1,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Stream JSONL documents from a split, tokenize with BOS/EOS, and write uint16 memmap shards."""
    _clean_stale_tokenized_dir(out_dir)

    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)
    unk_id = int(tokenizer.unk_token_id)
    forbidden_inner = {pad_id, bos_id, eos_id, unk_id}

    all_lengths: List[int] = []
    lengths_by_detected: Dict[str, List[int]] = defaultdict(list)
    lengths_by_declared: Dict[str, List[int]] = defaultdict(list)
    docs_by_source: Counter[str] = Counter()
    tokens_by_source: Counter[str] = Counter()
    utf8_bytes_total = 0
    chars_total = 0
    words_total = 0
    bos_eos_violations = 0
    docs_processed = 0

    t0 = time.perf_counter()
    with ShardedMemmapWriter(
        output_dir=out_dir,
        prefix=prefix,
        vocab_size=tokenizer.vocab_size,
        max_tokens_per_shard=max_tokens_per_shard,
        special_token_ids={
            "pad_token_id": pad_id,
            "bos_token_id": bos_id,
            "eos_token_id": eos_id,
            "unk_token_id": unk_id,
        },
        extra_meta={
            "split": split_name,
            "tokenizer_version": "production_v1",
        },
    ) as writer:
        def _record_batch(records: List[Dict[str, Any]], encoded_batch: List[List[int]]) -> None:
            nonlocal utf8_bytes_total, chars_total, words_total, bos_eos_violations, docs_processed
            for rec, ids in zip(records, encoded_batch):
                txt = rec["text"]
                if len(ids) < 3 or ids[0] != bos_id or ids[-1] != eos_id or any(t in forbidden_inner for t in ids[1:-1]):
                    bos_eos_violations += 1

                det_lang = str(rec.get("detected_language") or rec.get("declared_language") or "unknown")
                dec_lang = str(rec.get("declared_language") or "unknown")
                src_id = str(rec.get("source_id") or "unknown")
                n_toks = len(ids)

                writer.append_document(
                    ids,
                    doc_meta={
                        "doc_id": rec.get("doc_id"),
                        "doc_hash": rec.get("doc_hash"),
                        "source_id": src_id,
                        "dataset_name": rec.get("dataset_name"),
                        "dataset_revision": rec.get("dataset_revision"),
                        "source_origin": rec.get("source_origin"),
                        "license": rec.get("license"),
                        "declared_language": dec_lang,
                        "detected_language": det_lang,
                        "char_count": len(txt),
                        "word_count": rec.get("word_count"),
                        "source_metadata": rec.get("source_metadata", {}),
                    },
                )

                docs_processed += 1
                utf8_bytes_total += len(txt.encode("utf-8"))
                chars_total += len(txt)
                words_total += len(txt.split())
                all_lengths.append(n_toks)
                lengths_by_detected[det_lang].append(n_toks)
                lengths_by_declared[dec_lang].append(n_toks)
                docs_by_source[src_id] += 1
                tokens_by_source[src_id] += n_toks

                if docs_processed % 10000 == 0:
                    elapsed = time.perf_counter() - t0
                    mb_s = (utf8_bytes_total / (1024**2)) / max(1e-6, elapsed)
                    tok_s = writer.total_tokens / max(1e-6, elapsed)
                    print(
                        f"[{split_name}] docs={docs_processed:,} | tokens={writer.total_tokens:,} | "
                        f"{mb_s:.2f} MB/s | {tok_s:,.0f} tok/s",
                        flush=True,
                    )

        if workers <= 1:
            for batch in _iter_jsonl_batches(input_files, batch_size=128):
                encs = [tokenizer.encode(r["text"], add_bos=True, add_eos=True, parse_special_tokens=False) for r in batch]
                _record_batch(batch, encs)
        else:
            max_in_flight = workers * 2
            pending: deque = deque()
            batch_iter = _iter_jsonl_batches(input_files, batch_size=128)
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker_tokenizer,
                initargs=(str(tokenizer_dir),),
            ) as executor:
                exhausted = False
                while not exhausted or pending:
                    while not exhausted and len(pending) < max_in_flight:
                        try:
                            batch = next(batch_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        fut = executor.submit(_encode_doc_batch_worker, [r["text"] for r in batch])
                        pending.append((batch, fut))
                    if pending:
                        batch, fut = pending.popleft()
                        _record_batch(batch, fut.result())

        shard_summaries = writer.close()

    elapsed_sec = round(time.perf_counter() - t0, 3)
    mb_total = utf8_bytes_total / (1024**2)
    total_toks = sum(s["total_tokens"] for s in shard_summaries)
    total_bin_bytes = sum(s["bin_bytes"] for s in shard_summaries)

    summary = {
        "split": split_name,
        "source_jsonl_files": [str(p.relative_to(PROJECT_ROOT)) for p in input_files],
        "num_documents": docs_processed,
        "total_utf8_bytes": utf8_bytes_total,
        "total_utf8_mb": round(mb_total, 4),
        "total_characters": chars_total,
        "total_words": words_total,
        "total_tokens": total_toks,
        "total_content_tokens_excl_bos_eos": total_toks - (2 * docs_processed),
        "binary_storage_dtype": "uint16",
        "binary_bytes": total_bin_bytes,
        "binary_mb": round(total_bin_bytes / (1024**2), 4),
        "min_token_id": min(s["min_token_id"] for s in shard_summaries),
        "max_token_id": max(s["max_token_id"] for s in shard_summaries),
        "bos_eos_boundary_violations": bos_eos_violations,
        "num_shards": len(shard_summaries),
        "tokenization_seconds": elapsed_sec,
        "throughput_mb_per_sec": round(mb_total / max(1e-6, elapsed_sec), 3),
        "throughput_tokens_per_sec": round(total_toks / max(1e-6, elapsed_sec), 1),
        "throughput_docs_per_sec": round(docs_processed / max(1e-6, elapsed_sec), 1),
        "document_token_length_stats": _compute_length_stats(all_lengths),
        "by_detected_language": {
            lang: _compute_length_stats(lens) for lang, lens in sorted(lengths_by_detected.items())
        },
        "by_declared_language": {
            lang: _compute_length_stats(lens) for lang, lens in sorted(lengths_by_declared.items())
        },
        "by_source": {
            src: {"documents": docs_by_source[src], "tokens": tokens_by_source[src]}
            for src in sorted(docs_by_source.keys())
        },
    }
    return summary, shard_summaries


def _verify_memmap_reconstruction_and_provenance(
    split_name: str,
    input_files: List[Path],
    shard_summaries: List[Dict[str, Any]],
    tokenizer: ORBITTokenizer,
) -> Dict[str, Any]:
    """Read back every document from uint16 .bin/.idx.npy shards and assert exact text reconstruction."""
    t0 = time.perf_counter()
    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    def _source_iter():
        for fp in input_files:
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)

    src_iter = _source_iter()
    verified_docs = 0
    exact_matches = 0
    mismatches = 0
    bos_eos_ok = 0
    provenance_ok = 0
    doc_hashes: Set[str] = set()
    src_docids: Set[Tuple[str, str]] = set()
    reconstructed_sha: Set[str] = set()

    for shard in shard_summaries:
        bin_path = Path(shard["bin_path"])
        idx_path = Path(shard["idx_path"])
        docs_path = Path(shard["docs_path"])
        meta_path = Path(shard["meta_path"])

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["dtype"] != "uint16":
            raise ValueError(f"Expected uint16 shard dtype, got {meta['dtype']}")
        n_toks = int(meta["total_tokens"])
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(n_toks,))
        try:
            bounds = np.load(idx_path)
            with docs_path.open("r", encoding="utf-8") as df:
                doc_lines = [json.loads(ln) for ln in df if ln.strip()]

            if len(bounds) != len(doc_lines):
                raise AssertionError(f"Boundary index vs docs count mismatch in {bin_path.name}")

            for row_idx, dmeta in enumerate(doc_lines):
                src_rec = next(src_iter)
                start_tok = int(bounds[row_idx, 0])
                tok_len = int(bounds[row_idx, 1])
                if start_tok != int(dmeta["start_token"]) or tok_len != int(dmeta["token_count"]):
                    raise AssertionError(f"Offset mismatch at shard {shard['shard_index']} row {row_idx}")

                raw_arr = mm[start_tok : start_tok + tok_len]
                ids_list = raw_arr.tolist()
                if len(ids_list) >= 2 and ids_list[0] == bos_id and ids_list[-1] == eos_id:
                    bos_eos_ok += 1

                reconstructed = tokenizer.decode(ids_list, skip_special_tokens=True)
                if reconstructed == src_rec["text"]:
                    exact_matches += 1
                else:
                    mismatches += 1

                if (
                    str(dmeta.get("doc_id")) == str(src_rec.get("doc_id"))
                    and str(dmeta.get("doc_hash")) == str(src_rec.get("doc_hash"))
                    and str(dmeta.get("license")) == str(src_rec.get("license"))
                    and str(dmeta.get("dataset_name")) == str(src_rec.get("dataset_name"))
                ):
                    provenance_ok += 1

                doc_hashes.add(str(dmeta["doc_hash"]))
                src_docids.add((str(dmeta["source_id"]), str(dmeta["doc_id"])))
                reconstructed_sha.add(hashlib.sha256(reconstructed.encode("utf-8")).hexdigest())
                verified_docs += 1
        finally:
            mmap_obj = getattr(mm, "_mmap", None)
            del mm
            if mmap_obj is not None:
                mmap_obj.close()

    try:
        next(src_iter)
        raise AssertionError(f"Extra unconsumed source docs remain in {split_name}!")
    except StopIteration:
        pass

    return (
        {
            "split": split_name,
            "verified_documents": verified_docs,
            "exact_reconstructions": exact_matches,
            "reconstruction_mismatches": mismatches,
            "bos_eos_verified": bos_eos_ok,
            "provenance_verified": provenance_ok,
            "verification_seconds": round(time.perf_counter() - t0, 3),
        },
        {"doc_hashes": doc_hashes, "src_docids": src_docids, "reconstructed_sha": reconstructed_sha},
    )


def _verify_memmap_loaders_and_model_compatibility(
    train_dir: Path,
    val_dir: Path,
    model_cfg_path: Path,
    tok: ORBITTokenizer,
) -> Dict[str, Any]:
    """Verify MemmapTokenDataset, MultiShardMemmapDataset, DocumentMemmapDataset, masking, and ORBITModel."""
    cfg = ORBITConfig.from_json(model_cfg_path)
    ctx = cfg.context_length
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)

    # 1. Single-shard MemmapTokenDataset smoke verification
    first_train_bin = sorted(train_dir.glob("*.bin"))[0]
    with MemmapTokenDataset(first_train_bin, context_length=ctx, eos_token_id=eos_id) as single_ds:
        x0, y0 = single_ds[0]
        single_samples = len(single_ds)

    # 2. MultiShardMemmapDataset packed verification + boundary target masking + 4D mask
    with MultiShardMemmapDataset(train_dir, context_length=ctx, eos_token_id=eos_id) as packed_train, \
         MultiShardMemmapDataset(val_dir, context_length=ctx, eos_token_id=eos_id) as packed_val:
        packed_train_len = len(packed_train)
        packed_val_len = len(packed_val)
        px, py, seg_ids = packed_train.get_with_document_ids(0)
        packed_mask = build_document_causal_mask(seg_ids)

        # Verify EOS -> next BOS positions inside packed target are masked (-100)
        eos_positions = (px == eos_id).nonzero(as_tuple=False).flatten()
        eos_targets_masked = bool(torch.all(py[eos_positions] == -100).item()) if eos_positions.numel() > 0 else True

        packed_loader = create_dataloader(packed_train, batch_size=2, shuffle=False, pad_token_id=pad_id)
        bx_p, by_p, bmask_p = next(iter(packed_loader))

    # 3. DocumentMemmapDataset document-aligned verification + read-only ORBITModel forward pass
    model = ORBITModel(cfg)
    model.eval()
    with DocumentMemmapDataset(train_dir, context_length=ctx) as doc_train, \
         DocumentMemmapDataset(val_dir, context_length=ctx) as doc_val:
        doc_train_windows = len(doc_train)
        doc_val_windows = len(doc_val)
        doc_loader = create_dataloader(doc_val, batch_size=4, shuffle=False, pad_token_id=pad_id)
        bx_d, by_d, bmask_d = next(iter(doc_loader))
        with torch.no_grad():
            out_doc = model(bx_d, targets=by_d, attention_mask=bmask_d)
            out_packed = model(bx_p, targets=by_p, attention_mask=bmask_p)

    return {
        "context_length": ctx,
        "single_shard_samples": single_samples,
        "single_shard_sample_shape": list(x0.shape),
        "packed_train_windows": packed_train_len,
        "packed_val_windows": packed_val_len,
        "packed_eos_transition_masked": eos_targets_masked,
        "packed_4d_mask_shape": list(packed_mask.shape),
        "doc_aligned_train_windows": doc_train_windows,
        "doc_aligned_val_windows": doc_val_windows,
        "doc_aligned_forward_logits_shape": list(out_doc.logits.shape),
        "doc_aligned_loss_finite": bool(torch.isfinite(out_doc.loss).item()),
        "packed_forward_logits_shape": list(out_packed.logits.shape),
        "packed_loss_finite": bool(torch.isfinite(out_packed.loss).item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare uint16 memory-mapped tokenized datasets (Phase 13).")
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1",
    )
    parser.add_argument(
        "--split-metadata",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "split_metadata.json",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model_config.json",
    )
    parser.add_argument("--max-tokens-per-shard", type=int, default=25_000_000)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for parallel document encoding (0 = safe auto based on available RAM).",
    )
    args = parser.parse_args()

    avail_gb = psutil.virtual_memory().available / (1024**3)
    if args.workers > 0:
        num_workers = args.workers
    elif avail_gb >= 4.0:
        num_workers = 4
    elif avail_gb >= 1.8:
        num_workers = 2
    else:
        num_workers = 1
    print(f"Using workers={num_workers} (available RAM={avail_gb:.2f} GB)", flush=True)

    # 1. Load production tokenizer and validate model compatibility
    tok_dir = args.tokenizer_dir.resolve()
    tokenizer = ORBITTokenizer.load(tok_dir)
    model_cfg = ORBITConfig.from_json(args.model_config)
    if tokenizer.vocab_size != 8000 or tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size={tokenizer.vocab_size} incompatible with expected 8000 / model {model_cfg.vocab_size}"
        )
    if (
        tokenizer.pad_token_id != model_cfg.pad_token_id
        or tokenizer.bos_token_id != model_cfg.bos_token_id
        or tokenizer.eos_token_id != model_cfg.eos_token_id
        or tokenizer.unk_token_id != model_cfg.unk_token_id
    ):
        raise ValueError("Special token ID mismatch between tokenizer and model_config.json")
    if not tokenizer.vocabulary.has_full_byte_fallback():
        raise ValueError("Production tokenizer missing byte-level fallback symbols.")

    split_meta = json.loads(args.split_metadata.read_text(encoding="utf-8"))
    train_root = (PROJECT_ROOT / "data" / "training").resolve()
    val_root = (PROJECT_ROOT / "data" / "validation").resolve()
    train_files = sorted(Path(p).resolve() for p in split_meta["train_files"])
    val_files = sorted(Path(p).resolve() for p in split_meta["val_files"])
    for p in train_files:
        if train_root not in p.parents:
            raise ValueError(f"Training file {p} escapes {train_root}")
    for p in val_files:
        if val_root not in p.parents:
            raise ValueError(f"Validation file {p} escapes {val_root}")

    protected = [
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "cleaned",
        PROJECT_ROOT / "data" / "deduplicated",
        PROJECT_ROOT / "data" / "training",
        PROJECT_ROOT / "data" / "validation",
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "orbit" / "model",
    ]
    hashes_before = _snapshot_hashes(protected)

    tok_train_dir = PROJECT_ROOT / "data" / "tokenized" / "training"
    tok_val_dir = PROJECT_ROOT / "data" / "tokenized" / "validation"
    manifests_dir = PROJECT_ROOT / "data" / "manifests"

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)
    stop_mon = threading.Event()

    def _mon() -> None:
        nonlocal peak_rss_mb
        while not stop_mon.is_set():
            rss = proc.memory_info().rss
            try:
                for child in proc.children(recursive=True):
                    rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            rss_mb = rss / (1024**2)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb
            stop_mon.wait(0.25)

    mon_thread = threading.Thread(target=_mon, daemon=True)
    mon_thread.start()
    t_all0 = time.perf_counter()
    try:
        train_summary, train_shards = _tokenize_split(
            split_name="training",
            input_files=train_files,
            out_dir=tok_train_dir,
            prefix="train_tokens",
            tokenizer=tokenizer,
            tokenizer_dir=tok_dir,
            max_tokens_per_shard=args.max_tokens_per_shard,
            workers=num_workers,
        )
        val_summary, val_shards = _tokenize_split(
            split_name="validation",
            input_files=val_files,
            out_dir=tok_val_dir,
            prefix="val_tokens",
            tokenizer=tokenizer,
            tokenizer_dir=tok_dir,
            max_tokens_per_shard=args.max_tokens_per_shard,
            workers=num_workers,
        )

        print("Verifying exact document reconstruction from memmap shards...", flush=True)
        train_rec_report, train_sets = _verify_memmap_reconstruction_and_provenance(
            "training", train_files, train_shards, tokenizer
        )
        val_rec_report, val_sets = _verify_memmap_reconstruction_and_provenance(
            "validation", val_files, val_shards, tokenizer
        )

        loader_report = _verify_memmap_loaders_and_model_compatibility(
            tok_train_dir, tok_val_dir, args.model_config, tokenizer
        )
    finally:
        stop_mon.set()
        mon_thread.join(timeout=2)

    total_seconds = round(time.perf_counter() - t_all0, 3)
    peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)

    overlap_report = {
        "doc_hash_overlap": len(train_sets["doc_hashes"] & val_sets["doc_hashes"]),
        "source_id_doc_id_overlap": len(train_sets["src_docids"] & val_sets["src_docids"]),
        "reconstructed_text_sha256_overlap": len(train_sets["reconstructed_sha"] & val_sets["reconstructed_sha"]),
    }

    hashes_after = _snapshot_hashes(protected)
    hash_mismatches = [
        k for k in set(hashes_before) | set(hashes_after) if hashes_before.get(k) != hashes_after.get(k)
    ]

    def _rel_shards(shards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for s in shards:
            out.append(
                {
                    "shard_index": s["shard_index"],
                    "bin_file": str(Path(s["bin_path"]).relative_to(PROJECT_ROOT)),
                    "idx_file": str(Path(s["idx_path"]).relative_to(PROJECT_ROOT)),
                    "docs_file": str(Path(s["docs_path"]).relative_to(PROJECT_ROOT)),
                    "meta_file": str(Path(s["meta_path"]).relative_to(PROJECT_ROOT)),
                    "bin_bytes": s["bin_bytes"],
                    "bin_sha256": _sha256_file(Path(s["bin_path"])),
                    "dtype": s["dtype"],
                    "total_tokens": s["total_tokens"],
                    "num_documents": s["num_documents"],
                    "min_token_id": s["min_token_id"],
                    "max_token_id": s["max_token_id"],
                }
            )
        return out

    manifest = {
        "manifest_version": "0.1",
        "phase": "phase_13_tokenized_dataset",
        "tokenizer_dir": str(tok_dir.relative_to(PROJECT_ROOT)),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_config_sha256": _sha256_file(tok_dir / "tokenizer_config.json"),
        "tokenizer_vocab_sha256": _sha256_file(tok_dir / "vocab.json"),
        "split_metadata_sha256": _sha256_file(args.split_metadata),
        "special_tokens": {
            "pad_token_id": tokenizer.pad_token_id,
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "unk_token_id": tokenizer.unk_token_id,
        },
        "storage_dtype": "uint16",
        "max_tokens_per_shard": args.max_tokens_per_shard,
        "training_shards": _rel_shards(train_shards),
        "validation_shards": _rel_shards(val_shards),
    }
    manifest_path = manifests_dir / "tokenized_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "phase": "phase_13_tokenized_dataset_report",
        "tokenizer_check": {
            "tokenizer_dir": str(tok_dir.relative_to(PROJECT_ROOT)),
            "vocab_size": tokenizer.vocab_size,
            "num_merges": len(tokenizer.merges),
            "full_byte_fallback": tokenizer.vocabulary.has_full_byte_fallback(),
            "model_vocab_size": model_cfg.vocab_size,
            "special_token_ids": manifest["special_tokens"],
        },
        "runtime_metrics": {
            "total_elapsed_seconds": total_seconds,
            "polled_peak_rss_mb": round(peak_rss_mb, 2),
            "os_peak_working_set_mb": peak_wset_mb,
            "c_drive_free_gb": round(psutil.disk_usage("C:\\").free / (1024**3), 3),
        },
        "training": train_summary,
        "validation": val_summary,
        "reconstruction_and_provenance": {
            "training": train_rec_report,
            "validation": val_rec_report,
        },
        "train_validation_overlap": overlap_report,
        "memmap_and_boundary_masking_checks": loader_report,
        "integrity_checks": {
            "protected_files_checked": len(hashes_before),
            "protected_files_mismatch_count": len(hash_mismatches),
            "protected_file_mismatches": hash_mismatches,
        },
    }
    report_path = manifests_dir / "tokenized_dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved manifest -> {manifest_path}")
    print(f"Saved report   -> {report_path}")
    print(
        json.dumps(
            {
                "train_docs": train_summary["num_documents"],
                "train_tokens": train_summary["total_tokens"],
                "train_bin_mb": train_summary["binary_mb"],
                "val_docs": val_summary["num_documents"],
                "val_tokens": val_summary["total_tokens"],
                "val_bin_mb": val_summary["binary_mb"],
                "train_reconstruction_mismatches": train_rec_report["reconstruction_mismatches"],
                "val_reconstruction_mismatches": val_rec_report["reconstruction_mismatches"],
                "overlap": overlap_report,
                "protected_files_mismatch_count": len(hash_mismatches),
                "total_elapsed_seconds": total_seconds,
                "polled_peak_rss_mb": report["runtime_metrics"]["polled_peak_rss_mb"],
            },
            indent=2,
        )
    )
    if (
        hash_mismatches
        or train_rec_report["reconstruction_mismatches"]
        or val_rec_report["reconstruction_mismatches"]
        or any(v > 0 for v in overlap_report.values())
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
