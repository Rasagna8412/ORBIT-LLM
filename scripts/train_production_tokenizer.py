"""Phase 12 — Train and validate the ORBIT-LLM v1 production multilingual tokenizer.

Trains a deterministic Byte-Level BPE tokenizer (vocab_size=8000) strictly over
data/training/ while holding out data/validation/ completely unseen, saves versioned
artifacts to checkpoints/tokenizer_production_v1/, and runs comprehensive validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.model.orbit_model import ORBITConfig, ORBITModel
from orbit.tokenizer import BPETrainer, ORBITTokenizer, pretokenize
from orbit.tokenizer.tokenizer import DEFAULT_SPECIAL_TOKENS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_hashes(paths: Iterable[Path]) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    for root_dir in paths:
        if root_dir.is_file():
            snap[str(root_dir.relative_to(PROJECT_ROOT))] = _sha256_file(root_dir)
        elif root_dir.is_dir():
            for p in sorted(root_dir.rglob("*")):
                if p.is_file() and p.name != ".gitkeep":
                    snap[str(p.relative_to(PROJECT_ROOT))] = _sha256_file(p)
    return snap


def _resolve_training_shards(split_metadata_path: Path, train_dir: Path) -> List[Path]:
    """Resolve and strictly verify that every training shard resides inside data/training/."""
    train_root = train_dir.resolve()
    forbidden_roots = [
        (PROJECT_ROOT / "data" / d).resolve()
        for d in ("validation", "raw", "cleaned", "deduplicated")
    ]
    meta = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    raw_train_files = meta.get("train_files") or sorted(str(p) for p in train_root.glob("*.jsonl"))

    resolved: List[Path] = []
    for item in raw_train_files:
        p = Path(item).resolve()
        if train_root not in p.parents:
            raise ValueError(f"Training shard {p} is outside required data/training directory {train_root}.")
        for bad in forbidden_roots:
            if bad in p.parents or p == bad:
                raise ValueError(f"Forbidden dataset path inside training shard list: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Training shard missing: {p}")
        resolved.append(p)
    if not resolved:
        raise ValueError("Zero training JSONL shards resolved from training manifest.")
    return sorted(resolved)


def _stream_training_documents(
    shards: List[Path],
    corpus_stats: Dict[str, Any],
) -> Iterator[str]:
    """Stream cleaned document texts strictly from data/training/ preserving boundaries."""
    by_lang: Dict[str, Dict[str, int]] = defaultdict(lambda: {"documents": 0, "bytes": 0, "chars": 0, "words": 0})
    by_source: Counter[str] = Counter()
    total_docs = 0
    total_bytes = 0
    total_chars = 0
    total_words = 0

    for fp in shards:
        with fp.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = rec.get("text")
                if not isinstance(txt, str) or not txt:
                    continue
                total_docs += 1
                utf8_b = len(txt.encode("utf-8"))
                c_len = len(txt)
                w_len = len(txt.split())
                total_bytes += utf8_b
                total_chars += c_len
                total_words += w_len

                lang = str(rec.get("detected_language") or rec.get("declared_language") or "unknown")
                dec_lang = str(rec.get("declared_language") or "unknown")
                by_lang[lang]["documents"] += 1
                by_lang[lang]["bytes"] += utf8_b
                by_lang[lang]["chars"] += c_len
                by_lang[lang]["words"] += w_len
                by_source[str(rec.get("source_id") or "unknown")] += 1
                corpus_stats.setdefault("declared_language_docs", Counter())[dec_lang] += 1

                yield txt

    corpus_stats["total_documents"] = total_docs
    corpus_stats["total_utf8_bytes"] = total_bytes
    corpus_stats["total_utf8_mb"] = round(total_bytes / (1024**2), 3)
    corpus_stats["total_characters"] = total_chars
    corpus_stats["total_words"] = total_words
    corpus_stats["by_detected_language"] = {k: dict(v) for k, v in sorted(by_lang.items())}
    corpus_stats["declared_language_docs"] = dict(sorted(corpus_stats.get("declared_language_docs", {}).items()))
    corpus_stats["by_source"] = dict(sorted(by_source.items()))


def _run_validation_checks(
    tok: ORBITTokenizer,
    tok_dir: Path,
    model_cfg_path: Path,
) -> Dict[str, Any]:
    """Execute all 11 explicit validation checks on the production tokenizer."""
    reloaded = ORBITTokenizer.load(tok_dir)
    base_byte_end = len(set(tok.vocabulary.special_tokens.values())) + 256  # 260

    probes = {
        "english": "ORBIT-LLM trains a decoder-only Transformer on English text with numbers 2026 and symbols (!@#$%).",
        "telugu": "నమస్కారం! తెలుగు భాషలోని అక్షరాలు, గుణింతాలు (క్రియాశీలత, శ్రీ, క్ష) మరియు ఆర్బిట్‌ను పరీక్షిస్తున్నాము.",
        "hindi": "नमस्ते! हिन्दी भाषा के संयुक्त अक्षर (क्ष, त्र, ज्ञ), मात्राएँ और ऑर्बिट-एलएलएम परीक्षण।",
        "tamil": "வணக்கம்! தமிழ் மொழியின் உயிர்மெய் எழுத்துக்கள் (ஸ்ரீ, க்ஷ, தமிழ்) மற்றும் ஆர்பிட் சோதனை.",
        "mixed": (
            "Multilingual ZWNJ/ZWJ & emoji: తెలుగు (ఎల్‌ఎల్‌ఎం) | हिन्दी (ऑर्बिट) | தமிழ் (ஆர்பிட்) | "
            "def loss(x): return x ** 2 + ∑_i y_i | 🚀 🤖 👨‍👩‍👧‍👦 🏳️‍🌈"
        ),
    }

    checks: Dict[str, Any] = {}
    for key, text in probes.items():
        ids = tok.encode(text)
        reloaded_ids = reloaded.encode(text)
        decoded = reloaded.decode(ids)
        in_range = all(0 <= tid < tok.vocab_size for tid in ids)
        if not (decoded == text and ids == reloaded_ids and in_range and len(ids) > 0):
            raise AssertionError(f"Validation probe failed for {key!r}")
        checks[f"{key}_roundtrip"] = {
            "passed": True,
            "chars": len(text),
            "utf8_bytes": len(text.encode("utf-8")),
            "token_count": len(ids),
        }

    # 6. Long document & uninterrupted token run
    long_doc = (probes["mixed"] + "\n") * 250
    long_ids = tok.encode(long_doc)
    long_unbroken = "a" * 3000 + "తె" * 1000 + "हि" * 1000 + "த" * 1000
    unbroken_ids = tok.encode(long_unbroken)
    if tok.decode(long_ids) != long_doc or tok.decode(unbroken_ids) != long_unbroken:
        raise AssertionError("Long document / unbroken token round-trip failed")
    checks["long_documents"] = {
        "passed": True,
        "multi_paragraph_chars": len(long_doc),
        "multi_paragraph_tokens": len(long_ids),
        "unbroken_chars": len(long_unbroken),
        "unbroken_tokens": len(unbroken_ids),
    }

    # 7. Empty input
    empty_enc = tok.encode("")
    empty_dec = tok.decode([])
    empty_bos_eos = tok.encode("", add_bos=True, add_eos=True)
    if empty_enc != [] or empty_dec != "" or empty_bos_eos != [tok.bos_token_id, tok.eos_token_id]:
        raise AssertionError("Empty input check failed")
    checks["empty_input"] = {"passed": True, "encode_empty": empty_enc, "encode_empty_bos_eos": empty_bos_eos}

    # 8. Special tokens
    sp_txt = "Hello ORBIT తెలుగు"
    sp_ids = tok.encode(sp_txt, add_bos=True, add_eos=True)
    lit_parsed = tok.encode("<|bos|>hi<|eos|>", parse_special_tokens=True)
    lit_raw = tok.encode("<|bos|>hi<|eos|>", parse_special_tokens=False)
    special_ok = (
        sp_ids[0] == tok.bos_token_id
        and sp_ids[-1] == tok.eos_token_id
        and tok.decode(sp_ids, skip_special_tokens=True) == sp_txt
        and tok.decode(sp_ids, skip_special_tokens=False) == f"<|bos|>{sp_txt}<|eos|>"
        and lit_parsed[0] == tok.bos_token_id
        and lit_parsed[-1] == tok.eos_token_id
        and tok.bos_token_id not in lit_raw
        and tok.decode(lit_raw, skip_special_tokens=True) == "<|bos|>hi<|eos|>"
    )
    if not special_ok:
        raise AssertionError("Special token check failed")
    checks["special_tokens"] = {
        "passed": True,
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "unk_token_id": tok.unk_token_id,
    }

    # 9. Save/load consistency
    checks["save_load_consistency"] = {
        "passed": (
            reloaded.vocab_size == tok.vocab_size
            and reloaded.merges == tok.merges
            and reloaded.vocabulary.ordered_tokens() == tok.vocabulary.ordered_tokens()
            and reloaded.vocabulary.has_full_byte_fallback()
        ),
        "vocab_size": reloaded.vocab_size,
        "num_merges": len(reloaded.merges),
        "byte_fallback_end_id": base_byte_end - 1,
    }
    if not checks["save_load_consistency"]["passed"]:
        raise AssertionError("Save/load consistency check failed")

    # 10. Invalid token IDs & bad types
    bad_decode = tok.decode([-1, tok.vocab_size, 999999, True, 1.5])  # type: ignore[list-item]
    encode_rejected = False
    decode_rejected = False
    try:
        tok.encode(12345)  # type: ignore[arg-type]
    except TypeError:
        encode_rejected = True
    try:
        tok.decode("not_ids")  # type: ignore[arg-type]
    except TypeError:
        decode_rejected = True
    if bad_decode != "\ufffd" * 5 or not encode_rejected or not decode_rejected:
        raise AssertionError("Invalid token ID / input rejection check failed")
    checks["invalid_token_ids"] = {
        "passed": True,
        "bad_id_decode": bad_decode,
        "non_str_encode_rejected": encode_rejected,
        "non_seq_decode_rejected": decode_rejected,
    }

    # 11. Model embedding compatibility (read-only ORBITConfig + forward pass with untrained ORBITModel)
    model_cfg = ORBITConfig.from_json(model_cfg_path)
    if tok.vocab_size > model_cfg.vocab_size:
        raise ValueError(f"Tokenizer vocab {tok.vocab_size} > model vocab_size {model_cfg.vocab_size}")
    if (
        tok.pad_token_id != model_cfg.pad_token_id
        or tok.bos_token_id != model_cfg.bos_token_id
        or tok.eos_token_id != model_cfg.eos_token_id
        or tok.unk_token_id != model_cfg.unk_token_id
    ):
        raise ValueError("Tokenizer special token IDs do not match model_config.json")

    model = ORBITModel(model_cfg)
    model.eval()
    seqs = [
        tok.encode(probes[k], add_bos=True, add_eos=True)[: model_cfg.context_length]
        for k in ("english", "hindi", "telugu", "tamil", "mixed")
    ]
    max_t = max(len(s) for s in seqs)
    pad_id = int(tok.pad_token_id or 0)
    batch = torch.full((len(seqs), max_t), pad_id, dtype=torch.long)
    for row_idx, seq in enumerate(seqs):
        batch[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    with torch.no_grad():
        out = model(batch)
    logits = out.logits
    if logits.shape != (len(seqs), max_t, model_cfg.vocab_size) or not torch.isfinite(logits).all().item():
        raise AssertionError("Model embedding forward check produced unexpected shape or non-finite logits")
    checks["model_embedding_compatibility"] = {
        "passed": True,
        "model_vocab_size": model_cfg.vocab_size,
        "tokenizer_vocab_size": tok.vocab_size,
        "special_token_ids_match": True,
        "batch_shape": list(batch.shape),
        "logits_shape": list(logits.shape),
        "logits_all_finite": True,
    }
    return checks


def _evaluate_heldout_validation(tok: ORBITTokenizer, val_dir: Path) -> Dict[str, Any]:
    """Evaluate exact round-trip, token fertility, byte fallback, and speed on held-out data/validation/."""
    val_files = sorted(val_dir.glob("*.jsonl"))
    if not val_files:
        raise FileNotFoundError(f"No validation JSONL files found in {val_dir}")

    special_count = len(set(tok.vocabulary.special_tokens.values()))
    byte_fallback_max_id = special_count + 255  # 259 for 4 specials + 256 byte fallback tokens
    unk_id = tok.unk_token_id

    docs_by_group: Dict[str, List[str]] = defaultdict(list)
    total_docs = 0
    for fp in val_files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = rec["text"]
                lang = str(rec.get("detected_language") or rec.get("declared_language") or "unknown")
                docs_by_group[lang].append(txt)
                total_docs += 1

    per_language: Dict[str, Any] = {}
    all_roundtrip_failures = 0

    for lang in sorted(docs_by_group.keys()):
        texts = docs_by_group[lang]
        n_docs = len(texts)
        n_chars = sum(len(t) for t in texts)
        n_bytes = sum(len(t.encode("utf-8")) for t in texts)
        n_words = sum(len(t.split()) for t in texts)

        # Count pretoken chunks before encoding timing
        n_pretok_chunks = sum(len(pretokenize(t)) for t in texts)

        encoded_docs: List[List[int]] = []
        t_enc0 = time.perf_counter()
        for t in texts:
            encoded_docs.append(tok.encode(t, parse_special_tokens=False))
        enc_secs = max(1e-6, time.perf_counter() - t_enc0)

        decoded_docs: List[str] = []
        t_dec0 = time.perf_counter()
        for ids in encoded_docs:
            decoded_docs.append(tok.decode(ids, skip_special_tokens=True))
        dec_secs = max(1e-6, time.perf_counter() - t_dec0)

        roundtrip_ok = 0
        total_toks = 0
        byte_fallback_toks = 0
        unk_toks = 0

        for orig, dec, ids in zip(texts, decoded_docs, encoded_docs):
            if dec == orig:
                roundtrip_ok += 1
            else:
                all_roundtrip_failures += 1
            total_toks += len(ids)
            for tid in ids:
                if unk_id is not None and tid == unk_id:
                    unk_toks += 1
                elif special_count <= tid <= byte_fallback_max_id:
                    byte_fallback_toks += 1

        mb = n_bytes / (1024**2)
        per_language[lang] = {
            "documents": n_docs,
            "roundtrip_passed": roundtrip_ok,
            "roundtrip_exact_rate": round((roundtrip_ok / n_docs) * 100.0, 4) if n_docs else 0.0,
            "total_chars": n_chars,
            "total_utf8_bytes": n_bytes,
            "total_utf8_mb": round(mb, 4),
            "total_words": n_words,
            "total_pretoken_chunks": n_pretok_chunks,
            "total_tokens": total_toks,
            "avg_tokens_per_word": round(total_toks / max(1, n_words), 4),
            "subwords_per_pretoken_chunk": round(total_toks / max(1, n_pretok_chunks), 4),
            "chars_per_token": round(n_chars / max(1, total_toks), 4),
            "utf8_bytes_per_token": round(n_bytes / max(1, total_toks), 4),
            "unk_token_count": unk_toks,
            "single_byte_fallback_tokens": byte_fallback_toks,
            "single_byte_fallback_percent": round((byte_fallback_toks / max(1, total_toks)) * 100.0, 4),
            "encode_seconds": round(enc_secs, 3),
            "encode_mb_per_sec": round(mb / enc_secs, 3),
            "encode_tokens_per_sec": round(total_toks / enc_secs, 1),
            "decode_seconds": round(dec_secs, 3),
            "decode_mb_per_sec": round(mb / dec_secs, 3),
            "decode_tokens_per_sec": round(total_toks / dec_secs, 1),
        }
        print(
            f"[held-out] {lang:<5} | docs={n_docs:>5} | roundtrip={roundtrip_ok}/{n_docs} | "
            f"tok/word={per_language[lang]['avg_tokens_per_word']:.3f} | "
            f"chars/tok={per_language[lang]['chars_per_token']:.2f} | "
            f"byte_fb={per_language[lang]['single_byte_fallback_percent']:.2f}% | "
            f"enc={per_language[lang]['encode_mb_per_sec']:.2f} MB/s",
            flush=True,
        )

    return {
        "validation_files": [str(p.relative_to(PROJECT_ROOT)) for p in val_files],
        "total_documents": total_docs,
        "all_roundtrip_failures": all_roundtrip_failures,
        "per_language": per_language,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ORBIT-LLM v1 production multilingual tokenizer.")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1",
    )
    args = parser.parse_args()

    split_meta_path = PROJECT_ROOT / "data" / "manifests" / "split_metadata.json"
    pilot_manifest_path = PROJECT_ROOT / "data" / "manifests" / "pilot_corpus_manifest.json"
    phase11_report_path = PROJECT_ROOT / "data" / "manifests" / "phase11_validation_report.json"
    model_cfg_path = PROJECT_ROOT / "configs" / "model_config.json"

    train_dir = PROJECT_ROOT / "data" / "training"
    val_dir = PROJECT_ROOT / "data" / "validation"
    train_shards = _resolve_training_shards(split_meta_path, train_dir)

    protected_paths = [
        PROJECT_ROOT / "checkpoints" / "tokenizer_smoke",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "orbit" / "model",
        val_dir,
    ]
    protected_before = _snapshot_hashes(protected_paths)
    train_hashes = {str(p.relative_to(PROJECT_ROOT)): _sha256_file(p) for p in train_shards}

    stop_flag = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True
        print(f"\nReceived signal {signum}; requesting graceful stop after current atomic step...", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)
    stop_mon = threading.Event()

    def _monitor_ram() -> None:
        nonlocal peak_rss_mb
        while not stop_mon.is_set():
            rss = proc.memory_info().rss / (1024**2)
            if rss > peak_rss_mb:
                peak_rss_mb = rss
            stop_mon.wait(0.25)

    mon_thread = threading.Thread(target=_monitor_ram, daemon=True)
    mon_thread.start()

    corpus_stats: Dict[str, Any] = {}
    t_train0 = time.perf_counter()

    def _progress(stage: str, info: Dict[str, Any]) -> None:
        elapsed = time.perf_counter() - t_train0
        rss_now = proc.memory_info().rss / (1024**2)
        if stage == "pretokenize":
            mb = info["total_bytes"] / (1024**2)
            print(
                f"[{elapsed:6.1f}s] pretokenize: docs={info['docs_processed']:,}, "
                f"text={mb:.1f} MB, unique_chunks={info['unique_chunks']:,}, rss={rss_now:.0f} MB",
                flush=True,
            )
        elif stage == "index_ready":
            print(
                f"[{elapsed:6.1f}s] index ready: unique_chunks={info['unique_chunks']:,}, "
                f"mergeable_words={info['mergeable_words']:,}, candidate_pairs={info['candidate_pairs']:,}, "
                f"rss={rss_now:.0f} MB",
                flush=True,
            )
        elif stage == "merge":
            print(
                f"[{elapsed:6.1f}s] merges: {info['merges_done']:,}/{info['target_merges']:,} "
                f"(vocab={info['vocab_size']:,}, last_freq={info['last_pair_freq']:,}, rss={rss_now:.0f} MB)",
                flush=True,
            )

    try:
        trainer = BPETrainer(
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            special_tokens=DEFAULT_SPECIAL_TOKENS,
        )
        result = trainer.train_from_texts(
            _stream_training_documents(train_shards, corpus_stats),
            seed=args.seed,
            progress_callback=_progress,
            progress_every_docs=10000,
            progress_every_merges=1000,
            stop_requested=lambda: stop_flag,
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        stop_mon.set()
        mon_thread.join(timeout=2)

    train_seconds = round(time.perf_counter() - t_train0, 3)

    if result.interrupted:
        print("Training interrupted gracefully; existing checkpoints remain untouched.", file=sys.stderr)
        return 130

    tokenizer = ORBITTokenizer(
        vocabulary=result.vocabulary,
        merges=result.merges,
        target_vocab_size=result.target_vocab_size,
    )

    training_manifest = {
        "tokenizer_version": "production_v1",
        "training_data_scope": "data/training/ ONLY (validation/raw/cleaned/deduplicated excluded)",
        "validation_excluded": True,
        "seed": args.seed,
        "split_metadata_path": str(split_meta_path.relative_to(PROJECT_ROOT)),
        "split_metadata_sha256": _sha256_file(split_meta_path),
        "pilot_corpus_manifest_sha256": _sha256_file(pilot_manifest_path),
        "phase11_validation_report_sha256": _sha256_file(phase11_report_path),
        "training_shards": [
            {
                "relative_path": rel,
                "size_bytes": (PROJECT_ROOT / rel).stat().st_size,
                "sha256": digest,
            }
            for rel, digest in train_hashes.items()
        ],
        "corpus_statistics": corpus_stats,
    }
    manifest_canonical_bytes = json.dumps(training_manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest_hash = hashlib.sha256(manifest_canonical_bytes).hexdigest()
    training_manifest["training_manifest_sha256"] = manifest_hash

    # Atomic directory save via sibling temp directory to guarantee clean artifact state
    out_dir = args.output_dir.resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out_dir.parent)) as tmp_dir:
        stage_dir = Path(tmp_dir) / "stage"
        tokenizer.save(stage_dir)

        cfg_path = stage_dir / "tokenizer_config.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data.update(
            {
                "tokenizer_version": "production_v1",
                "seed": args.seed,
                "min_frequency": args.min_frequency,
                "training_manifest_sha256": manifest_hash,
                "num_byte_fallback_tokens": 256,
                "byte_fallback_id_range": [len(DEFAULT_SPECIAL_TOKENS), len(DEFAULT_SPECIAL_TOKENS) + 255],
            }
        )
        cfg_path.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
        (stage_dir / "training_manifest.json").write_text(
            json.dumps(training_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Evaluate 11 explicit checks & held-out validation split before final report write
        validation_checks = _run_validation_checks(tokenizer, stage_dir, model_cfg_path)
        heldout_eval = _evaluate_heldout_validation(tokenizer, val_dir)
        if heldout_eval["all_roundtrip_failures"] != 0:
            raise AssertionError(
                f"Held-out validation had {heldout_eval['all_roundtrip_failures']} roundtrip failures!"
            )

        protected_after = _snapshot_hashes(protected_paths)
        mismatches = [
            k for k in set(protected_before) | set(protected_after) if protected_before.get(k) != protected_after.get(k)
        ]

        peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)
        report = {
            "tokenizer_version": "production_v1",
            "target_vocab_size": result.target_vocab_size,
            "actual_vocab_size": result.achieved_vocab_size,
            "reached_target_vocab": result.reached_target_vocab,
            "num_bpe_merges": len(result.merges),
            "min_frequency": args.min_frequency,
            "seed": args.seed,
            "training_corpus": {
                **corpus_stats,
                "num_pretoken_chunks": result.num_corpus_chunks,
                "unique_pretoken_chunks": result.unique_corpus_chunks,
                "total_bytes_processed": result.total_bytes_processed,
            },
            "runtime_metrics": {
                "training_seconds": train_seconds,
                "polled_peak_rss_mb": round(peak_rss_mb, 2),
                "os_peak_working_set_mb": peak_wset_mb,
            },
            "validation_suite_checks": validation_checks,
            "heldout_validation_metrics": heldout_eval,
            "integrity_checks": {
                "protected_files_checked": len(protected_before),
                "protected_files_mismatch_count": len(mismatches),
                "protected_file_mismatches": mismatches,
            },
        }
        (stage_dir / "tokenizer_training_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.move(str(stage_dir), str(out_dir))

    print(f"\nSaved production tokenizer -> {out_dir}")
    print(
        json.dumps(
            {
                "target_vocab_size": report["target_vocab_size"],
                "actual_vocab_size": report["actual_vocab_size"],
                "num_bpe_merges": report["num_bpe_merges"],
                "training_seconds": train_seconds,
                "polled_peak_rss_mb": report["runtime_metrics"]["polled_peak_rss_mb"],
                "os_peak_working_set_mb": report["runtime_metrics"]["os_peak_working_set_mb"],
                "protected_files_mismatch_count": report["integrity_checks"]["protected_files_mismatch_count"],
                "heldout_all_roundtrip_failures": heldout_eval["all_roundtrip_failures"],
            },
            indent=2,
        )
    )
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
