"""Phase 8.1 — 100,000-Document Multilingual Dataset Pipeline Stress Test."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List

import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data import (
    DatasetManifest,
    DatasetSourceRecord,
    DocumentSplitter,
    MemmapShardWriter,
    MemmapTokenDataset,
    MemoryLimitExceededError,
)
from orbit.data.pipeline import run_dataset_pipeline

EN_WORDS = [
    "orbit", "transformer", "attention", "gradient", "matrix", "vector", "sequence",
    "token", "context", "inference", "kernel", "memory", "pipeline", "decoder",
    "residual", "layer", "entropy", "softmax", "tensor", "learning", "network",
    "corpus", "research", "signal", "logic", "model", "compute", "balance", "window",
]
TE_WORDS = [
    "తెలుగు", "భాష", "నమూనా", "పరిశోధన", "విజ్ఞానం", "గణితం", "సాంకేతికం", "వాక్యం",
    "సమాచారం", "అధ్యయనం", "ప్రయోగం", "కంప్యూటర్", "అభివృద్ధి", "శక్తి", "ప్రక్రియ",
    "సమతుల్యత", "జ్ఞానం", "నిర్మాణం", "ఫలితం", "పద్ధతి", "ప్రమాణం", "వివరణ",
]
HI_WORDS = [
    "हिन्दी", "भाषा", "मॉडल", "शोध", "विज्ञान", "गणित", "तकनीक", "वाक्य",
    "सूचना", "अध्ययन", "प्रयोग", "कंप्यूटर", "विकास", "ऊर्जा", "प्रक्रिया",
    "संतुलन", "ज्ञान", "निर्माण", "परिणाम", "पद्धति", "मानक", "विवरण",
]
TA_WORDS = [
    "தமிழ்", "மொழி", "மாதிரி", "ஆய்வு", "அறிவியல்", "கணிதம்", "தொழில்நுட்பம்", "வாக்கியம்",
    "தகவல்", "கல்வி", "பரிசோதனை", "கணினி", "வளர்ச்சி", "ஆற்றல்", "செயல்முறை",
    "சமநிலை", "அறிவு", "அமைப்பு", "முடிவு", "முறை", "தரம்", "விளக்கம்",
]
EMOJIS_SPECIAL = ["🚀", "🤖", "👨‍👩‍👧‍👦", "∑", "∀", "∈", "ℝ", "—", "café", "Ω", "≠", "≤"]


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _snapshot_checkpoints(ckpt_dir: Path) -> Dict[str, str]:
    snap: Dict[str, str] = {}
    for p in sorted(ckpt_dir.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[str(p.relative_to(ckpt_dir))] = h
    return snap


def _make_unique_doc(rng: random.Random, lang: str, idx: int, long_doc: bool = False) -> str:
    n_words = 140 if long_doc else rng.randint(16, 26)
    if lang == "en":
        toks = [rng.choice(EN_WORDS) for _ in range(n_words)]
        base = " ".join(toks)
        return f"[EN-{idx}] {base}. Metric={idx * 17 % 997}."
    if lang == "te":
        toks = [rng.choice(TE_WORDS) for _ in range(n_words)]
        return f"అంశం {idx}: " + " ".join(toks) + "।"
    if lang == "hi":
        toks = [rng.choice(HI_WORDS) for _ in range(n_words)]
        return f"विषय {idx}: " + " ".join(toks) + "।"
    if lang == "ta":
        toks = [rng.choice(TA_WORDS) for _ in range(n_words)]
        return f"பொருள் {idx}: " + " ".join(toks) + "."
    # mixed with code, math, emojis, and all 4 scripts
    parts = (
        [rng.choice(EN_WORDS) for _ in range(max(4, n_words // 4))]
        + [rng.choice(TE_WORDS) for _ in range(max(4, n_words // 4))]
        + [rng.choice(HI_WORDS) for _ in range(max(4, n_words // 4))]
        + [rng.choice(TA_WORDS) for _ in range(max(4, n_words // 4))]
        + [rng.choice(EMOJIS_SPECIAL) for _ in range(3)]
    )
    rng.shuffle(parts)
    return f"Mix#{idx}: " + " ".join(parts) + f" | f(x)=x^{idx % 9 + 1}"


def generate_100k_corpus(raw_root: Path, seed: int = 2026) -> tuple[Path, dict]:
    rng = random.Random(seed)
    for sub in ("en", "te", "hi", "ta", "mixed"):
        (raw_root / sub).mkdir(parents=True, exist_ok=True)

    # Counts summing to exactly 100,000 raw records:
    # 92,000 unique (18k en, 18k te, 18k hi, 18k ta, 19.5k mixed, 500 long)
    #  5,000 exact duplicates
    #  2,000 near duplicates (tiny suffix punctuation/char tweak)
    #    500 empty / whitespace / short docs
    #    500 corrupted UTF-8 bytes + malformed JSONL + mojibake docs
    counts = {
        "unique_en": 18000,
        "unique_te": 18000,
        "unique_hi": 18000,
        "unique_ta": 18000,
        "unique_mixed": 19500,
        "unique_long": 500,
        "exact_dups": 5000,
        "near_dups": 2000,
        "empty_or_short": 500,
        "corrupted": 500,
    }
    assert sum(counts.values()) == 100000

    # Generate unique documents per language into JSONL + TXT files
    en_pool: List[str] = []
    mixed_pool: List[str] = []

    en_path = raw_root / "en" / "en_stress.txt"
    with en_path.open("w", encoding="utf-8") as f:
        for i in range(counts["unique_en"]):
            txt = _make_unique_doc(rng, "en", i)
            if i < 2000:
                en_pool.append(txt)
            f.write(txt + "\n\n")
        # Add 100 long English docs inside en_stress.txt
        for i in range(100):
            f.write(_make_unique_doc(rng, "en", 100000 + i, long_doc=True) + "\n\n")
        # Inject 2500 exact duplicates in TXT
        for i in range(2500):
            f.write(en_pool[i % len(en_pool)] + "\n\n")
        # Inject 1000 near duplicates in TXT (replace final period with ' !' or add single space+word)
        for i in range(1000):
            base = en_pool[i]
            f.write(base[:-1] + "!\n\n")
        # Inject 250 short/whitespace-only paragraphs (dropped by min_chars=16)
        for i in range(250):
            f.write("tiny\n\n")

    te_path = raw_root / "te" / "te_stress.jsonl"
    with te_path.open("w", encoding="utf-8") as f:
        for i in range(counts["unique_te"]):
            txt = _make_unique_doc(rng, "te", i)
            f.write(json.dumps({"id": f"te_{i}", "text": txt}, ensure_ascii=False) + "\n")
        for i in range(100):
            txt = _make_unique_doc(rng, "te", 100000 + i, long_doc=True)
            f.write(json.dumps({"id": f"te_long_{i}", "text": txt}, ensure_ascii=False) + "\n")

    hi_path = raw_root / "hi" / "hi_stress.jsonl"
    with hi_path.open("w", encoding="utf-8") as f:
        for i in range(counts["unique_hi"]):
            txt = _make_unique_doc(rng, "hi", i)
            f.write(json.dumps({"id": f"hi_{i}", "text": txt}, ensure_ascii=False) + "\n")
        for i in range(100):
            txt = _make_unique_doc(rng, "hi", 100000 + i, long_doc=True)
            f.write(json.dumps({"id": f"hi_long_{i}", "text": txt}, ensure_ascii=False) + "\n")

    ta_path = raw_root / "ta" / "ta_stress.jsonl"
    with ta_path.open("w", encoding="utf-8") as f:
        for i in range(counts["unique_ta"]):
            txt = _make_unique_doc(rng, "ta", i)
            f.write(json.dumps({"id": f"ta_{i}", "text": txt}, ensure_ascii=False) + "\n")
        for i in range(100):
            txt = _make_unique_doc(rng, "ta", 100000 + i, long_doc=True)
            f.write(json.dumps({"id": f"ta_long_{i}", "text": txt}, ensure_ascii=False) + "\n")

    # Mixed JSONL holds remaining unique, long, exact dups, near dups, empty docs, and malformed JSONL + UTF-8 bytes
    mixed_path = raw_root / "mixed" / "mixed_stress.jsonl"
    with mixed_path.open("wb") as fb:
        for i in range(counts["unique_mixed"]):
            txt = _make_unique_doc(rng, "mixed", i)
            if i < 2000:
                mixed_pool.append(txt)
            fb.write((json.dumps({"id": f"mix_{i}", "text": txt}, ensure_ascii=False) + "\n").encode("utf-8"))
        for i in range(100):
            txt = _make_unique_doc(rng, "mixed", 100000 + i, long_doc=True)
            fb.write((json.dumps({"id": f"mix_long_{i}", "text": txt}, ensure_ascii=False) + "\n").encode("utf-8"))
        for i in range(2500):
            fb.write((json.dumps({"id": f"mix_edup_{i}", "text": mixed_pool[i % len(mixed_pool)]}, ensure_ascii=False) + "\n").encode("utf-8"))
        for i in range(1000):
            base = mixed_pool[i]
            fb.write((json.dumps({"id": f"mix_ndup_{i}", "text": base + " !"}, ensure_ascii=False) + "\n").encode("utf-8"))
        for i in range(250):
            fb.write((json.dumps({"id": f"mix_empty_{i}", "text": "   "}) + "\n").encode("utf-8"))
        # 250 corrupted UTF-8 binary lines + 250 malformed JSON lines
        for i in range(250):
            fb.write(b'{"id":"bad_utf8","text":"corrupt \xff\xfe\xfd bytes"}\n')
        for i in range(250):
            fb.write(b"{corrupted_json_record_missing_quotes\n")

    manifest = DatasetManifest(
        description="100,000-document controlled multilingual stress test manifest",
        sources=[
            DatasetSourceRecord("stress_en", "Stress EN", "en", "synthetic://stress/en", "MIT", "txt", "en/en_stress.txt"),
            DatasetSourceRecord("stress_te", "Stress TE", "te", "synthetic://stress/te", "MIT", "jsonl", "te/te_stress.jsonl"),
            DatasetSourceRecord("stress_hi", "Stress HI", "hi", "synthetic://stress/hi", "MIT", "jsonl", "hi/hi_stress.jsonl"),
            DatasetSourceRecord("stress_ta", "Stress TA", "ta", "synthetic://stress/ta", "MIT", "jsonl", "ta/ta_stress.jsonl"),
            DatasetSourceRecord("stress_mixed", "Stress MIXED", "mixed", "synthetic://stress/mixed", "MIT", "jsonl", "mixed/mixed_stress.jsonl"),
        ],
    )
    manifest_path = raw_root.parent / "manifests" / "stress_manifest.json"
    manifest.save(manifest_path)
    return manifest_path, counts


def main() -> int:
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_before = _snapshot_checkpoints(ckpt_dir)

    gpu_alloc_before = torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    peak_rss_mb = proc.memory_info().rss / (1024**2)
    cpu_samples: List[float] = []
    stop_mon = threading.Event()

    def _monitor() -> None:
        nonlocal peak_rss_mb
        while not stop_mon.is_set():
            rss = proc.memory_info().rss / (1024**2)
            if rss > peak_rss_mb:
                peak_rss_mb = rss
            cpu_samples.append(proc.cpu_percent(interval=None))
            stop_mon.wait(0.1)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_root = root / "data"

        t_gen0 = time.perf_counter()
        manifest_path, counts = generate_100k_corpus(data_root / "raw", seed=2026)
        gen_time = round(time.perf_counter() - t_gen0, 3)
        raw_size_mb = round(_dir_size_bytes(data_root / "raw") / (1024**2), 3)

        mon_thread = threading.Thread(target=_monitor, daemon=True)
        mon_thread.start()
        t_pipe0 = time.perf_counter()
        try:
            summary = run_dataset_pipeline(
                manifest_path=manifest_path,
                raw_root=data_root / "raw",
                cleaned_root=data_root / "cleaned",
                dedup_root=data_root / "deduplicated",
                train_dir=data_root / "training",
                val_dir=data_root / "validation",
                manifests_dir=data_root / "manifests",
                config={
                    "ingestion": {"txt_split_mode": "blankline", "encoding_fallback": False},
                    "cleaning": {"min_chars": 16, "max_chars": 200000, "max_replacement_ratio": 0.02},
                    "deduplication": {
                        "exact_normalize": True,
                        "use_disk_index": True,
                        "enable_near_dedup": True,
                        "near_dedup_max_hamming": 3,
                        "near_dedup_ngram_size": 5,
                    },
                    "splitting": {
                        "seed": 42,
                        "val_ratio": 0.05,
                        "shard_max_docs": 20000,
                        "shard_max_mb": 64.0,
                    },
                    "memory_safety": {
                        "max_rss_mb": 4096.0,
                        "max_system_ram_percent": 92.0,
                        "check_every_docs": 1000,
                    },
                },
            )

            # Verify multi-shard creation and zero full-SHA256 leakage across train & val
            train_files = [Path(p) for p in summary.split["train_files"]]
            val_files = [Path(p) for p in summary.split["val_files"]]
            train_sha = set()
            val_sha = set()
            lang_sample_seen = {"en": False, "te": False, "hi": False, "ta": False, "mixed": False}
            emoji_preserved = False

            for tf in train_files:
                for line in tf.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    train_sha.add(hashlib.sha256(rec["text"].encode("utf-8")).hexdigest())
                    if rec["detected_language"] in lang_sample_seen:
                        lang_sample_seen[rec["detected_language"]] = True
                    if "🚀" in rec["text"] and "👨‍👩‍👧‍👦" in rec["text"]:
                        emoji_preserved = True

            for vf in val_files:
                for line in vf.read_text(encoding="utf-8").splitlines():
                    rec = json.loads(line)
                    val_sha.add(hashlib.sha256(rec["text"].encode("utf-8")).hexdigest())

            assert train_sha.isdisjoint(val_sha), "Full SHA-256 document leakage detected!"
            assert all(lang_sample_seen.values()), f"Missing languages in output: {lang_sample_seen}"
            assert emoji_preserved, "Emoji / ZWJ preservation failed!"

            # Deterministic split re-verification on deduplicated files
            dedup_files = sorted((data_root / "deduplicated").rglob("*.jsonl"))
            re_split = DocumentSplitter(seed=42, val_ratio=0.05, shard_max_docs=20000).split_jsonl_files(
                dedup_files,
                train_dir=root / "recheck_train",
                val_dir=root / "recheck_val",
            )
            recheck_val_sha = {
                hashlib.sha256(json.loads(ln)["text"].encode("utf-8")).hexdigest()
                for vf in re_split.val_files
                for ln in Path(vf).read_text(encoding="utf-8").splitlines()
            }
            assert recheck_val_sha == val_sha, "Non-deterministic train/val split detected!"

            # Memory-mapped storage stress test (1,000,000 synthetic tokens -> ~2 MB .bin)
            t_mmap0 = time.perf_counter()
            bin_path = root / "stress_tokens.bin"
            with MemmapShardWriter(bin_path, vocab_size=8000, metadata={"split": "stress"}) as mw:
                chunk = list(range(4, 5004))
                for _ in range(200):
                    mw.append_tokens(chunk)
            mmap_ds = MemmapTokenDataset(bin_path, context_length=256, stride=256)
            try:
                x0, y0 = mmap_ds[0]
                x_last, y_last = mmap_ds[len(mmap_ds) - 1]
                assert x0.shape == (256,) and torch.equal(x0[1:], y0[:-1])
                assert len(x_last) > 0
            finally:
                mmap_ds.close()
            mmap_time = round(time.perf_counter() - t_mmap0, 3)
            mmap_size_mb = round(bin_path.stat().st_size / (1024**2), 3)
        finally:
            stop_mon.set()
            mon_thread.join(timeout=2)

        pipe_time = round(time.perf_counter() - t_pipe0, 3)
        peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / (1024**2), 2)
        cleaned_mb = round(_dir_size_bytes(data_root / "cleaned") / (1024**2), 3)
        dedup_mb = round(_dir_size_bytes(data_root / "deduplicated") / (1024**2), 3)
        train_mb = round(_dir_size_bytes(data_root / "training") / (1024**2), 3)
        val_mb = round(_dir_size_bytes(data_root / "validation") / (1024**2), 3)

        # Verify MemoryGuard safe abort on tight limit
        guard_aborted = False
        try:
            run_dataset_pipeline(
                manifest_path=manifest_path,
                raw_root=data_root / "raw",
                cleaned_root=root / "guard_c",
                dedup_root=root / "guard_d",
                train_dir=root / "guard_t",
                val_dir=root / "guard_v",
                manifests_dir=root / "guard_m",
                config={"memory_safety": {"max_rss_mb": 1.0, "check_every_docs": 1}},
            )
        except MemoryLimitExceededError:
            guard_aborted = True
        assert guard_aborted, "MemoryGuard failed to abort on low max_rss_mb!"

    gpu_alloc_after = torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0
    assert gpu_alloc_before == 0 and gpu_alloc_after == 0, "Unexpected GPU allocation during CPU data pipeline!"

    ckpt_after = _snapshot_checkpoints(ckpt_dir)
    assert ckpt_before == ckpt_after, "Checkpoints directory was modified during stress test!"

    ing_summary = {
        "files_processed": summary.ingestion["files_processed"],
        "documents_yielded": summary.ingestion["documents_yielded"],
        "empty_documents": summary.ingestion["empty_documents"],
        "corrupted_documents": summary.ingestion["corrupted_documents"],
        "encoding_issues_count": len(summary.ingestion["encoding_issues"]),
        "sample_encoding_issues": summary.ingestion["encoding_issues"][:4],
    }

    report = {
        "injected_ground_truth": counts,
        "timings_seconds": {
            "corpus_generation": gen_time,
            "full_pipeline_plus_validation": pipe_time,
            "memmap_1m_tokens": mmap_time,
        },
        "hardware_metrics": {
            "polled_peak_rss_mb": round(peak_rss_mb, 2),
            "os_peak_working_set_mb": peak_wset_mb,
            "pipeline_rss_start_mb": summary.rss_start_mb,
            "pipeline_rss_end_mb": summary.rss_end_mb,
            "avg_process_cpu_percent_across_cores": round(sum(cpu_samples) / max(1, len(cpu_samples)), 1),
            "max_process_cpu_percent_across_cores": round(max(cpu_samples) if cpu_samples else 0.0, 1),
            "gpu_vram_allocated_mb": round(gpu_alloc_after / (1024**2), 4),
            "memory_guard_abort_verified": guard_aborted,
        },
        "dataset_sizes_mb": {
            "raw": raw_size_mb,
            "cleaned": cleaned_mb,
            "deduplicated": dedup_mb,
            "training": train_mb,
            "validation": val_mb,
            "memmap_1m_tokens_bin": mmap_size_mb,
        },
        "document_counts": {
            "ingestion": ing_summary,
            "cleaning": summary.cleaning,
            "deduplication": summary.deduplication,
            "split_train": summary.split["train_documents"],
            "split_val": summary.split["val_documents"],
            "train_shard_count": len(train_files),
            "val_shard_count": len(val_files),
            "full_sha256_train_val_overlap": len(train_sha & val_sha),
            "deterministic_split_match": True,
        },
        "train_language_distribution": summary.train_quality["language_distribution"],
        "checkpoints_untouched": ckpt_before == ckpt_after,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
