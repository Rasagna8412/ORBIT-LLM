"""Experiment script testing 8K, 16K, and 32K configurable BPE vocabularies."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.tokenizer import ORBITTokenizer

PROBE_SAMPLES = {
    "english": "ORBIT-LLM trains a decoder-only Transformer with reproducible tokenization.",
    "telugu": "నమస్కారం! తెలుగు భాషలో టోకెనైజేషన్ ఖచ్చితంగా పనిచేస్తోంది.",
    "hindi": "नमस्ते! हिन्दी भाषा में टोकनाइज़ेशन सटीकता से काम कर रहा है।",
    "tamil": "வணக்கம்! தமிழ் மொழியில் டோக்கனைசேஷன் துல்லியமாக வேலை செய்கிறது.",
    "mixed": "Mixed 2026: ORBIT-LLM | తెలుగు | हिन्दी | தமிழ் | E = mc^2 | 🚀",
    "code": "def step(x, w):\n    return sum(a * b for a, b in zip(x, w))",
}


def _load_sample_corpus() -> List[str]:
    corpus_dir = PROJECT_ROOT / "data" / "tokenizer_corpus"
    return [p.read_text(encoding="utf-8") for p in sorted(corpus_dir.glob("*.txt"))]


def _build_diverse_benchmark_corpus(num_unique_words: int = 38000) -> List[str]:
    """Build a deterministic multilingual + synthetic subword corpus to test 8K/16K/32K merge capacity."""
    base_texts = _load_sample_corpus()
    docs: List[str] = list(base_texts) * 4

    en_roots = ["orbit", "token", "model", "layer", "train", "graph", "logic", "state", "scale", "batch"]
    te_roots = ["తెలుగు", "భాష", "నమూనా", "పరిశోధన", "విజ్ఞానం", "గణితం", "సాంకేతికం", "వాక్యం"]
    hi_roots = ["हिन्दी", "भाषा", "मॉडल", "शोध", "विज्ञान", "गणित", "तकनीक", "वाक्य"]
    ta_roots = ["தமிழ்", "மொழி", "மாதிரி", "ஆய்வு", "அறிவியல்", "கணிதம்", "தொழில்நுட்பம்", "வாக்கியம்"]

    # Generate structured deterministic tokens occurring >= 2 times so BPE can genuinely learn >32K merges
    lines: List[str] = []
    for i in range(num_unique_words):
        lang = i % 4
        if lang == 0:
            w = f"{en_roots[i % len(en_roots)]}_{i:05d}"
        elif lang == 1:
            w = f"{te_roots[i % len(te_roots)]}{i}"
        elif lang == 2:
            w = f"{hi_roots[i % len(hi_roots)]}{i}"
        else:
            w = f"{ta_roots[i % len(ta_roots)]}{i}"
        lines.append(f"{w} {w}")
    # Repeat full synthetic block twice and chunk into documents
    chunk_size = 500
    for start in range(0, len(lines), chunk_size):
        docs.append(" ".join(lines[start : start + chunk_size]))
    return docs


def run_profile(name: str, texts: List[str], target_vocab: int, min_freq: int) -> dict:
    t0 = time.perf_counter()
    tok = ORBITTokenizer.train(texts=texts, vocab_size=target_vocab, min_frequency=min_freq)
    elapsed = round(time.perf_counter() - t0, 3)

    with tempfile.TemporaryDirectory() as tmpdir:
        saved_dir = tok.save(Path(tmpdir) / name)
        reloaded = ORBITTokenizer.load(saved_dir)

    probe_results = {}
    for label, text in PROBE_SAMPLES.items():
        ids = tok.encode(text)
        reloaded_ids = reloaded.encode(text)
        decoded = reloaded.decode(reloaded_ids)
        assert ids == reloaded_ids, f"Save/load encode mismatch for {label}"
        assert decoded == text, f"Roundtrip mismatch for {label}: {decoded!r} != {text!r}"
        probe_results[label] = {
            "chars": len(text),
            "utf8_bytes": len(text.encode("utf-8")),
            "tokens": len(ids),
            "bytes_per_token": round(len(text.encode("utf-8")) / max(1, len(ids)), 2),
        }

    return {
        "profile": name,
        "target_vocab_size": target_vocab,
        "actual_vocab_size": tok.vocab_size,
        "reached_target_vocab": tok.vocab_size == target_vocab,
        "num_merges": len(tok.merges),
        "train_seconds": elapsed,
        "probes": probe_results,
    }


def main() -> int:
    cfg = json.loads((PROJECT_ROOT / "configs" / "tokenizer_experiments.json").read_text(encoding="utf-8"))
    sample_texts = _load_sample_corpus()
    benchmark_texts = _build_diverse_benchmark_corpus(num_unique_words=38000)

    print("=== 1. Sample Corpus Only (honest merge ceiling check) ===")
    sample_results = []
    for p in cfg["profiles"]:
        res = run_profile(f"sample_{p['name']}", sample_texts * 2, p["vocab_size"], p["min_frequency"])
        sample_results.append(res)
        print(
            f"{p['name']:<18} | target={res['target_vocab_size']:>5} | actual={res['actual_vocab_size']:>5} "
            f"| reached={str(res['reached_target_vocab']):<5} | merges={res['num_merges']:>5} | {res['train_seconds']}s"
        )

    print("\n=== 2. Diverse 38K-Word Benchmark Corpus (8K / 16K / 32K scaling test) ===")
    bench_results = []
    for p in cfg["profiles"]:
        res = run_profile(f"bench_{p['name']}", benchmark_texts, p["vocab_size"], p["min_frequency"])
        bench_results.append(res)
        print(
            f"{p['name']:<18} | target={res['target_vocab_size']:>5} | actual={res['actual_vocab_size']:>5} "
            f"| reached={str(res['reached_target_vocab']):<5} | merges={res['num_merges']:>5} | {res['train_seconds']}s"
        )

    print("\nDetailed JSON Summary:")
    print(json.dumps({"sample_corpus": sample_results, "benchmark_corpus": bench_results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
