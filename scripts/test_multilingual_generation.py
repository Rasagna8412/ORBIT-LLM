"""Phase 19 controlled multilingual generation evaluation using ORBITInference.

Loads C:\\orbit_runs\\pretraining_v1\\orbit_pretraining_latest.pt via the existing
load_model_bundle + ORBITInference pipeline, verifies strict model/tokenizer
compatibility, evaluates English, Hindi, Telugu, and Tamil prompts across short,
long, multi-temperature, and fixed-seed regimes, analyzes generation failure modes,
and verifies strict checkpoint/dataset/config immutability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.inference import ORBITInference, load_model_bundle
from orbit.model import ORBITConfig
from orbit.training.checkpoint import verify_checkpoint_integrity

DEFAULT_CKPT = Path(r"C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt")
DEFAULT_TOKENIZER = PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1"
DEFAULT_MODEL_CFG = PROJECT_ROOT / "configs" / "model_config.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "manifests" / "phase19_generation_report.json"

SPECIAL_MARKERS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
EXPECTED_PRIMARY_SCRIPT = {
    "en": "latin",
    "hi": "devanagari",
    "te": "telugu",
    "ta": "tamil",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_hashes(ckpt_path: Path, tok_dir: Path, model_cfg_path: Path) -> Dict[str, str]:
    targets = [
        ckpt_path,
        tok_dir,
        model_cfg_path,
        PROJECT_ROOT / "configs" / "pretraining_config.json",
        PROJECT_ROOT / "data" / "tokenized" / "training",
        PROJECT_ROOT / "data" / "tokenized" / "validation",
        PROJECT_ROOT / "orbit" / "model",
    ]
    hashes: Dict[str, str] = {}
    for t in targets:
        if t.is_file():
            hashes[str(t)] = _sha256_file(t)
        elif t.is_dir():
            for p in sorted(t.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    hashes[str(p)] = _sha256_file(p)
    return hashes


def _verify_hashes(before: Dict[str, str], after: Dict[str, str]) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    for k, old_h in before.items():
        new_h = after.get(k)
        if new_h != old_h:
            mismatches.append({"path": k, "before": old_h, "after": new_h})
    for k in sorted(set(after.keys()) - set(before.keys())):
        mismatches.append({"path": k, "before": None, "after": after[k]})
    return {
        "files_checked": len(before),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _analyze_script_distribution(text: str) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    for ch in text:
        if ch.isspace() or ch.isdigit():
            continue
        code = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["latin"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0C00 <= code <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0B80 <= code <= 0x0BFF:
            counts["tamil"] += 1
        elif ch.isalpha():
            counts["other_alpha"] += 1
    total_alpha = sum(counts.values())
    pcts = {
        k: round(100.0 * v / total_alpha, 2)
        for k, v in sorted(counts.items())
    } if total_alpha > 0 else {}
    return {
        "alpha_chars": total_alpha,
        "script_counts": dict(counts),
        "script_pct": pcts,
    }


def _analyze_generation_quality(
    language: str,
    text: str,
    tokens_generated: int,
    max_tokens: int,
    stopped_on_eos: bool,
    tokenizer: Any,
) -> Dict[str, Any]:
    empty_output = len(text.strip()) == 0 or tokens_generated == 0
    premature_eos = bool(stopped_on_eos and tokens_generated < max(4, max_tokens // 4))

    total_repl = text.count("\ufffd")
    trailing_repl = 1 if text.endswith("\ufffd") else 0
    interior_repl = total_repl - trailing_repl
    broken_unicode = total_repl > 0

    leaked_markers = [m for m in SPECIAL_MARKERS if m in text]
    special_token_leakage = len(leaked_markers) > 0

    # Token-level & word-level repetition analysis
    words = text.split()
    max_consecutive_word_repeat = 1
    cur_run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            cur_run += 1
            if cur_run > max_consecutive_word_repeat:
                max_consecutive_word_repeat = cur_run
        else:
            cur_run = 1

    re_toks = tokenizer.encode(text, add_bos=False, add_eos=False) if text else []
    rep_3gram_ratio = 0.0
    if len(re_toks) >= 6:
        ngrams = [tuple(re_toks[i : i + 3]) for i in range(len(re_toks) - 2)]
        rep_3gram_ratio = round(1.0 - (len(set(ngrams)) / len(ngrams)), 4)

    # Detect repeated multi-character phrase loops (6+ char unit repeated 3+ consecutive times)
    loop_match = re.search(r"(.{6,60}?)\1{2,}", text)
    repetitive_loop_detected = bool(loop_match) or max_consecutive_word_repeat >= 4
    excessive_repetition = repetitive_loop_detected or rep_3gram_ratio >= 0.35

    script_info = _analyze_script_distribution(text)
    expected_script = EXPECTED_PRIMARY_SCRIPT[language]
    expected_pct = script_info["script_pct"].get(expected_script, 0.0)
    other_scripts = {
        k: v
        for k, v in script_info["script_pct"].items()
        if k != expected_script and v > 0.0
    }
    language_mixing = bool(other_scripts) and (sum(other_scripts.values()) >= 5.0)

    return {
        "empty_output": empty_output,
        "premature_eos": premature_eos,
        "broken_unicode": broken_unicode,
        "replacement_chars_total": total_repl,
        "replacement_chars_interior": interior_repl,
        "replacement_char_trailing_truncation": trailing_repl,
        "special_token_leakage": special_token_leakage,
        "leaked_markers": leaked_markers,
        "word_count": len(words),
        "max_consecutive_word_repeat": max_consecutive_word_repeat,
        "token_3gram_repetition_ratio": rep_3gram_ratio,
        "repetitive_loop_detected": repetitive_loop_detected,
        "excessive_repetition": excessive_repetition,
        "expected_script": expected_script,
        "expected_script_pct": expected_pct,
        "other_script_pct": other_scripts,
        "language_mixing_detected": language_mixing,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT-LLM Phase 19 controlled generation tests.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--tokenizer-dir", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--model-config", default=str(DEFAULT_MODEL_CFG))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    tok_dir = Path(args.tokenizer_dir)
    model_cfg_path = Path(args.model_config)
    report_path = Path(args.report)

    # 1. Read-only audit + pre-test SHA-256 snapshot
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    before_hashes = _snapshot_hashes(ckpt_path, tok_dir, model_cfg_path)

    model_cfg = ORBITConfig.from_json(model_cfg_path)
    ckpt_payload = verify_checkpoint_integrity(ckpt_path, expected_config=model_cfg)

    captured_warnings: List[str] = []
    errors: List[str] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = load_model_bundle(
            tokenizer_dir=tok_dir,
            model_config_path=model_cfg_path,
            checkpoint_path=ckpt_path,
            device=args.device,
            seed=42,
        )
        if bundle.tokenizer.vocab_size != model_cfg.vocab_size or bundle.tokenizer.vocab_size != 8000:
            raise ValueError(
                f"Incompatible vocab size: tokenizer={bundle.tokenizer.vocab_size}, model={model_cfg.vocab_size}"
            )
        engine = ORBITInference(
            model=bundle.model,
            tokenizer=bundle.tokenizer,
            training_stage=bundle.training_stage,
            checkpoint_name=bundle.checkpoint_name,
        )
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")

    model_info = engine.model_info()
    if model_info["warning"]:
        captured_warnings.append(f"engine.warning: {model_info['warning']}")

    if bundle.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(bundle.device)

    prompts_by_lang = {
        "en": {
            "primary": "Artificial intelligence has become an important",
            "secondary": "The history of mathematics begins with",
        },
        "hi": {
            "primary": "भारत में विज्ञान और तकनीक का विकास",
            "secondary": "प्रकृति और पर्यावरण का संरक्षण हम सभी के लिए",
        },
        "te": {
            "primary": "భారతదేశంలో విద్య మరియు విజ్ఞాన శాస్త్రం",
            "secondary": "తెలుగు భాష మరియు సాహిత్యం ఎంతో",
        },
        "ta": {
            "primary": "அறிவியல் மற்றும் தொழில்நுட்ப வளர்ச்சி",
            "secondary": "தமிழ் இலக்கியம் மற்றும் வரலாறு மிகவும்",
        },
    }

    # Test matrix per language: short, long across temperatures (greedy, 0.3, 0.8, 1.2), and seed repeatability
    test_cases = [
        {"case_id": "short_balanced", "prompt_key": "primary", "max_tokens": 24, "strategy": "top_p", "temperature": 0.7, "top_k": 40, "top_p": 0.9, "seed": 42},
        {"case_id": "long_greedy", "prompt_key": "primary", "max_tokens": 96, "strategy": "greedy", "temperature": 1.0, "top_k": 0, "top_p": 1.0, "seed": None},
        {"case_id": "long_temp_0.3", "prompt_key": "primary", "max_tokens": 96, "strategy": "top_p", "temperature": 0.3, "top_k": 40, "top_p": 0.9, "seed": 42},
        {"case_id": "long_temp_0.8_seed42_run1", "prompt_key": "primary", "max_tokens": 96, "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "seed": 42},
        {"case_id": "long_temp_0.8_seed42_run2", "prompt_key": "primary", "max_tokens": 96, "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "seed": 42},
        {"case_id": "long_temp_1.2", "prompt_key": "primary", "max_tokens": 96, "strategy": "top_p", "temperature": 1.2, "top_k": 40, "top_p": 0.9, "seed": 42},
        {"case_id": "secondary_medium", "prompt_key": "secondary", "max_tokens": 64, "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "seed": 99},
    ]

    results_by_lang: Dict[str, Any] = {}
    reproducibility_checks: Dict[str, Any] = {}
    all_runs_flat: List[Dict[str, Any]] = []

    # Warm up one quick CUDA forward pass via tiny call inside generation warmup? No, record all runs cleanly
    for lang, pmap in prompts_by_lang.items():
        lang_runs: List[Dict[str, Any]] = []
        for tc in test_cases:
            prompt = pmap[tc["prompt_key"]]
            try:
                resp = engine.generate_with_metrics(
                    prompt=prompt,
                    max_tokens=tc["max_tokens"],
                    strategy=tc["strategy"],
                    temperature=tc["temperature"],
                    top_k=tc["top_k"],
                    top_p=tc["top_p"],
                    seed=tc["seed"],
                    stop_on_eos=True,
                )
                quality = _analyze_generation_quality(
                    language=lang,
                    text=resp.generated_text,
                    tokens_generated=resp.tokens_generated,
                    max_tokens=tc["max_tokens"],
                    stopped_on_eos=resp.stopped_on_eos,
                    tokenizer=bundle.tokenizer,
                )
                entry = {
                    "language": lang,
                    "case_id": tc["case_id"],
                    "prompt": resp.prompt,
                    "generated_text": resp.generated_text,
                    "prompt_tokens": resp.prompt_tokens,
                    "tokens_generated": resp.tokens_generated,
                    "stopped_on_eos": resp.stopped_on_eos,
                    "elapsed_seconds": resp.elapsed_seconds,
                    "tokens_per_second": resp.tokens_per_second,
                    "sampling": {
                        "strategy": tc["strategy"],
                        "temperature": tc["temperature"],
                        "top_k": tc["top_k"],
                        "top_p": tc["top_p"],
                        "seed": tc["seed"],
                        "max_tokens": tc["max_tokens"],
                    },
                    "quality_checks": quality,
                    "gpu_peak_allocated_mb": resp.memory_stats.get("gpu_peak_allocated_mb"),
                }
            except Exception as exc:
                msg = f"{lang}/{tc['case_id']}: {type(exc).__name__}: {exc}"
                errors.append(msg)
                entry = {"language": lang, "case_id": tc["case_id"], "error": msg}

            lang_runs.append(entry)
            all_runs_flat.append(entry)

        # Verify repeated fixed-seed generation exact identity
        r1 = next((r for r in lang_runs if r.get("case_id") == "long_temp_0.8_seed42_run1"), None)
        r2 = next((r for r in lang_runs if r.get("case_id") == "long_temp_0.8_seed42_run2"), None)
        repro_exact = (
            r1 is not None
            and r2 is not None
            and r1.get("generated_text") == r2.get("generated_text")
            and r1.get("tokens_generated") == r2.get("tokens_generated")
        )
        reproducibility_checks[lang] = {
            "seed": 42,
            "exact_text_match": repro_exact,
            "tokens_run1": r1.get("tokens_generated") if r1 else None,
            "tokens_run2": r2.get("tokens_generated") if r2 else None,
        }
        results_by_lang[lang] = lang_runs

    after_hashes = _snapshot_hashes(ckpt_path, tok_dir, model_cfg_path)
    immutability = _verify_hashes(before_hashes, after_hashes)

    valid_runs = [r for r in all_runs_flat if "error" not in r]
    aggregate_flags = {
        "total_runs": len(all_runs_flat),
        "successful_runs": len(valid_runs),
        "error_count": len(errors),
        "empty_outputs": sum(1 for r in valid_runs if r["quality_checks"]["empty_output"]),
        "premature_eos_count": sum(1 for r in valid_runs if r["quality_checks"]["premature_eos"]),
        "broken_unicode_interior_count": sum(
            1 for r in valid_runs if r["quality_checks"]["replacement_chars_interior"] > 0
        ),
        "broken_unicode_trailing_truncation_count": sum(
            1 for r in valid_runs if r["quality_checks"]["replacement_char_trailing_truncation"] > 0
        ),
        "special_token_leakage_count": sum(1 for r in valid_runs if r["quality_checks"]["special_token_leakage"]),
        "repetitive_loop_count": sum(1 for r in valid_runs if r["quality_checks"]["repetitive_loop_detected"]),
        "excessive_repetition_count": sum(1 for r in valid_runs if r["quality_checks"]["excessive_repetition"]),
        "language_mixing_count": sum(1 for r in valid_runs if r["quality_checks"]["language_mixing_detected"]),
        "fixed_seed_all_exact_match": all(v["exact_text_match"] for v in reproducibility_checks.values()),
        "mean_tokens_per_sec": round(
            sum(r["tokens_per_second"] for r in valid_runs) / max(1, len(valid_runs)), 2
        ),
        "mean_latency_sec": round(
            sum(r["elapsed_seconds"] for r in valid_runs) / max(1, len(valid_runs)), 4
        ),
    }

    report = {
        "phase": "phase_19_controlled_multilingual_generation_testing",
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": before_hashes[str(ckpt_path)],
            "step": ckpt_payload.step,
            "epoch": ckpt_payload.epoch,
            "training_stage": ckpt_payload.training_stage,
        },
        "model_info": model_info,
        "compatibility_verified": True,
        "aggregate_summary": aggregate_flags,
        "fixed_seed_reproducibility": reproducibility_checks,
        "results_by_language": results_by_lang,
        "warnings": captured_warnings,
        "errors": errors,
        "immutability_verification": immutability,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 19 generation report -> {report_path}")
    print(
        json.dumps(
            {
                "checkpoint_step": report["checkpoint"]["step"],
                "aggregate_summary": aggregate_flags,
                "fixed_seed_reproducibility": reproducibility_checks,
                "warnings": captured_warnings,
                "errors": errors,
                "immutability_mismatch_count": immutability["mismatch_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
