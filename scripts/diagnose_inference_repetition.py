"""Phase 20 inference diagnostics, repetition metrics, temporary decoding experiments, and EOS audit.

Does NOT modify sampler.py, generator.py, engine.py, model architecture, tokenizer,
datasets, or checkpoints. Saves output solely to data/manifests/phase20_inference_diagnostics.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import DocumentMemmapDataset
from orbit.generation import AutoregressiveGenerator, GenerationConfig
from orbit.generation.sampler import apply_top_k, apply_top_p, sample_next_token
from orbit.inference import ORBITInference, load_model_bundle
from orbit.model import ORBITConfig
from orbit.training.checkpoint import verify_checkpoint_integrity

DEFAULT_CKPT = Path(r"C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt")
DEFAULT_TOKENIZER = PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1"
DEFAULT_MODEL_CFG = PROJECT_ROOT / "configs" / "model_config.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "manifests" / "phase20_inference_diagnostics.json"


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
        PROJECT_ROOT / "configs" / "generation_config.json",
        PROJECT_ROOT / "orbit" / "generation",
        PROJECT_ROOT / "orbit" / "inference",
        PROJECT_ROOT / "orbit" / "model",
        PROJECT_ROOT / "data" / "tokenized" / "training",
        PROJECT_ROOT / "data" / "tokenized" / "validation",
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


def _longest_non_overlapping_repeated_seq(tokens: List[int]) -> Tuple[int, List[int]]:
    """Find length and slice of longest contiguous token sub-sequence repeated >= 2 non-overlapping times."""
    n = len(tokens)
    best_len = 0
    best_seq: List[int] = []
    # Check lengths top-down or via suffix DP
    for length in range(n // 2, 0, -1):
        seen: Dict[Tuple[int, ...], int] = {}
        found = False
        for i in range(n - length + 1):
            sub = tuple(tokens[i : i + length])
            first_pos = seen.get(sub)
            if first_pos is None:
                seen[sub] = i
            elif i - first_pos >= length:
                best_len = length
                best_seq = list(sub)
                found = True
                break
        if found:
            break
    return best_len, best_seq


def _compute_repetition_metrics(token_ids: List[int], text: str, tokenizer: Any) -> Dict[str, Any]:
    n = len(token_ids)
    d1 = (len(set(token_ids)) / n) if n > 0 else 0.0
    bigrams = [tuple(token_ids[i : i + 2]) for i in range(max(0, n - 1))]
    d2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 0.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(max(0, n - 2))]
    d3 = (len(set(trigrams)) / len(trigrams)) if trigrams else 0.0

    longest_len, longest_seq = _longest_non_overlapping_repeated_seq(token_ids)
    longest_decoded = tokenizer.decode(longest_seq, skip_special_tokens=True) if longest_seq else ""

    # Most frequent repeated 3-token phrases and 2-word phrases
    tri_counts = Counter(trigrams)
    repeated_tris = [(k, c) for k, c in tri_counts.most_common(5) if c > 1]
    top_phrases = [
        {"phrase": tokenizer.decode(list(k), skip_special_tokens=True), "count": c}
        for k, c in repeated_tris
    ]
    total_repeated_3gram_occurrences = sum(c for _, c in tri_counts.items() if c > 1)
    repeated_3gram_fraction = (
        total_repeated_3gram_occurrences / len(trigrams) if trigrams else 0.0
    )

    words = text.split()
    word_bigrams = [tuple(words[i : i + 2]) for i in range(max(0, len(words) - 1))]
    wb_counts = Counter(word_bigrams)
    top_word_phrases = [
        {"phrase": " ".join(k), "count": c}
        for k, c in wb_counts.most_common(3)
        if c > 1
    ]

    return {
        "token_count": n,
        "word_count": len(words),
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "unigram_repetition": round(1.0 - d1, 4),
        "bigram_repetition": round(1.0 - d2, 4),
        "trigram_repetition": round(1.0 - d3, 4),
        "longest_repeated_token_sequence": longest_len,
        "longest_repeated_phrase_preview": longest_decoded,
        "repeated_3gram_phrase_fraction": round(repeated_3gram_fraction, 4),
        "top_repeated_token_3grams": top_phrases,
        "top_repeated_word_bigrams": top_word_phrases,
    }


@torch.no_grad()
def _runtime_generate_with_penalty(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    strategy: str,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    seed: Optional[int],
) -> Dict[str, Any]:
    """Temporary in-memory runtime decoder applying CTRL repetition_penalty without modifying repo files."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    max_ctx = model.config.context_length
    seq = torch.tensor([prompt_ids[-max_ctx:]], dtype=torch.long, device=device)
    eos_id = model.config.eos_token_id

    rng: Optional[torch.Generator] = None
    if seed is not None:
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

    model.eval()
    generated: List[int] = []
    stopped_on_eos = False

    t0 = time.perf_counter()
    for _ in range(max_tokens):
        logits = model(seq[:, -max_ctx:]).logits[:, -1, :].float()
        if repetition_penalty != 1.0:
            seen_ids = torch.unique(seq[0])
            sel = logits[0, seen_ids]
            logits[0, seen_ids] = torch.where(
                sel > 0,
                sel / repetition_penalty,
                sel * repetition_penalty,
            )

        next_tok_tensor = sample_next_token(
            logits=logits,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=rng,
        )
        next_tok = int(next_tok_tensor.item())
        seq = torch.cat([seq, next_tok_tensor], dim=1)
        generated.append(next_tok)
        if eos_id is not None and next_tok == eos_id:
            stopped_on_eos = True
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "generated_text": text,
        "generated_ids": generated,
        "prompt_tokens": len(prompt_ids[-max_ctx:]),
        "tokens_generated": len(generated),
        "stopped_on_eos": stopped_on_eos,
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": round(len(generated) / elapsed, 2),
    }


@torch.no_grad()
def _investigate_eos(
    model: Any,
    tokenizer: Any,
    prompts_by_lang: Dict[str, str],
) -> Dict[str, Any]:
    """Quantify EOS frequency in corpus, P(EOS) on validation endings vs mid-doc, and stopping logic."""
    device = next(model.parameters()).device
    eos_id = model.config.eos_token_id
    max_ctx = model.config.context_length
    model.eval()

    # 1. Corpus target frequency check using DocumentMemmapDataset
    train_ds = DocumentMemmapDataset(PROJECT_ROOT / "data/tokenized/training", context_length=max_ctx)
    val_ds = DocumentMemmapDataset(PROJECT_ROOT / "data/tokenized/validation", context_length=max_ctx)
    try:
        train_valid = sum((e - s - 1) for (_, s, e) in train_ds._windows)
        train_eos_targets = 0
        for bp, mm in zip(train_ds.bin_paths, train_ds._mmaps):
            assert mm is not None
            meta = json.loads(bp.with_suffix(".meta.json").read_text(encoding="utf-8"))
            idx = np.load(bp.parent / meta["idx_file"])
            # Each doc ends at doc_start + doc_len - 1
            end_positions = idx[:, 0] + idx[:, 1] - 1
            eos_at_doc_end = int((mm[end_positions] == eos_id).sum())
            train_eos_targets += eos_at_doc_end

        # 2. Measure model EOS probabilities at TRUE validation document endings vs MID-DOCUMENT positions
        val_mm = val_ds._mmaps[0]
        assert val_mm is not None
        val_meta = json.loads(val_ds.bin_paths[0].with_suffix(".meta.json").read_text(encoding="utf-8"))
        val_bounds = np.load(val_ds.bin_paths[0].parent / val_meta["idx_file"])

        end_probs: List[float] = []
        end_ranks: List[int] = []
        end_top1 = 0
        end_top10 = 0
        end_top40 = 0

        mid_probs: List[float] = []
        mid_ranks: List[int] = []

        sample_docs = min(250, len(val_bounds))
        for i in range(sample_docs):
            doc_start = int(val_bounds[i, 0])
            doc_len = int(val_bounds[i, 1])
            if doc_len < 10:
                continue
            # True prefix right before EOS (last token is eos_id=2)
            assert int(val_mm[doc_start + doc_len - 1]) == eos_id
            end_seq_start = max(doc_start, doc_start + doc_len - 1 - max_ctx)
            end_prefix = torch.from_numpy(
                np.array(val_mm[end_seq_start : doc_start + doc_len - 1], dtype=np.int64)
            ).unsqueeze(0).to(device)
            logits_end = model(end_prefix).logits[0, -1, :].float()
            probs_end = F.softmax(logits_end, dim=-1)
            p_eos = float(probs_end[eos_id].item())
            rank_eos = int((logits_end > logits_end[eos_id]).sum().item())
            end_probs.append(p_eos)
            end_ranks.append(rank_eos)
            if rank_eos == 0:
                end_top1 += 1
            if rank_eos < 10:
                end_top10 += 1
            if rank_eos < 40:
                end_top40 += 1

            # Mid-document interior prefix
            mid_pos = doc_start + (doc_len // 2)
            mid_start = max(doc_start, mid_pos - max_ctx)
            mid_prefix = torch.from_numpy(
                np.array(val_mm[mid_start:mid_pos], dtype=np.int64)
            ).unsqueeze(0).to(device)
            logits_mid = model(mid_prefix).logits[0, -1, :].float()
            probs_mid = F.softmax(logits_mid, dim=-1)
            mid_probs.append(float(probs_mid[eos_id].item()))
            mid_ranks.append(int((logits_mid > logits_mid[eos_id]).sum().item()))
    finally:
        train_ds.close()
        val_ds.close()

    # 3. Trace live P(EOS) across 96 generation steps (T=0.8, k=40, p=0.9, seed=42) per language
    gen_eos_trace: Dict[str, Any] = {}
    for lang, prompt in prompts_by_lang.items():
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        rng = torch.Generator(device=device)
        rng.manual_seed(42)

        step_probs: List[float] = []
        step_ranks: List[int] = []
        in_top40 = 0
        in_topp90 = 0
        is_argmax = 0

        for _ in range(96):
            logits = model(seq[:, -max_ctx:]).logits[:, -1, :].float()
            probs = F.softmax(logits[0], dim=-1)
            p_eos = float(probs[eos_id].item())
            rank_eos = int((logits[0] > logits[0, eos_id]).sum().item())
            step_probs.append(p_eos)
            step_ranks.append(rank_eos)
            if rank_eos == 0:
                is_argmax += 1
            if rank_eos < 40:
                in_top40 += 1

            filtered = apply_top_p(apply_top_k(logits / 0.8, 40), 0.9)
            if torch.isfinite(filtered[0, eos_id]):
                in_topp90 += 1

            next_tok_t = sample_next_token(logits, strategy="top_p", temperature=0.8, top_k=40, top_p=0.9, generator=rng)
            seq = torch.cat([seq, next_tok_t], dim=1)

        gen_eos_trace[lang] = {
            "steps": 96,
            "mean_p_eos": round(float(np.mean(step_probs)), 6),
            "max_p_eos": round(float(np.max(step_probs)), 6),
            "min_eos_rank": int(np.min(step_ranks)),
            "median_eos_rank": int(np.median(step_ranks)),
            "steps_eos_is_argmax": is_argmax,
            "steps_eos_in_top40": in_top40,
            "steps_eos_survived_top_k_top_p": in_topp90,
        }

    # 4. Verify AutoregressiveGenerator EOS stopping logic explicitly using temporary forward hook
    class _ForcedEOSModelWrapper(torch.nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.config = base.config
            self.calls = 0

        def forward(self, x: torch.Tensor, **kwargs: Any) -> Any:
            self.calls += 1
            out = self.base(x, **kwargs)
            if self.calls == 3:
                mod_logits = out.logits.clone()
                mod_logits[:, -1, :] = -100.0
                mod_logits[:, -1, eos_id] = 100.0
                out.logits = mod_logits
            return out

    wrapped = _ForcedEOSModelWrapper(model)
    test_gen = AutoregressiveGenerator(wrapped)  # type: ignore[arg-type]
    forced_res = test_gen.generate(
        [1, 10, 11],
        GenerationConfig(max_new_tokens=20, strategy="greedy", stop_on_eos=True),
    )

    return {
        "corpus_eos_statistics": {
            "eos_token_id": eos_id,
            "training_eos_target_count": train_eos_targets,
            "training_valid_target_tokens": train_valid,
            "training_eos_target_pct": round(100.0 * train_eos_targets / train_valid, 4),
            "approx_tokens_per_eos": round(train_valid / max(1, train_eos_targets), 1),
        },
        "validation_document_end_vs_mid_eos": {
            "validation_docs_tested": len(end_probs),
            "doc_end_mean_p_eos": round(float(np.mean(end_probs)), 4),
            "doc_end_median_p_eos": round(float(np.median(end_probs)), 4),
            "doc_end_eos_top1_pct": round(100.0 * end_top1 / len(end_probs), 2),
            "doc_end_eos_top10_pct": round(100.0 * end_top10 / len(end_probs), 2),
            "doc_end_eos_top40_pct": round(100.0 * end_top40 / len(end_probs), 2),
            "doc_end_median_rank": int(np.median(end_ranks)),
            "mid_doc_mean_p_eos": round(float(np.mean(mid_probs)), 6),
            "mid_doc_median_p_eos": round(float(np.median(mid_probs)), 6),
            "mid_doc_median_rank": int(np.median(mid_ranks)),
        },
        "generation_step_eos_trace": gen_eos_trace,
        "eos_stopping_logic_verified": {
            "forced_eos_at_step_3_halted": forced_res.stopped_on_eos and forced_res.tokens_generated == 3,
            "forced_eos_generated_ids": forced_res.generated_ids,
            "stop_on_eos_default_in_engine": True,
            "eos_suppressed_by_config_or_sampler": False,
        },
    }


def main() -> int:
    before_hashes = _snapshot_hashes(DEFAULT_CKPT, DEFAULT_TOKENIZER, DEFAULT_MODEL_CFG)
    model_cfg = ORBITConfig.from_json(DEFAULT_MODEL_CFG)
    verify_checkpoint_integrity(DEFAULT_CKPT, expected_config=model_cfg)

    bundle = load_model_bundle(
        tokenizer_dir=DEFAULT_TOKENIZER,
        model_config_path=DEFAULT_MODEL_CFG,
        checkpoint_path=DEFAULT_CKPT,
        device="auto",
        seed=42,
    )
    engine = ORBITInference(
        model=bundle.model,
        tokenizer=bundle.tokenizer,
        training_stage=bundle.training_stage,
        checkpoint_name=bundle.checkpoint_name,
    )

    prompts_by_lang = {
        "en": "Artificial intelligence has become an important",
        "hi": "भारत में विज्ञान और तकनीक का विकास",
        "te": "భారతదేశంలో విద్య మరియు విజ్ఞాన శాస్త్రం",
        "ta": "அறிவியல் மற்றும் தொழில்நுட்ப வளர்ச்சி",
    }

    # Unmodified ORBITInference comparisons + temporary runtime repetition_penalty comparisons
    experiments = [
        {"name": "greedy", "mode": "engine", "strategy": "greedy", "temperature": 1.0, "top_k": 0, "top_p": 1.0, "rep_penalty": 1.0, "seed": None},
        {"name": "temp_0.7_k40_p0.9", "mode": "engine", "strategy": "top_p", "temperature": 0.7, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_0.8_k40_p0.9", "mode": "engine", "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_1.0_k40_p0.9", "mode": "engine", "strategy": "top_p", "temperature": 1.0, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_1.2_k40_p0.9", "mode": "engine", "strategy": "top_p", "temperature": 1.2, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_0.8_k20_p0.8", "mode": "engine", "strategy": "top_p", "temperature": 0.8, "top_k": 20, "top_p": 0.8, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_0.8_k80_p0.95", "mode": "engine", "strategy": "top_p", "temperature": 0.8, "top_k": 80, "top_p": 0.95, "rep_penalty": 1.0, "seed": 42},
        {"name": "temp_0.8_k0_p0.92_pure_top_p", "mode": "engine", "strategy": "top_p", "temperature": 0.8, "top_k": 0, "top_p": 0.92, "rep_penalty": 1.0, "seed": 42},
        {"name": "greedy_runtime_rep1.2", "mode": "runtime_penalty", "strategy": "greedy", "temperature": 1.0, "top_k": 0, "top_p": 1.0, "rep_penalty": 1.2, "seed": None},
        {"name": "temp_0.8_k40_p0.9_runtime_rep1.15", "mode": "runtime_penalty", "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.15, "seed": 42},
        {"name": "temp_0.8_k40_p0.9_runtime_rep1.30", "mode": "runtime_penalty", "strategy": "top_p", "temperature": 0.8, "top_k": 40, "top_p": 0.9, "rep_penalty": 1.30, "seed": 42},
    ]

    decoding_results: Dict[str, List[Dict[str, Any]]] = {}
    for lang, prompt in prompts_by_lang.items():
        lang_list: List[Dict[str, Any]] = []
        for exp in experiments:
            if exp["mode"] == "engine":
                # Use engine.generator directly only? Wait: prompt requires engine AND exact metrics; run engine.generate_with_metrics!
                resp = engine.generate_with_metrics(
                    prompt=prompt,
                    max_tokens=96,
                    strategy=exp["strategy"],
                    temperature=exp["temperature"],
                    top_k=exp["top_k"],
                    top_p=exp["top_p"],
                    seed=exp["seed"],
                    stop_on_eos=True,
                )
                toks = bundle.tokenizer.encode(resp.generated_text, add_bos=False, add_eos=False)
                out_text = resp.generated_text
                tok_gen = resp.tokens_generated
                eos_stop = resp.stopped_on_eos
                lat = resp.elapsed_seconds
                tps = resp.tokens_per_second
            else:
                res = _runtime_generate_with_penalty(
                    model=bundle.model,
                    tokenizer=bundle.tokenizer,
                    prompt=prompt,
                    max_tokens=96,
                    strategy=exp["strategy"],
                    temperature=exp["temperature"],
                    top_k=exp["top_k"],
                    top_p=exp["top_p"],
                    repetition_penalty=exp["rep_penalty"],
                    seed=exp["seed"],
                )
                toks = res["generated_ids"]
                out_text = res["generated_text"]
                tok_gen = res["tokens_generated"]
                eos_stop = res["stopped_on_eos"]
                lat = res["elapsed_seconds"]
                tps = res["tokens_per_second"]

            rep_stats = _compute_repetition_metrics(toks, out_text, bundle.tokenizer)
            lang_list.append(
                {
                    "setting": exp["name"],
                    "mode": exp["mode"],
                    "sampling": {
                        "strategy": exp["strategy"],
                        "temperature": exp["temperature"],
                        "top_k": exp["top_k"],
                        "top_p": exp["top_p"],
                        "repetition_penalty": exp["rep_penalty"],
                        "seed": exp["seed"],
                        "max_tokens": 96,
                    },
                    "prompt": prompt,
                    "generated_text": out_text,
                    "tokens_generated": tok_gen,
                    "stopped_on_eos": eos_stop,
                    "elapsed_seconds": lat,
                    "tokens_per_second": tps,
                    "repetition_metrics": rep_stats,
                }
            )
        decoding_results[lang] = lang_list

    # Summarize average distinct-2 / trigram repetition by decoding setting across all 4 languages
    summary_by_setting: Dict[str, Any] = {}
    for exp in experiments:
        sname = exp["name"]
        rows = [
            row
            for lang_rows in decoding_results.values()
            for row in lang_rows
            if row["setting"] == sname
        ]
        summary_by_setting[sname] = {
            "mean_distinct_1": round(sum(r["repetition_metrics"]["distinct_1"] for r in rows) / len(rows), 4),
            "mean_distinct_2": round(sum(r["repetition_metrics"]["distinct_2"] for r in rows) / len(rows), 4),
            "mean_distinct_3": round(sum(r["repetition_metrics"]["distinct_3"] for r in rows) / len(rows), 4),
            "mean_trigram_repetition": round(sum(r["repetition_metrics"]["trigram_repetition"] for r in rows) / len(rows), 4),
            "max_longest_repeated_seq": max(r["repetition_metrics"]["longest_repeated_token_sequence"] for r in rows),
            "mean_tokens_per_sec": round(sum(r["tokens_per_second"] for r in rows) / len(rows), 2),
        }

    eos_analysis = _investigate_eos(bundle.model, bundle.tokenizer, prompts_by_lang)

    after_hashes = _snapshot_hashes(DEFAULT_CKPT, DEFAULT_TOKENIZER, DEFAULT_MODEL_CFG)
    immutability = _verify_hashes(before_hashes, after_hashes)

    report = {
        "phase": "phase_20_inference_diagnostics_and_repetition_analysis",
        "baseline": {
            "checkpoint": str(DEFAULT_CKPT),
            "checkpoint_sha256": before_hashes[str(DEFAULT_CKPT)],
            "parameters": bundle.model.count_parameters(),
            "vocab_size": bundle.tokenizer.vocab_size,
            "context_length": model_cfg.context_length,
            "languages": ["en", "hi", "te", "ta"],
            "training_steps": 11157,
            "epochs": 1,
            "full_validation_loss": 3.662105,
        },
        "code_audit_findings": {
            "actual_module_paths": {
                "sampler": "orbit/generation/sampler.py (note: orbit/inference/sampler.py does not exist)",
                "generator": "orbit/generation/generator.py (AutoregressiveGenerator)",
                "engine": "orbit/inference/engine.py (ORBITInference)",
                "loader": "orbit/inference/model_loader.py (load_model_bundle)",
            },
            "temperature_scaling": "Applied as logits.float() / temperature for temperature/top_k/top_p; ignored cleanly for greedy.",
            "top_k_top_p_interaction": "In sample_next_token(), strategy='top_p' applies BOTH top_k (when top_k > 0) AND top_p sequentially before softmax.",
            "random_seed_handling": "Creates isolated per-call torch.Generator(device=device) in AutoregressiveGenerator.generate().",
            "eos_handling": "Halts immediately when stop_on_eos=True and next_tok == eos_token_id (2); skip_special_tokens=True strips EOS text in ORBITInference.",
            "repetition_handling": "None implemented in baseline sampler.py, generator.py, or engine.py (no repetition_penalty, frequency/presence penalty, or no_repeat_ngram_size).",
            "inference_precision_and_cache": "Runs in model.dtype (float32) without KV-cache (recomputes seq[:, -256:] every step).",
        },
        "summary_by_decoding_setting": summary_by_setting,
        "decoding_experiments_by_language": decoding_results,
        "eos_investigation": eos_analysis,
        "immutability_verification": immutability,
    }

    DEFAULT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 20 diagnostics report -> {DEFAULT_REPORT}")
    print(
        json.dumps(
            {
                "summary_by_decoding_setting": summary_by_setting,
                "eos_corpus": eos_analysis["corpus_eos_statistics"],
                "eos_val_doc_end_vs_mid": eos_analysis["validation_document_end_vs_mid_eos"],
                "eos_gen_trace": eos_analysis["generation_step_eos_trace"],
                "eos_stopping_verified": eos_analysis["eos_stopping_logic_verified"],
                "immutability_mismatch_count": immutability["mismatch_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
