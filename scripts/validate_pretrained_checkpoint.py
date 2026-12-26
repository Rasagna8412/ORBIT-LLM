"""Phase 18 standalone full validation script for ORBIT-LLM pretrained checkpoint.

Performs read-only integrity checks, overall full-set validation via ORBITTrainer,
per-language validation across EN, HI, TE, TA, perplexity reporting, and strict
before/after SHA-256 verification without training or generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import DocumentMemmapDataset
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import ORBITTrainer, TrainingConfig, create_dataloader
from orbit.training.checkpoint import verify_checkpoint_integrity
from orbit.training.loss import compute_perplexity
from orbit.utilities import detect_hardware, get_memory_stats, resolve_device

DEFAULT_CKPT = Path(r"C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt")
DEFAULT_REPORT = PROJECT_ROOT / "data" / "manifests" / "phase18_validation_report.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_hashes(ckpt_path: Path) -> Dict[str, str]:
    targets: List[Path] = [
        ckpt_path,
        PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1",
        PROJECT_ROOT / "configs" / "model_config.json",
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


def _map_validation_windows(
    val_ds: DocumentMemmapDataset,
    context_length: int,
) -> Tuple[List[str], List[str], Dict[str, int]]:
    """Map every DocumentMemmapDataset window index to its declared/detected language."""
    window_size = context_length + 1
    stride = val_ds.stride
    decl_langs: List[str] = []
    det_langs: List[str] = []
    doc_counts_by_decl: Dict[str, int] = defaultdict(int)

    for bp in val_ds.bin_paths:
        meta = json.loads(bp.with_suffix(".meta.json").read_text(encoding="utf-8"))
        idx_name = meta.get("idx_file") or f"{bp.stem}.idx.npy"
        docs_name = meta.get("docs_file") or f"{bp.stem}.docs.jsonl"
        bounds = np.load(bp.parent / idx_name)

        shard_docs: List[Dict[str, Any]] = []
        with (bp.parent / docs_name).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    shard_docs.append(json.loads(line))

        if len(shard_docs) != len(bounds):
            raise RuntimeError(
                f"Document metadata count ({len(shard_docs)}) != .idx.npy rows ({len(bounds)}) in {bp.name}"
            )

        for doc_rec, row in zip(shard_docs, bounds):
            doc_start = int(row[0])
            doc_len = int(row[1])
            if doc_len < 2:
                continue
            d_lang = str(doc_rec.get("declared_language", "unknown"))
            det_lang = str(doc_rec.get("detected_language", "unknown"))
            doc_counts_by_decl[d_lang] += 1

            doc_end = doc_start + doc_len
            n_win = 0
            if doc_len <= window_size:
                n_win = 1
            else:
                pos = doc_start
                last_rng = None
                while pos + window_size <= doc_end:
                    last_rng = (pos, pos + window_size)
                    n_win += 1
                    pos += stride
                if pos < doc_end - 1:
                    tail_start = max(doc_start, doc_end - window_size)
                    if (tail_start, doc_end) != last_rng:
                        n_win += 1

            decl_langs.extend([d_lang] * n_win)
            det_langs.extend([det_lang] * n_win)

    if len(decl_langs) != len(val_ds):
        raise RuntimeError(f"Window alignment mismatch: mapped {len(decl_langs)} vs dataset {len(val_ds)}")
    return decl_langs, det_langs, dict(doc_counts_by_decl)


@torch.no_grad()
def _evaluate_subset(
    model: ORBITModel,
    subset: Subset[Any],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    batch_size: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Dict[str, Any]:
    """Compute exact valid-token-weighted loss and perplexity on a validation Subset."""
    loader = create_dataloader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        pad_token_id=pad_token_id,
        ignore_index=ignore_index,
        num_workers=0,
        pin_memory=False,
    )
    was_training = model.training
    model.eval()
    weighted_loss_sum = 0.0
    valid_tokens_total = 0
    batches = 0

    t0 = time.perf_counter()
    try:
        for inputs, targets, attn_mask in loader:
            valid_tokens = int((targets != ignore_index).sum().item())
            if valid_tokens <= 0:
                continue
            inputs = inputs.to(device)
            targets = targets.to(device)
            attn_mask = attn_mask.to(device)
            if amp_enabled:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    out = model(
                        inputs,
                        targets=targets,
                        attention_mask=attn_mask,
                        ignore_index=ignore_index,
                    )
            else:
                out = model(
                    inputs,
                    targets=targets,
                    attention_mask=attn_mask,
                    ignore_index=ignore_index,
                )
            assert out.loss is not None
            if not torch.isfinite(out.loss):
                raise FloatingPointError(f"Non-finite validation loss: {out.loss.item()}")
            weighted_loss_sum += float(out.loss.item()) * valid_tokens
            valid_tokens_total += valid_tokens
            batches += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        if was_training:
            model.train()

    elapsed = time.perf_counter() - t0
    mean_loss = weighted_loss_sum / valid_tokens_total
    return {
        "windows": len(subset),
        "batches": batches,
        "valid_tokens": valid_tokens_total,
        "val_loss": round(mean_loss, 6),
        "perplexity": round(compute_perplexity(mean_loss), 4),
        "perplexity_mathematically_valid": bool(mean_loss < 20.0),
        "elapsed_seconds": round(elapsed, 3),
    }


def _extract_prior_eval_trajectory(metrics_path: Path) -> List[Dict[str, Any]]:
    if not metrics_path.is_file():
        return []
    evals: List[Dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("val_loss") is not None:
                evals.append(
                    {
                        "step": rec["step"],
                        "train_loss": rec["train_loss"],
                        "val_loss": rec["val_loss"],
                        "val_perplexity": rec["val_perplexity"],
                        "learning_rate": rec["learning_rate"],
                    }
                )
    return evals


def run_validation(
    checkpoint_path: Path,
    report_path: Path,
    batch_size: int = 8,
    device_str: str = "auto",
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    before_hashes = _snapshot_hashes(checkpoint_path)

    model_cfg_path = PROJECT_ROOT / "configs" / "model_config.json"
    tokenizer_dir = PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1"
    val_dir = PROJECT_ROOT / "data" / "tokenized" / "validation"

    model_cfg = ORBITConfig.from_json(model_cfg_path)
    tokenizer = ORBITTokenizer.load(tokenizer_dir)
    if tokenizer.vocab_size != model_cfg.vocab_size or tokenizer.vocab_size != 8000:
        raise ValueError(
            f"Tokenizer/model vocab mismatch: tokenizer={tokenizer.vocab_size}, model={model_cfg.vocab_size}"
        )
    if (
        tokenizer.pad_token_id != model_cfg.pad_token_id
        or tokenizer.bos_token_id != model_cfg.bos_token_id
        or tokenizer.eos_token_id != model_cfg.eos_token_id
        or tokenizer.unk_token_id != model_cfg.unk_token_id
    ):
        raise ValueError("Special token ID mismatch between tokenizer and model_config.")

    payload = verify_checkpoint_integrity(checkpoint_path, expected_config=model_cfg)
    ckpt_tok_vocab = payload.tokenizer_metadata.get("vocab_size")
    if ckpt_tok_vocab is not None and int(ckpt_tok_vocab) != 8000:
        raise ValueError(f"Checkpoint tokenizer vocab_size={ckpt_tok_vocab} != 8000")

    hw = detect_hardware()
    device = resolve_device(device_str)
    val_ds = DocumentMemmapDataset(
        val_dir,
        context_length=model_cfg.context_length,
        stride=model_cfg.context_length,
    )

    try:
        decl_langs, det_langs, doc_counts_by_decl = _map_validation_windows(
            val_ds,
            context_length=model_cfg.context_length,
        )

        indices_by_decl: Dict[str, List[int]] = defaultdict(list)
        for idx, lang in enumerate(decl_langs):
            indices_by_decl[lang].append(idx)

        indices_by_det: Dict[str, List[int]] = defaultdict(list)
        for idx, lang in enumerate(det_langs):
            indices_by_det[lang].append(idx)

        model = ORBITModel(model_cfg).to(device)
        model.load_state_dict(payload.model_state_dict)
        model.eval()

        weights_before = [p.detach().clone().cpu() for p in model.parameters()]

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        val_loader = create_dataloader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            pad_token_id=model_cfg.pad_token_id,
            ignore_index=-100,
            num_workers=0,
            pin_memory=False,
        )
        dummy_train_loader = create_dataloader(
            Subset(val_ds, [0]),
            batch_size=1,
            shuffle=False,
            pad_token_id=model_cfg.pad_token_id,
            ignore_index=-100,
        )

        # 1. Official ORBITTrainer.evaluate() across the full 19,414-window validation set
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            trainer = ORBITTrainer(
                model=model,
                train_loader=dummy_train_loader,
                val_loader=val_loader,
                config=TrainingConfig(
                    device=str(device),
                    batch_size=batch_size,
                    use_amp=True,
                    amp_dtype="bfloat16",
                    max_eval_batches=None,
                    checkpoint_dir=str(tmp / "ckpts"),
                    log_dir=str(tmp / "logs"),
                    training_stage="pretraining",
                ),
                tokenizer_metadata=tokenizer.metadata(),
            )
            t0 = time.perf_counter()
            trainer_val_loss = trainer.evaluate(max_batches=None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            trainer_eval_sec = time.perf_counter() - t0
            amp_enabled = trainer.amp_enabled
            amp_dtype = trainer.amp_dtype or torch.float32
            trainer.close()

        assert trainer_val_loss is not None
        overall_valid_tokens = sum((e - s - 1) for (_, s, e) in val_ds._windows)
        overall_res = {
            "documents": val_ds.total_documents,
            "windows": len(val_ds),
            "batches": len(val_loader),
            "valid_tokens": overall_valid_tokens,
            "raw_tokens": val_ds.total_tokens,
            "val_loss": round(float(trainer_val_loss), 6),
            "perplexity": round(compute_perplexity(float(trainer_val_loss)), 4),
            "perplexity_mathematically_valid": bool(trainer_val_loss < 20.0),
            "elapsed_seconds": round(trainer_eval_sec, 3),
        }

        # 2. Per-language evaluation (EN, HI, TE, TA by declared language)
        per_language_declared: Dict[str, Any] = {}
        for lang in ("en", "hi", "te", "ta"):
            idxs = indices_by_decl.get(lang, [])
            if not idxs:
                raise RuntimeError(f"Expected validation windows for language {lang!r}, found 0")
            stats = _evaluate_subset(
                model=model,
                subset=Subset(val_ds, idxs),
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                batch_size=batch_size,
                pad_token_id=model_cfg.pad_token_id,
                ignore_index=-100,
            )
            stats["documents"] = doc_counts_by_decl.get(lang, 0)
            per_language_declared[lang] = stats

        # Also evaluate detected 'mixed' subset separately for completeness
        mixed_idxs = indices_by_det.get("mixed", [])
        detected_mixed = None
        if mixed_idxs:
            detected_mixed = _evaluate_subset(
                model=model,
                subset=Subset(val_ds, mixed_idxs),
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                batch_size=batch_size,
                pad_token_id=model_cfg.pad_token_id,
                ignore_index=-100,
            )

        weights_mutated = any(
            not torch.equal(w_b, p.detach().cpu()) for w_b, p in zip(weights_before, model.parameters())
        )
        grads_populated = any(p.grad is not None for p in model.parameters())
        mem_stats = get_memory_stats(device)
    finally:
        val_ds.close()

    # Mathematical cross-check: valid-token-weighted mean across EN/HI/TE/TA == overall val_loss
    lang_tok_sum = sum(v["valid_tokens"] for v in per_language_declared.values())
    lang_weighted_loss = (
        sum(v["val_loss"] * v["valid_tokens"] for v in per_language_declared.values()) / lang_tok_sum
    )

    after_hashes = _snapshot_hashes(checkpoint_path)
    integrity_after = _verify_hashes(before_hashes, after_hashes)

    prior_metrics_path = checkpoint_path.parent / "logs" / "metrics_pretraining.jsonl"
    prior_evals = _extract_prior_eval_trajectory(prior_metrics_path)

    report: Dict[str, Any] = {
        "phase": "phase_18_final_pretrained_checkpoint_validation",
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": before_hashes[str(checkpoint_path)],
            "bytes": checkpoint_path.stat().st_size,
            "step": payload.step,
            "epoch": payload.epoch,
            "seed": payload.seed,
            "training_stage": payload.training_stage,
            "parameter_count": model.count_parameters(),
            "last_recorded_train_loss": payload.experiment_metadata.get("last_train_loss"),
        },
        "tokenizer_and_model_compatibility": {
            "tokenizer_dir": str(tokenizer_dir),
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "model_vocab_size": model_cfg.vocab_size,
            "context_length": model_cfg.context_length,
            "special_tokens_match": True,
            "compatible": True,
        },
        "execution_environment": {
            "device": str(device),
            "amp_enabled": amp_enabled,
            "amp_dtype": str(amp_dtype),
            "batch_size": batch_size,
            "hardware": hw.to_dict(),
            "memory_stats": mem_stats,
        },
        "overall_validation": overall_res,
        "per_language_validation_declared": per_language_declared,
        "detected_mixed_subset_validation": detected_mixed,
        "consistency_checks": {
            "sum_declared_valid_tokens": lang_tok_sum,
            "overall_valid_tokens": overall_valid_tokens,
            "token_count_match": lang_tok_sum == overall_valid_tokens,
            "reweighted_lang_loss": round(lang_weighted_loss, 6),
            "trainer_vs_reweighted_abs_diff": round(abs(overall_res["val_loss"] - lang_weighted_loss), 6),
            "weights_mutated_during_validation": weights_mutated,
            "grads_populated_during_validation": grads_populated,
        },
        "phase17_mid_run_validation_trajectory": prior_evals,
        "immutability_verification": integrity_after,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT-LLM Phase 18 standalone checkpoint validation.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="Pretrained checkpoint path.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT), help="Output JSON validation report path.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    report = run_validation(
        checkpoint_path=Path(args.checkpoint),
        report_path=Path(args.report),
        batch_size=args.batch_size,
        device_str=args.device,
    )
    print(f"Saved Phase 18 validation report -> {args.report}")
    print(
        json.dumps(
            {
                "checkpoint_step": report["checkpoint"]["step"],
                "overall_validation": report["overall_validation"],
                "per_language_validation_declared": report["per_language_validation_declared"],
                "detected_mixed_subset_validation": report["detected_mixed_subset_validation"],
                "consistency_checks": report["consistency_checks"],
                "immutability_mismatch_count": report["immutability_verification"]["mismatch_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
