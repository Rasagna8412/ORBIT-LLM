"""Phase 14 — Comprehensive Pretraining Readiness Audit on RTX 3050 GPU."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import DocumentMemmapDataset
from orbit.model.orbit_model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.checkpoint import load_checkpoint
from orbit.training.dataloader import create_dataloader
from orbit.training.optimizer import configure_adamw
from orbit.training.scheduler import build_lr_scheduler
from orbit.training.trainer import ORBITTrainer, TrainingConfig
from orbit.utilities.device import detect_hardware, get_memory_stats, resolve_device, supports_mixed_precision
from orbit.utilities.reproducibility import set_seed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_hashes(targets: Iterable[Path], exclude_names: set[str] | None = None) -> Dict[str, str]:
    excluded = exclude_names or set()
    snap: Dict[str, str] = {}
    for target in targets:
        if target.is_file() and target.name not in excluded:
            snap[str(target.relative_to(PROJECT_ROOT))] = _sha256_file(target)
        elif target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and p.name != ".gitkeep" and p.name not in excluded:
                    snap[str(p.relative_to(PROJECT_ROOT))] = _sha256_file(p)
    return snap


def _verify_all_windows_document_aligned(dataset: DocumentMemmapDataset) -> Dict[str, Any]:
    """Confirm every window in DocumentMemmapDataset falls strictly inside one document."""
    bounds_by_shard: List[np.ndarray] = []
    for bp in dataset.bin_paths:
        meta = json.loads(bp.with_suffix(".meta.json").read_text(encoding="utf-8"))
        idx_path = bp.parent / (meta.get("idx_file") or f"{bp.stem}.idx.npy")
        bounds_by_shard.append(np.load(idx_path))

    starts = [b[:, 0] for b in bounds_by_shard]
    ends = [b[:, 0] + b[:, 1] for b in bounds_by_shard]

    violations = 0
    padded_windows = 0
    full_windows = 0
    max_win_len = dataset.context_length + 1

    for shard_idx, w_start, w_end in dataset._windows:
        s_arr = starts[shard_idx]
        e_arr = ends[shard_idx]
        doc_pos = int(np.searchsorted(s_arr, w_start, side="right")) - 1
        if doc_pos < 0 or w_start < int(s_arr[doc_pos]) or w_end > int(e_arr[doc_pos]):
            violations += 1
        if (w_end - w_start) < max_win_len:
            padded_windows += 1
        else:
            full_windows += 1

    return {
        "total_documents": dataset.total_documents,
        "total_windows": len(dataset),
        "full_context_windows": full_windows,
        "shorter_padded_windows": padded_windows,
        "cross_document_boundary_violations": violations,
    }


def _audit_attention_and_leakage(cfg: ORBITConfig, device: torch.device) -> Dict[str, Any]:
    """Verify 2D attention mask conventions, causal masking, zero leakage, and packed-sequence risk."""
    set_seed(42)
    model = ORBITModel(cfg).to(device)
    model.eval()

    # 1. Verify invalid non-2D mask is explicitly rejected by CausalSelfAttention
    bad_4d_rejected = False
    x_probe = torch.tensor([[1, 10, 11, 2]], dtype=torch.long, device=device)
    try:
        model(x_probe, attention_mask=torch.ones((1, 1, 4, 4), dtype=torch.bool, device=device))
    except ValueError:
        bad_4d_rejected = True

    # 2. Verify causal + padding mask invariance and exact attention weights (B=2, T=16)
    seq_a = [1, 12, 13, 14, 15, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    seq_b = [1, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 2, 0, 0, 0]
    x = torch.tensor([seq_a, seq_b], dtype=torch.long, device=device)
    attn_mask = torch.tensor(
        [[i < 6 for i in range(16)], [i < 13 for i in range(16)]],
        dtype=torch.bool,
        device=device,
    )

    with torch.no_grad():
        out = model(x, attention_mask=attn_mask, return_attention_weights=True)

    assert out.attention_weights is not None
    max_future_weight = 0.0
    max_pad_key_weight = 0.0
    seq_len = x.size(1)
    future_triu = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)

    for layer_attn in out.attention_weights:
        max_future_weight = max(max_future_weight, float(layer_attn[:, :, future_triu].max().item()))
        # Check row 0 (6 active tokens) attending to padded keys 6..15
        pad_block = layer_attn[0, :, :6, 6:]
        max_pad_key_weight = max(max_pad_key_weight, float(pad_block.max().item()))

    # Perturb padded tail of row 0 and entire row 1 -> active prefix logits of row 0 must be bitwise unchanged
    x_pert = x.clone()
    x_pert[0, 6:] = 777
    x_pert[1, :] = 555
    with torch.no_grad():
        out_pert = model(x_pert, attention_mask=attn_mask)
    prefix_diff = float((out.logits[0, :6] - out_pert.logits[0, :6]).abs().max().item())

    # 3. Empirically check why packed sequences WITHOUT 4D masking leak across EOS boundary
    packed_seq = torch.tensor([[1, 100, 101, 2, 1, 200, 201, 2]], dtype=torch.long, device=device)
    packed_mask = torch.ones_like(packed_seq, dtype=torch.bool)
    with torch.no_grad():
        out_packed = model(packed_seq, attention_mask=packed_mask, return_attention_weights=True)
    # Token at pos 5 (Doc B token 200) attending to Doc A tokens 0..3:
    cross_doc_weight = float(out_packed.attention_weights[0][0, :, 5, :4].sum(dim=-1).mean().item())

    return {
        "attention_mask_api": "2D (batch_size, seq_len) bool where True keeps key and False masks padding",
        "rejects_4d_mask": bad_4d_rejected,
        "max_future_attention_weight": max_future_weight,
        "max_pad_key_attention_weight_from_active_tokens": max_pad_key_weight,
        "logits_finite_with_padding": bool(torch.isfinite(out.logits).all().item()),
        "batch_and_pad_perturbation_diff_on_active_doc": prefix_diff,
        "packed_unmodified_2d_cross_doc_attention_weight": round(cross_doc_weight, 6),
        "packed_sequences_safe_on_current_model": False,
        "document_aligned_safe_on_current_model": (
            max_future_weight == 0.0 and max_pad_key_weight == 0.0 and prefix_diff == 0.0
        ),
    }


def _audit_grad_accumulation_and_adamw(
    cfg: ORBITConfig,
    train_ds: DocumentMemmapDataset,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify AdamW param groups and gradient accumulation step correctness on CUDA."""
    small_indices = [i for i in range(8)]
    sub = Subset(train_ds, small_indices)

    set_seed(123)
    det_cfg = copy.deepcopy(cfg)
    det_cfg.dropout = 0.0  # Remove dropout noise to verify exact accumulation math

    # Reference: batch_size=8, grad_accum=1
    m_ref = ORBITModel(det_cfg).to(device)
    m_ref.train()
    opt_ref = configure_adamw(m_ref, learning_rate=3e-4, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)

    # Test: batch_size=4, grad_accum=2
    m_acc = ORBITModel(det_cfg).to(device)
    m_acc.load_state_dict(m_ref.state_dict())
    m_acc.train()
    opt_acc = configure_adamw(m_acc, learning_rate=3e-4, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)

    # Use single loader of size 8 sliced into two fixed batches of 4 so sequence lengths match identically
    loader_8 = create_dataloader(sub, batch_size=8, shuffle=False, pad_token_id=0, ignore_index=-100)
    bx, by, bm = next(iter(loader_8))
    bx, by, bm = bx.to(device), by.to(device), bm.to(device)

    # Note: because cross_entropy averages over NON-IGNORED targets (not raw row count), equal valid
    # tokens across both halves give exact mean equivalence; use full 256-token samples or measure closely!
    opt_ref.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        loss_ref = m_ref(bx, targets=by, attention_mask=bm).loss
    loss_ref.backward()

    # Exact valid-token weighted accumulation for comparison vs ORBITTrainer's 1/accum_steps
    opt_acc.zero_grad(set_to_none=True)
    valid_total = int((by != -100).sum().item())
    for start in (0, 4):
        sx, sy, sm = bx[start : start + 4], by[start : start + 4], bm[start : start + 4]
        valid_sub = int((sy != -100).sum().item())
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            l_sub = m_acc(sx, targets=sy, attention_mask=sm).loss
        (l_sub * (valid_sub / valid_total)).backward()

    max_grad_diff = 0.0
    non_zero_grads = 0
    non_finite_grads = 0
    total_grad_tensors = 0
    for p1, p2 in zip(m_ref.parameters(), m_acc.parameters()):
        if not p1.requires_grad:
            continue
        total_grad_tensors += 1
        assert p1.grad is not None and p2.grad is not None
        if not torch.isfinite(p1.grad).all().item() or not torch.isfinite(p2.grad).all().item():
            non_finite_grads += 1
        if float(p1.grad.abs().max().item()) > 0.0:
            non_zero_grads += 1
        diff = float((p1.grad - p2.grad).abs().max().item())
        if diff > max_grad_diff:
            max_grad_diff = diff

    # Check AdamW decay vs no-decay parameter groups
    decay_count = sum(p.numel() for p in opt_ref.param_groups[0]["params"])
    no_decay_count = sum(p.numel() for p in opt_ref.param_groups[1]["params"])

    # Verify optimizer step changes weights cleanly
    w_before = m_ref.token_embedding.embedding.weight.detach().clone()
    pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(m_ref.parameters(), 1.0).item())
    opt_ref.step()
    weight_delta = float((m_ref.token_embedding.embedding.weight.detach() - w_before).abs().max().item())

    # Scheduler warmup & cosine curve check
    sched = build_lr_scheduler(opt_ref, scheduler_type="cosine", warmup_steps=10, total_steps=100, min_lr_ratio=0.1)
    lrs = [float(opt_ref.param_groups[0]["lr"])]
    for _ in range(100):
        opt_ref.step()
        sched.step()
        lrs.append(float(opt_ref.param_groups[0]["lr"]))

    return {
        "total_param_tensors_with_grad": total_grad_tensors,
        "non_zero_grad_tensors": non_zero_grads,
        "non_finite_grad_tensors": non_finite_grads,
        "pre_clip_grad_norm": round(pre_clip_norm, 6),
        "weight_updated_after_adamw_step": weight_delta > 0.0,
        "max_embedding_delta": round(weight_delta, 6),
        "adamw_decay_params": decay_count,
        "adamw_no_decay_params": no_decay_count,
        "grad_accum_max_abs_grad_diff": round(max_grad_diff, 6),
        "scheduler_lr_step_0": round(lrs[0], 8),
        "scheduler_lr_peak_step_9": round(lrs[9], 8),
        "scheduler_lr_end_step_100": round(lrs[100], 8),
    }


def _benchmark_vram_across_batch_sizes(
    cfg: ORBITConfig,
    train_ds: DocumentMemmapDataset,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure actual RTX 3050 peak VRAM and throughput across batch sizes 4, 8, 16, 32."""
    results: List[Dict[str, Any]] = []
    # Pick full-length 256-token samples so VRAM reflects worst-case context_length=256
    full_indices = [
        idx for idx, (_, s, e) in enumerate(train_ds._windows[:1000]) if (e - s) == (cfg.context_length + 1)
    ][:128]
    sub = Subset(train_ds, full_indices)

    for bs in (4, 8, 16, 32):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        set_seed(42)
        model = ORBITModel(cfg).to(device)
        model.train()
        opt = configure_adamw(model, learning_rate=3e-4, weight_decay=0.01)
        loader = create_dataloader(sub, batch_size=bs, shuffle=False, pad_token_id=0, pin_memory=True)

        try:
            it = iter(loader)
            # Warmup 1 step to initialize AdamW states & cuBLAS workspaces
            bx0, by0, bm0 = next(it)
            bx0, by0, bm0 = bx0.to(device), by0.to(device), bm0.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss0 = model(bx0, targets=by0, attention_mask=bm0).loss
            loss0.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)
            measured_steps = 3
            measured_tokens = 0
            t0 = time.perf_counter()
            for _ in range(measured_steps):
                bx, by, bm = next(it)
                bx, by, bm = bx.to(device), by.to(device), bm.to(device)
                measured_tokens += int(bx.numel())
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    loss = model(bx, targets=by, attention_mask=bm).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0

            free_b, total_b = torch.cuda.mem_get_info(device.index or 0)
            results.append(
                {
                    "batch_size": bs,
                    "context_length": cfg.context_length,
                    "tokens_per_microbatch": bs * cfg.context_length,
                    "oom": False,
                    "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
                    "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
                    "gpu_free_after_mb": round(free_b / (1024**2), 2),
                    "gpu_total_mb": round(total_b / (1024**2), 2),
                    "ms_per_microbatch": round((dt / measured_steps) * 1000.0, 2),
                    "throughput_tokens_per_sec": round(measured_tokens / max(1e-9, dt), 1),
                }
            )
        except torch.OutOfMemoryError:
            results.append({"batch_size": bs, "oom": True})
        finally:
            del model, opt
            torch.cuda.empty_cache()

    return {"microbatch_benchmarks": results}


def _run_controlled_dry_run(
    cfg: ORBITConfig,
    tok: ORBITTokenizer,
    train_ds: DocumentMemmapDataset,
    val_ds: DocumentMemmapDataset,
    device: torch.device,
) -> Dict[str, Any]:
    """Run a 12-step isolated GPU dry run using ORBITTrainer + checkpoint save/resume + val eval."""
    # Sample across all 4 shards so multilingual coverage is exercised in dry run
    n_train = len(train_ds)
    step_stride = max(1, n_train // 400)
    train_subset = Subset(train_ds, list(range(0, n_train, step_stride))[:384])
    n_val = len(val_ds)
    val_stride = max(1, n_val // 64)
    val_subset = Subset(val_ds, list(range(0, n_val, val_stride))[:64])

    train_loader = create_dataloader(
        train_subset, batch_size=8, shuffle=True, pad_token_id=0, ignore_index=-100, pin_memory=True
    )
    val_loader = create_dataloader(
        val_subset, batch_size=8, shuffle=False, pad_token_id=0, ignore_index=-100, pin_memory=True
    )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        t_cfg = TrainingConfig(
            seed=42,
            device="cuda",
            batch_size=8,
            gradient_accumulation_steps=4,  # effective batch = 32 windows = 8,192 tokens/step
            learning_rate=3e-4,
            min_learning_rate=3e-5,
            weight_decay=0.01,
            betas=(0.9, 0.95),
            eps=1e-8,
            max_grad_norm=1.0,
            epochs=2,
            max_steps=10,
            warmup_steps=4,
            scheduler="cosine",
            use_amp=True,
            num_workers=0,
            pin_memory=True,
            eval_interval=5,
            save_interval=5,
            log_interval=2,
            checkpoint_dir=str(tmp / "ckpts"),
            log_dir=str(tmp / "logs"),
            training_stage="pretraining",
        )

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = ORBITModel(cfg)
        init_emb = model.token_embedding.embedding.weight.detach().clone()

        trainer = ORBITTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=t_cfg,
            tokenizer_metadata=tok.metadata(),
        )
        summary1 = trainer.train()

        # Verify validation evaluate() does not mutate model weights or populate parameter grads
        trainer.optimizer.zero_grad(set_to_none=True)
        w_pre_eval = model.token_embedding.embedding.weight.detach().clone()
        model.train()
        eval_loss = trainer.evaluate()
        assert model.training is True, "ORBITTrainer.evaluate() failed to restore train() mode!"
        eval_mutated = not torch.equal(w_pre_eval, model.token_embedding.embedding.weight.detach())
        eval_left_grads = any(p.grad is not None for p in model.parameters())

        ckpt_path = Path(summary1.last_checkpoint_path)
        assert ckpt_path.is_file()

        # Check all recorded steps for NaN / Inf
        all_finite = all(
            math.isfinite(m["train_loss"])
            and math.isfinite(m["grad_norm"])
            and math.isfinite(m["learning_rate"])
            and (m["val_loss"] is None or math.isfinite(m["val_loss"]))
            for m in summary1.history
        )
        trainer.close()

        # Verify full checkpoint reload + resume into a fresh ORBITModel + ORBITTrainer
        t_cfg_resume = copy.deepcopy(t_cfg)
        t_cfg_resume.max_steps = 12
        model2 = ORBITModel(cfg)
        trainer2 = ORBITTrainer(
            model=model2,
            train_loader=train_loader,
            val_loader=val_loader,
            config=t_cfg_resume,
            tokenizer_metadata=tok.metadata(),
        )
        trainer2.resume_from_checkpoint(ckpt_path)
        payload = load_checkpoint(ckpt_path, map_location="cpu", expected_config=cfg)
        resumed_step_before = trainer2.global_step
        resumed_opt_lr_before = float(trainer2.optimizer.param_groups[0]["lr"])
        summary2 = trainer2.train()
        trainer2.close()

        # Also benchmark eval throughput on 128 validation batches (1024 windows) to plan eval_interval
        val_bench_sub = Subset(val_ds, list(range(min(1024, len(val_ds)))))
        val_bench_loader = create_dataloader(val_bench_sub, batch_size=16, shuffle=False, pad_token_id=0)
        model2.eval()
        torch.cuda.synchronize(device)
        t_val0 = time.perf_counter()
        with torch.no_grad():
            for bx, by, bm in val_bench_loader:
                bx, by, bm = bx.to(device), by.to(device), bm.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    _ = model2(bx, targets=by, attention_mask=bm)
        torch.cuda.synchronize(device)
        val_1024_sec = round(time.perf_counter() - t_val0, 3)

        del model, model2, trainer, trainer2
        torch.cuda.empty_cache()

    return {
        "steps_completed_initial_run": summary1.steps_completed,
        "steps_completed_after_resume": summary2.steps_completed,
        "resumed_from_step": resumed_step_before,
        "resumed_lr_preserved": round(resumed_opt_lr_before, 8),
        "amp_enabled": summary1.amp_enabled,
        "amp_dtype": summary1.amp_dtype,
        "initial_loss": round(summary1.initial_loss, 4),
        "final_loss_step10": round(summary1.final_loss, 4),
        "final_val_loss_step10": round(summary1.final_val_loss, 4) if summary1.final_val_loss is not None else None,
        "weights_changed_from_init": not torch.equal(init_emb.cpu(), payload.model_state_dict["token_embedding.embedding.weight"].cpu()),
        "all_steps_finite": all_finite,
        "eval_loss_direct": round(eval_loss, 4) if eval_loss is not None else None,
        "eval_mutated_weights": eval_mutated,
        "eval_populated_grads": eval_left_grads,
        "peak_gpu_memory_mb_dry_run": summary1.peak_gpu_memory_mb,
        "val_1024_windows_eval_seconds_bs16": val_1024_sec,
        "estimated_full_val_19414_windows_seconds_bs16": round(val_1024_sec * (len(val_ds) / 1024.0), 2),
        "checkpoint_stage_verified": payload.training_stage,
        "history_sample": [summary1.history[0], summary1.history[-1], summary2.history[-1]],
    }


def main() -> int:
    hw = detect_hardware()
    if not hw.cuda_available:
        raise RuntimeError("Phase 14 GPU audit requires CUDA PyTorch environment.")
    device = resolve_device("cuda")
    amp_ok, amp_dtype = supports_mixed_precision(device)

    model_cfg_path = PROJECT_ROOT / "configs" / "model_config.json"
    tok_dir = PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1"
    train_tok_dir = PROJECT_ROOT / "data" / "tokenized" / "training"
    val_tok_dir = PROJECT_ROOT / "data" / "tokenized" / "validation"

    protected = [
        PROJECT_ROOT / "checkpoints",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "orbit" / "model",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "cleaned",
        PROJECT_ROOT / "data" / "deduplicated",
        PROJECT_ROOT / "data" / "training",
        PROJECT_ROOT / "data" / "validation",
        PROJECT_ROOT / "data" / "tokenized",
    ]
    hashes_before = _snapshot_hashes(protected)

    model_cfg = ORBITConfig.from_json(model_cfg_path)
    tok = ORBITTokenizer.load(tok_dir)

    # 1. Verify tokenizer compatibility
    assert tok.vocab_size == model_cfg.vocab_size == 8000
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id, tok.unk_token_id) == (
        model_cfg.pad_token_id,
        model_cfg.bos_token_id,
        model_cfg.eos_token_id,
        model_cfg.unk_token_id,
    )
    probe = "ORBIT-LLM | తెలుగు | हिन्दी | தமிழ் | 🚀"
    assert tok.decode(tok.encode(probe)) == probe

    # 2 & 3. Verify memmap loading and 100% document alignment
    train_ds = DocumentMemmapDataset(train_tok_dir, context_length=model_cfg.context_length)
    val_ds = DocumentMemmapDataset(val_tok_dir, context_length=model_cfg.context_length)
    try:
        train_align = _verify_all_windows_document_aligned(train_ds)
        val_align = _verify_all_windows_document_aligned(val_ds)

        # 4 & 5. Attention API, causal & padding masks, zero cross-doc leakage
        attn_report = _audit_attention_and_leakage(model_cfg, device)

        # 6..10. Forward, backward, clipping, AdamW, grad accumulation, LR schedule
        optim_report = _audit_grad_accumulation_and_adamw(model_cfg, train_ds, device)

        # 13 & 14. VRAM sweep across batch sizes 4, 8, 16, 32
        vram_report = _benchmark_vram_across_batch_sizes(model_cfg, train_ds, device)

        # 11, 12, 15. Controlled GPU dry run + checkpoint save/resume + validation immutability + NaN check
        dry_run_report = _run_controlled_dry_run(model_cfg, tok, train_ds, val_ds, device)
    finally:
        train_ds.close()
        val_ds.close()

    hashes_after = _snapshot_hashes(protected)
    mismatches = [k for k in set(hashes_before) | set(hashes_after) if hashes_before.get(k) != hashes_after.get(k)]

    report = {
        "phase": "phase_14_pretraining_readiness_audit",
        "hardware": hw.to_dict(),
        "amp_resolved": {"supported": amp_ok, "dtype": str(amp_dtype)},
        "model_summary": {
            "config_path": str(model_cfg_path.relative_to(PROJECT_ROOT)),
            "vocab_size": model_cfg.vocab_size,
            "n_layers": model_cfg.n_layers,
            "n_heads": model_cfg.n_heads,
            "d_model": model_cfg.d_model,
            "context_length": model_cfg.context_length,
            "d_ff": model_cfg.d_ff,
            "parameters": ORBITModel(model_cfg).parameter_summary(),
        },
        "tokenizer_check": {
            "path": str(tok_dir.relative_to(PROJECT_ROOT)),
            "vocab_size": tok.vocab_size,
            "special_tokens": tok.vocabulary.special_tokens,
            "full_byte_fallback": tok.vocabulary.has_full_byte_fallback(),
            "multilingual_roundtrip_ok": True,
        },
        "dataset_alignment": {
            "training": train_align,
            "validation": val_align,
        },
        "attention_and_leakage_audit": attn_report,
        "optimizer_grad_accum_and_scheduler_audit": optim_report,
        "gpu_vram_benchmark": vram_report,
        "controlled_dry_run": dry_run_report,
        "integrity_checks": {
            "protected_files_checked": len(hashes_before),
            "protected_files_mismatch_count": len(mismatches),
            "protected_file_mismatches": mismatches,
        },
        "mem_snapshot_after": get_memory_stats(device),
    }

    out_path = PROJECT_ROOT / "data" / "manifests" / "phase14_readiness_audit_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 14 readiness audit report -> {out_path}")
    print(json.dumps({
        "protected_files_checked": len(hashes_before),
        "protected_files_mismatch_count": len(mismatches),
        "document_aligned_safe": attn_report["document_aligned_safe_on_current_model"],
        "packed_sequences_safe": attn_report["packed_sequences_safe_on_current_model"],
        "vram_benchmarks": vram_report["microbatch_benchmarks"],
        "dry_run_steps": dry_run_report["steps_completed_after_resume"],
        "dry_run_peak_vram_mb": dry_run_report["peak_gpu_memory_mb_dry_run"],
        "all_steps_finite": dry_run_report["all_steps_finite"],
    }, indent=2))
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
