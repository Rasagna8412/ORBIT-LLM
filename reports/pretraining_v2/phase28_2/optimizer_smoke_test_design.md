# Phase 28.2 — One-Step Optimizer Hardware Smoke Test Design

**Status**: **DESIGN ONLY — DO NOT EXECUTE IN PHASE 28.2**  
**Purpose**: Close the single empirical telemetry gap identified in Phase 28.1 Section 6 — measuring **actual GPU CUDA peak allocated/reserved VRAM, host RAM RSS, and wall-clock latency across a complete optimization step (`forward` + `backward` + gradient clip + `AdamW.step()` + `scheduler.step()`)** without modifying any existing model weights, checkpoints, datasets, or Phase 23–28 reports.

---

## 1. Strict Isolation & Safety Invariants

1. **Zero Disk Checkpoint Output Inside Real Runs**: Execute inside `tempfile.TemporaryDirectory()` (e.g., `%TEMP%\orbit_sft_opt_smoke_*`), NEVER targeting `C:\orbit_runs\pretraining_v1`, `C:\orbit_runs\pretraining_v2`, or `C:\orbit_runs\sft_v1\checkpoints`.
2. **Read-Only Source Checkpoint Verification**:
   - Compute `sha256` of `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` **before** loading (`expected = 2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`).
   - Load state dict with `verify_checkpoint_integrity(..., expected_config=model_cfg)` into an ephemeral `ORBITModel(model_cfg).to("cuda")`.
   - Re-verify `sha256` of `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` **after** test teardown (`must match bit-for-bit`).
3. **Minimal Data Footprint Option**: Load either a `32`-record subset (4 batches × `bs=8`) from `C:\orbit_runs\sft_v1\processed\train.jsonl` for fast single-step VRAM profiling OR full `train_ds` (`21,600` records) when additionally auditing end-to-end host RSS ceiling under live training conditions. (Recommend running the isolated smoke test in full-dataset mode so peak host RSS mirrors actual Phase 29 startup!)

---

## 2. Exact Step-by-Step Execution Protocol

Using `C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe` and `configs/sft_config.json` hyperparameters (`batch_size=8`, `gradient_accumulation_steps=4`, `context_length=256`, `amp_dtype=bfloat16`, `learning_rate=3e-5`, `min_learning_rate=3e-6`, `warmup_steps=150`, `max_steps=2025`, `weight_decay=0.01`, `betas=(0.9, 0.95)`, `max_grad_norm=1.0`, `pin_memory=false`, `num_workers=0`):

1. **Pre-Flight Memory & Hash Snapshot**:
   - Capture `proc = psutil.Process()`, `rss_0_mb`, `vm_avail_0_gb`, and `sha256_before`.
2. **Dataset & Dataloader Setup**:
   - Load `SFTDataset` on `train.jsonl` (`21,600` examples) with `COMPACT_ROLE_FORMAT`; wrap in `create_sft_dataloader(..., batch_size=8, pin_memory=False, num_workers=0)`.
   - Record `rss_after_ds_mb`, `vm_avail_after_ds_gb`.
3. **Ephemeral Model, Optimizer & Scheduler Construction**:
   - Build `model = ORBITModel(model_cfg).to("cuda")`, load `orbit_pretraining_best.pt` weights, snapshot parameter norm / first-tensor checksum in CPU memory (`w_before`).
   - Instantiate production optimizer & scheduler via `configure_adamw(model, lr=3e-5, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8)` and `build_lr_scheduler(optimizer, scheduler_type="cosine", warmup_steps=150, total_steps=2025, min_lr_ratio=0.1)`.
   - Record `vram_pre_step_alloc_mb`, `vram_pre_step_res_mb`.
4. **Execute Exactly 1 Complete Accumulation Window (`4` Microbatches) + Optimizer Step**:
   - Call `torch.cuda.synchronize()`, `torch.cuda.reset_peak_memory_stats("cuda")`, `t0 = time.perf_counter()`.
   - Run 4 microbatches (`inputs, targets, attn_mask`) with `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and valid-token weighting (`raw_loss * (valid_count / total_valid_tokens)`), calling `loss.backward()`.
   - Snapshot mid-step CUDA VRAM right **before** `optimizer.step()` (`vram_post_bwd_alloc_mb`).
   - Clip gradients: `grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`.
   - Execute **`optimizer.step()`** (materializes live FP32 AdamW `exp_avg` & `exp_avg_sq` buffers in VRAM!) and **`scheduler.step()`**.
   - Call `optimizer.zero_grad(set_to_none=True)` and `torch.cuda.synchronize()`.
   - Record `step_wall_ms`, **`peak_cuda_alloc_with_opt_mb = torch.cuda.max_memory_allocated() / 1024**2`**, **`peak_cuda_reserved_with_opt_mb = torch.cuda.max_memory_reserved() / 1024**2`**, `post_step_steady_alloc_mb` (showing persistent model + AdamW states!), `rss_post_step_mb`, and `vm_avail_post_step_gb`.
5. **Post-Step Assertions**:
   - Assert finite loss and finite `grad_norm`.
   - Assert every parameter tensor in `model` remains finite (`torch.isfinite`) and at least one parameter updated (`not torch.equal(w_after, w_before)`).
   - Assert `optimizer.param_groups[0]["lr"]` advanced from initial step-0 warmup `3e-5 * (1 / 150) = 2.0e-7` to step-1 warmup `3e-5 * (2 / 150) = 4.0e-7` (`_lr_lambda(step) = (step + 1) / warmup_steps` in `orbit/training/scheduler.py`).
   - Optionally verify 1 temporary `save_checkpoint` + `verify_checkpoint_integrity` inside `tempdir` to confirm atomic serialization time & size (~`166 MB` with AdamW states) before `tempdir` cleanup.
6. **Final Integrity Assertion**:
   - Destroy `model`, `optimizer`, `scheduler`, `torch.cuda.empty_cache()`.
   - Assert `sha256_after == sha256_before` on `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`.

---

## 3. Acceptance Pass Criteria (When Authorized)
- `peak_cuda_alloc_with_opt_mb <= 1,500 MB` and `peak_cuda_reserved_with_opt_mb <= 2,000 MB` (preserving `> 4 GB` VRAM headroom on RTX 3050 6 GB).
- `rss_post_step_mb <= 2,200 MB` and `vm_avail_post_step_gb >= 1.5 GB` with background apps open.
- Zero `NaN`/`Inf` in loss, gradients, or updated weights.
- `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` SHA-256 unchanged (`2cb37978...`).
