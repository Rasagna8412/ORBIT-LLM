# Phase 29 — Controlled Multilingual Supervised Fine-Tuning Report

## 1. Executive Summary

Phase 29 executed the first controlled multilingual supervised fine-tuning (SFT) run for **ORBIT-LLM v0.2** (`13,817,856` parameters, `8,000`-token custom Byte-Level BPE vocabulary, `256`-token context length) using the Phase 28.3 remediated dataset (`C:\orbit_runs\sft_v1\processed_v2\`) and initialized strictly from `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`.

Training completed all **2,025 optimizer steps across 3 epochs** in **809.37 seconds (~13.49 minutes)** on the **NVIDIA GeForce RTX 3050 6GB Laptop GPU** using `torch.bfloat16` AMP, without early stopping, interruption, NaNs, or Infs. Held-out validation loss on `processed_v2\val.jsonl` improved monotonically across all 9 evaluation intervals from **3.370651** (perplexity **29.0975**) at step 0 to **2.892696** (perplexity **18.0419**) at step 2,025, with **0** protected asset SHA-256 hash mismatches before or after training.

> [!NOTE]
> Phase 29 demonstrates improved next-token assistant response cross-entropy and perplexity on the held-out SFT validation split. It does **not** establish production readiness or instruction-following task quality; held-out `test.jsonl` remained completely untouched during Phase 29.

---

## 2. Protected Asset & Dataset Integrity

All **69 protected files** snapshotted in [protected_hashes_before.json](file:///C:/orbit_runs/sft_v1/phase29_training/reports/protected_hashes_before.json) matched identically in [protected_hashes_after.json](file:///C:/orbit_runs/sft_v1/phase29_training/reports/protected_hashes_after.json) (`error_count: 0`):

| Protected Asset | Path | Verified SHA-256 |
|---|---|---|
| v0.2 best checkpoint (SFT source) | `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` |
| v0.2 latest checkpoint | `C:\orbit_runs\pretraining_v2\orbit_pretraining_latest.pt` | `d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07` |
| v0.1 latest checkpoint | `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt` | `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b` |
| Model config | `configs/model_config.json` | `26bf0dcf4aca32d3e3178bc907f52abadac91f14d656f38e45ada7eb5d44f13a` |
| Production tokenizer vocab | `checkpoints/tokenizer_production_v1/vocab.json` | `eeb55e4ee004149b72da43fbc5a1143f6a5b19e7e5d4ea2cac7bcaeb300e1318` |
| Production tokenizer merges | `checkpoints/tokenizer_production_v1/merges.txt` | `018e5c4fc22db02fafca2da39dc20475ac8fa2af446e0d94451607effe3ca1fe` |
| Phase 27 benchmark | `C:\orbit_runs\pretraining_v2\reports\phase27\sft_eval_benchmark.json` | `9fc5638925163b31e743db3db929b1c87baa5be82caa63bd95dacb013f3de262` |
| `processed_v2\train.jsonl` | `C:\orbit_runs\sft_v1\processed_v2\train.jsonl` | `bc95134eca90345759d2aa2410338fbd467f71aac0ec92f3d622890f7c4098ab` |
| `processed_v2\val.jsonl` | `C:\orbit_runs\sft_v1\phase29_training` input only (`val.jsonl`) | `097b06ee62bb36243c4638f96cc2e448cf69e53c7c7c964b210a018b65bab4fc` |
| `processed_v2\test.jsonl` | Untouched held-out split (`test.jsonl`) | `8cf5b31f7203b552d2a0323ae7847389dc170c21f0196630ed57ba1dd959b262` |

### Dataset Counts (`SFTDataset`, `context_length=256`, `COMPACT_ROLE_FORMAT`)

- **Training (`processed_v2\train.jsonl`)**: `21,600` examples (`5,400` each in `en`, `hi`, `ta`, `te`), `0` skipped, `1,440,304` assistant-supervised tokens, `21,984` supervised EOS targets.
- **Validation (`processed_v2\val.jsonl`)**: `1,200` examples (`300` each in `en`, `hi`, `ta`, `te`), `0` skipped, `79,428` assistant-supervised tokens, `1,221` supervised EOS targets.
- **Test (`processed_v2\test.jsonl`)**: Hash-verified only; **never loaded** during training, validation, hyperparameter selection, or early stopping.

---

## 3. Section 4 Configuration Review & Preflight Verification

To preserve `configs/sft_config.json` unchanged (`sha256: 52c8627b0286c368996d09ab77001adfab19c6d01c1d2472b4fdc3563cec9c27`), which still referenced Phase 28's `processed\` and `C:\orbit_runs\sft_v1\{checkpoints,logs}` paths, Phase 29 kept all hyperparameters identical in [phase29_sft_config.json](file:///C:/orbit_runs/sft_v1/phase29_training/phase29_sft_config.json) while redirecting dataset and output paths to `processed_v2\` and `C:\orbit_runs\sft_v1\phase29_training\`. Note also that PyTorch logs the learning rate *after* calling `scheduler.step()`, so step-1 logged LR is `4.0e-7` (matching post-step LR ready for step 2; step 1 itself executes at `2.0e-7`).

Programmatic preflight checks in [preflight_checks.json](file:///C:/orbit_runs/sft_v1/phase29_training/logs/preflight_checks.json) verified all 7 items before training:
1. **Scheduler & Warmup**: `build_lr_scheduler` produced linear warmup from `2.0e-7` (step 1) to `3.0e-5` (step 150) and cosine decay down to `3.0e-6` (step 2,025).
2. **Max-Step Arithmetic**: `21,600 / (8 × 4) = 675` exact optimizer steps per epoch (`0` remainder examples); `3 × 675 = 2,025 = max_steps`.
3. **Accumulation Window Remainder**: Verified `_iter_accumulation_windows` handles incomplete trailing windows cleanly without dropping microbatches.
4. **Assistant-Only + EOS Loss Masking**: Inspected sampled `train` and `val` records; prompt/role headers preceding assistant output had label `-100`, while assistant tokens + EOS carried valid target IDs.
5. **Validation Masking**: Confirmed `val` records supervise only assistant response tokens + EOS (`79,428` supervised tokens across `1,200` examples).
6. **Padding Exclusion**: Collated batches via `collate_sft_batch` had `labels == -100` at every `attention_mask == 0` pad position.
7. **Resumable Checkpoint State**: Verified `save_checkpoint` stores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `step`, `epoch`, and `experiment_metadata`.
8. **Strict Weight Initialization**: Loaded `v0.2 best` into `ORBITModel` with `strict=True`: `13,817,856` parameters, `0` missing keys, `0` unexpected keys, `0` NaN/Inf values.

---

## 4. Training Curve & Resource Telemetry

- **Execution Time**: `809.37s` (`13m 29s`) for `2,025` optimizer steps (`epochs_completed = 3`, `seed = 42`, `bf16` AMP).
- **Training Loss & Gradients**:
  - Step 1 train loss: `3.572738` (`ppl = 35.6140`), final step 2,025 train loss: `2.805460` (`ppl = 16.5347`), range across all steps: `2.479282` – `3.864246`.
  - Gradient norm range: `2.003141` – `4.279665` (mean `2.5864`); **0** non-finite loss or gradient steps.
  - Throughput: mean `5,904.5` tok/s (min `1,727.33`, max `10,765.08`).
- **Memory Telemetry (`81` samples in [system_telemetry.jsonl](file:///C:/orbit_runs/sft_v1/phase29_training/logs/system_telemetry.jsonl))**:
  - CUDA allocated max: `791.0 MB` (trainer reported peak allocated: `865.13 MB`).
  - CUDA reserved peak: `1,042.0 MB`.
  - Host process RSS: `1,761.54 MB` – `2,017.83 MB`; Host available RAM during training: `2,887.18 MB` – `4,073.14 MB`.

### Validation Progression (`processed_v2\val.jsonl`, BF16 Trainer Eval)

| Step | Epoch (1-idx) | LR (post-step) | Train Loss | Val Loss | Val PPL | Best Checkpoint Updated |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 (v0.2 best) | 0 | — | — | 3.370651 | 29.0975 | Baseline |
| 225 | 1 | 2.989e-5 | 3.136030 | 3.031680 | 20.7320 | Yes |
| 450 | 1 | 2.833e-5 | 2.999586 | 2.973631 | 19.5628 | Yes |
| 675 | 1 | 2.511e-5 | 2.821925 | 2.940647 | 18.9281 | Yes |
| 900 | 2 | 2.067e-5 | 3.140632 | 2.925991 | 18.6527 | Yes |
| 1125 | 2 | 1.565e-5 | 2.863579 | 2.913807 | 18.4268 | Yes |
| 1350 | 2 | 1.075e-5 | 2.749862 | 2.903424 | 18.2365 | Yes |
| 1575 | 3 | 6.659e-6 | 3.067352 | 2.900226 | 18.1782 | Yes |
| 1800 | 3 | 3.948e-6 | 2.604132 | 2.894750 | 18.0790 | Yes |
| 2025 | 3 | 3.000e-6 | 2.805460 | **2.892696** | **18.0419** | **Yes (Final Best)** |

---

## 5. Per-Language Validation Comparison (`processed_v2\val.jsonl`)

From [val_per_language_comparison.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/val_per_language_comparison.json) (`fp32` `evaluate_sft_by_language` on `1,200` examples / `79,428` supervised tokens):

| Language | Examples | Supervised Tokens | Pre-SFT Loss (`v0.2 best`) | Post-SFT Loss (`best`, step 2025) | Delta Loss | Pre-SFT PPL | Post-SFT PPL | PPL Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,200 | 79,428 | 3.370517 | 2.892633 | **-0.477884** | 29.0936 | 18.0408 | **-37.99%** |
| **English (`en`)** | 300 | 21,873 | 3.439988 | 3.086494 | -0.353494 | 31.1866 | 21.9002 | -29.78% |
| **Hindi (`hi`)** | 300 | 25,361 | 3.154331 | 2.791103 | -0.363228 | 23.4373 | 16.2990 | -30.46% |
| **Tamil (`ta`)** | 300 | 15,677 | 3.595554 | 2.786016 | -0.809538 | 36.4359 | 16.2163 | -55.49% |
| **Telugu (`te`)** | 300 | 16,517 | 3.396867 | 2.893001 | -0.503866 | 29.8704 | 18.0474 | -39.58% |

All four target languages achieved substantial validation loss and perplexity reductions, with `orbit_instruction_tuning_best.pt` and `orbit_instruction_tuning_latest.pt` evaluating identically at step `2025`.

---

## 6. Produced Checkpoints & Artifacts

All 6 checkpoints in `C:\orbit_runs\sft_v1\phase29_training\checkpoints\` passed `verify_checkpoint_integrity` with `0` NaN/Inf tensors and saved optimizer & scheduler state dicts (note: stored `epoch` inside `CheckpointPayload` is 0-indexed: `0`, `1`, `2`):

| Checkpoint | Step | Size (MB) | SHA-256 |
|---|---:|---:|---|
| `orbit_instruction_tuning_initial_step_0.pt` | 0 | 52.75 | `023025ce5401b37d1e071ca7a608a35e107f616759b166e87986349ea57ae00a` |
| `orbit_instruction_tuning_step_675.pt` | 675 | 158.27 | `a5e7a8f4d3eb924c73e1ac8cb7b5725fbd421d4385e356e6240c4ca658761655` |
| `orbit_instruction_tuning_step_1350.pt` | 1350 | 158.27 | `8025b87b6f4f63a07ab5fe515051d4713e2b74fc8b0b5945ef7434ea2e717387` |
| `orbit_instruction_tuning_step_2025.pt` | 2025 | 158.27 | `f50c51400892075dc47f591ef6a06b59d1dc88de807583329b4c84cc38158875` |
| `orbit_instruction_tuning_best.pt` | 2025 | 158.26 | `e717a1dfcdd677cd2cbb51a831c8b668f8f4937bc8a4826a4661bb9550199153` |
| `orbit_instruction_tuning_latest.pt` | 2025 | 158.26 | `a46674739255735c16fffb83a263f2929f5da02f949d173f9b22eb29d5b24737` |

Key output artifacts under `C:\orbit_runs\sft_v1\phase29_training\`:
- Configuration & preflight: [phase29_sft_config.json](file:///C:/orbit_runs/sft_v1/phase29_training/phase29_sft_config.json), [sft_run_config.json](file:///C:/orbit_runs/sft_v1/phase29_training/logs/sft_run_config.json), [preflight_checks.json](file:///C:/orbit_runs/sft_v1/phase29_training/logs/preflight_checks.json)
- Training logs & telemetry: [metrics_instruction_tuning.jsonl](file:///C:/orbit_runs/sft_v1/phase29_training/logs/metrics_instruction_tuning.jsonl), [system_telemetry.jsonl](file:///C:/orbit_runs/sft_v1/phase29_training/logs/system_telemetry.jsonl), [sft_last_summary.json](file:///C:/orbit_runs/sft_v1/phase29_training/logs/sft_last_summary.json), [train_instruction_tuning.log](file:///C:/orbit_runs/sft_v1/phase29_training/logs/train_instruction_tuning.log)
- Evaluations: [val_baseline_v0_2_best.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/val_baseline_v0_2_best.json), [val_post_sft_evaluation.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/val_post_sft_evaluation.json), [val_per_language_comparison.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/val_per_language_comparison.json), [checkpoint_audit.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/checkpoint_audit.json), [training_telemetry_summary.json](file:///C:/orbit_runs/sft_v1/phase29_training/evaluations/training_telemetry_summary.json)
- Protected asset hashes & recovery: [protected_hashes_before.json](file:///C:/orbit_runs/sft_v1/phase29_training/reports/protected_hashes_before.json), [protected_hashes_after.json](file:///C:/orbit_runs/sft_v1/phase29_training/reports/protected_hashes_after.json), [recovery_instructions.json](file:///C:/orbit_runs/sft_v1/phase29_training/recovery/recovery_instructions.json)

---

## 7. Readiness Assessment & Next Phase Boundary

- **Phase 29 Status**: **COMPLETE**.
- Held-out `processed_v2\test.jsonl` and the locked Phase 27 benchmark remain completely unseen by Phase 29 training/selection and are ready for independent Phase 30 instruction-following, repetition, EOS, and multilingual benchmark evaluation against `v0.2 best`.
