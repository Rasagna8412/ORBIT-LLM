# PHASE 38 — CONTROLLED MULTILINGUAL SFT v2.2 TRAINING REPORT

**Date:** 2026-12-31  
**Model:** ORBIT-LLM v0.2 (`13,817,856` parameters, 6 layers, 6 heads, `d_model=384`, `context_length=256`, 8K Byte-Level BPE)  
**Isolated Run Root:** `C:\orbit_runs\sft_v2_2\phase38_training\`  
**Initialization Checkpoint:** `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` (`sha256: 2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`, step `22,314`, pretraining stage)  
**Phase Status & Verdict:** **PASS**

---

## 1. Executive Summary & Training Verdict

Phase 38 executed a complete, strictly isolated **3-epoch (`1,350`-step)** supervised fine-tuning run on the audited **SFT v2.2** dataset (`C:\orbit_runs\sft_v2_2\processed\`) using the remediated **P0/P1 canonical serialization** (`COMPACT_ROLE_FORMAT`: `user_prefix="U: "`, `assistant_prefix="\nA:"`, `assistant_response_prefix=" "`, `turn_separator="\n"`) and **P3 EOS supervision**, initialized strictly from `pretrained v0.2 best` (`step=22,314`).

- **Completion & stability:** Completed all **1,350 optimizer steps across 3 epochs** (`450` steps/epoch) in **641.227 seconds (~10m 41s)** on the NVIDIA GeForce RTX 3050 6GB Laptop GPU using `torch.bfloat16` AMP, with **`0` non-finite losses**, **`0` non-finite gradient norms**, no early stopping, and peak allocated GPU VRAM of **`569.84 MB`**.
- **Validation progression (`sft_v2_2\processed\val.jsonl`, BF16 periodic eval):** Validation cross-entropy improved monotonically at every single evaluation from **`3.294174`** (`ppl = 26.9551`) at step `0` to **`2.943785`** (`ppl = 18.9876`) at final step `1,350`.
- **FP32 per-language validation (`800` examples, `70,603` supervised tokens):** Overall perplexity decreased **`-29.56%`** (`26.9538 -> 18.9864`):
  - **English (`en`, `18,051` tok):** `3.481263` (`32.5007` ppl) -> `3.183739` (`24.1368` ppl, **`-25.73%`**)
  - **Hindi (`hi`, `19,541` tok):** `3.109627` (`22.4127` ppl) -> `2.772912` (`16.0052` ppl, **`-28.59%`**)
  - **Tamil (`ta`, `16,118` tok):** `3.276113` (`26.4727` ppl) -> `2.923144` (`18.5997` ppl, **`-29.74%`**)
  - **Telugu (`te`, `16,893` tok):** `3.324755` (`27.7922` ppl) -> `2.904471` (`18.2556` ppl, **`-34.31%`**)
- **Resumable checkpoints & asset protection:** Saved 5 verified resumable checkpoints under [checkpoints](file:///C:/orbit_runs/sft_v2_2/phase38_training/checkpoints) (`best`, `latest`, `step_450`, `step_900`, `step_1350`). All **546 / 546** snapshotted protected files—including pretrained `v0.1` / `v0.2`, `sft_v1`, `sft_v2_1`, the 8K tokenizer, `configs/`, `Phase 26/27/30/35` benchmarks, `ORBIT-LLM` repo (`cc54c9a`), and locked `sft_v2_2\processed\test.jsonl`—matched SHA-256 identically before and after training.

**Final Verdict — PASS:** Phase 38 training completed cleanly, improved validation cross-entropy across all four languages without numerical instability or overfitting, and preserved all protected baseline assets. Behavioral generation and instruction-following evaluation on the held-out `test.jsonl` and independent benchmarks are explicitly deferred to **Phase 39** (not started here).

---

## 2. Candidate Config Verification & Preflight Audit

Inspected [sft_v2_2_training_config_candidate.json](file:///C:/orbit_runs/sft_v2_2/manifests/sft_v2_2_training_config_candidate.json) and resolved it without altering any candidate hyperparameter into [phase38_training_config.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_config.json):

- **Core candidate settings preserved identically:** `batch_size=4`, `gradient_accumulation_steps=8` (effective batch size `32`), `context_length=256`, `epochs=3` (`450` steps/epoch -> `max_steps=1350`), `learning_rate=4e-5`, `min_learning_rate=4e-6`, `warmup_steps=60`, `weight_decay=0.01`, `max_grad_norm=1.0`, `use_amp=true`, `amp_dtype="bfloat16"`, `early_stopping_patience=3`, `training_stage="instruction_tuning"`.
- **Launcher operational parameters:** `truncation_policy="error"` (zero silent truncation), `eval_interval=150` (`9` full validations), `save_interval=450` (epoch boundaries), `final_full_eval=true`, `num_workers=0`, `pin_memory=false`, `seed=42`, `betas=[0.9, 0.95]`, `scheduler="cosine"`.
- **Dataset counts (`SFTDataset`, unpacked, canonical serialization):**
  - `train.jsonl`: `14,400` examples (`3,600` per EN/HI/TA/TE), `0` skipped, `1,242,757` supervised tokens, `17,900` EOS targets.
  - `val.jsonl`: `800` examples (`200` per EN/HI/TA/TE), `0` skipped, `70,603` supervised tokens, `1,003` EOS targets.
  - `test.jsonl`: SHA-256 `198a6d5c152265aaf5dee894850657f2832f57f41c4902f06f6c73be8338b44b` verified before and after; **never opened or loaded**.
- **Isolated CUDA forward/backward smoke test ([preflight_checks.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/logs/preflight_checks.json)):**
  - Microbatch `(4, 140)` (`288` supervised tokens): `loss=3.808779`, `grad_norm_l2=6.811428` (`100/100` finite non-zero gradients), `peak_vram_mb=238.99`, `real_model_weight_drift=0.0`, plus cloned 1-step optimizer/checkpoint round-trip (`clip_grad_norm=6.870403`).

---

## 3. Training Progression & Telemetry

From [phase38_training_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_metrics.json) and [phase38_training_curves.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_curves.json):

| Step | Epoch | LR | Train Loss | Val Loss (BF16) | Val PPL | Best Updated |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 (`v0.2 best`) | 0 | — | — | `3.294174` | `26.9551` | Baseline |
| 150 | 1 | `3.9569e-5` | `3.496783` | `3.085203` | `21.8719` | Yes |
| 300 | 1 | `3.7012e-5` | `3.142917` | `3.036656` | `20.8354` | Yes |
| 450 | 1 | `3.2473e-5` | `2.885361` | `2.999720` | `20.0799` | Yes |
| 600 | 2 | `2.6553e-5` | `3.107945` | `2.983591` | `19.7586` | Yes |
| 750 | 2 | `2.0031e-5` | `3.038107` | `2.967633` | `19.4458` | Yes |
| 900 | 2 | `1.3770e-5` | `3.067108` | `2.959037` | `19.2794` | Yes |
| 1050 | 3 | `8.5941e-6` | `3.204030` | `2.953189` | `19.1670` | Yes |
| 1200 | 3 | `5.1877e-6` | `2.802716` | `2.947328` | `19.0550` | Yes |
| **1350** | **3** | `4.0000e-6` | `2.899190` | **`2.943785`** | **`18.9876`** | **Yes (`best.pt`)** |

- **Training loss trajectory:** `step 1 = 3.396553` -> `final step 1350 = 2.899190` (`min = 2.557222`, `mean = 3.069546`, `max = 3.560930`).
- **Gradient norms:** `min = 1.8406`, `mean = 2.2281`, `max = 3.0053` (`0` non-finite events).
- **Throughput & memory:** `mean = 6,338.04 tok/s` (`min = 2,520.90`, `max = 10,246.34`), `gpu_peak_allocated_mb = 569.84 MB` (`684.0 MB` reserved out of `6,143.5 MB` total), host `process_rss_mb = 1,924.35 MB` (`system_ram_available_mb = 708.1 MB` after completion).

---

## 4. Per-Language Validation Results (`val.jsonl`, FP32)

From [phase38_per_language_validation.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_per_language_validation.json) (`800` balanced examples):

| Subset | Examples | Sup. Tokens | Step 0 Loss (PPL) | Step 450 (Ep. 1) | Step 900 (Ep. 2) | Step 1350 Best Loss (PPL) | PPL Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 800 | 70,603 | `3.294123` (`26.9538`) | `2.999632` (`20.0781`) | `2.958942` (`19.2776`) | **`2.943722` (`18.9864`)** | **`-29.56%`** |
| **English (`en`)** | 200 | 18,051 | `3.481263` (`32.5007`) | `3.220784` (`25.0478`) | `3.193256` (`24.3676`) | **`3.183739` (`24.1368`)** | `-25.73%` |
| **Hindi (`hi`)** | 200 | 19,541 | `3.109627` (`22.4127`) | `2.832560` (`16.9889`) | `2.787515` (`16.2406`) | **`2.772912` (`16.0052`)** | `-28.59%` |
| **Tamil (`ta`)** | 200 | 16,118 | `3.276113` (`26.4727`) | `2.978574` (`19.6598`) | `2.937383` (`18.8664`) | **`2.923144` (`18.5997`)** | `-29.74%` |
| **Telugu (`te`)** | 200 | 16,893 | `3.324755` (`27.7922`) | `2.976672` (`19.6224`) | `2.927436` (`18.6797`) | **`2.904471` (`18.2556`)** | **`-34.31%`** |

*(Because `sft_v2_2\processed\val.jsonl` enforces longer response floors `>=10` tokens, expanded multi-turn representation, and zero short-stub leakage compared to `sft_v2_1`, raw cross-entropy values here reflect the cleaner distribution rather than identical prompt sets; qualitative and benchmark comparisons are reserved for Phase 39.)*

---

## 5. Checkpoint Integrity, Resumability & Protected Asset Audit

All **5** checkpoints inside `C:\orbit_runs\sft_v2_2\phase38_training\checkpoints\` passed `verify_checkpoint_integrity`, `strict=True` model reload (`13,817,856` params, `vocab_size=8000`, `0` NaN/Inf in weights and optimizer tensors), source SHA-256 provenance (`2cb37978...`), and optimizer+scheduler state preservation ([phase38_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_checkpoint_integrity.json)):

| Checkpoint File | Step | Epoch (0-idx) | Size (MB) | SHA-256 | Resumable & Strict OK |
|---|---:|---:|---:|---|:---:|
| `orbit_instruction_tuning_best.pt` | 1350 | 2 | 158.26 | `42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b` | PASS |
| `orbit_instruction_tuning_latest.pt` | 1350 | 2 | 158.26 | `7a4a39bee8219ecf9fdfaecebbf6005a9ba7db3f7ec976e1e1ba479ef2dc3e98` | PASS |
| `orbit_instruction_tuning_step_1350.pt` | 1350 | 2 | 158.27 | `11ca1247d26294f7ba355c92dbbda1757084c32397ecc04972549696ea3c2e49` | PASS |
| `orbit_instruction_tuning_step_450.pt` | 450 | 0 | 158.26 | `5ee86a545fcf90469cf95065485c0f44ba1cca59860a7947f3cec7ddba020e51` | PASS |
| `orbit_instruction_tuning_step_900.pt` | 900 | 1 | 158.26 | `53e4ecca3da4a7794e367266eb53046ffdb9d0d5359f04693a0785a5b511f618` | PASS |

All **546 / 546** snapshotted baseline assets matched SHA-256 identically before and after Phase 38 (`missing_files: []`, `mismatched_files: []`, `ORBIT-LLM` git clean at HEAD `cc54c9a18caf59f7fad3cbe932c06b3decd105a8` — see [phase38_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_protected_asset_verification.json)).

---

## 6. Deliverables Index (`C:\orbit_runs\sft_v2_2\phase38_training\reports\`)

1. [phase38_training_report.md](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_report.md)
2. [phase38_training_config.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_config.json)
3. [phase38_training_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_metrics.json)
4. [phase38_per_language_validation.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_per_language_validation.json)
5. [phase38_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_checkpoint_integrity.json)
6. [phase38_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_protected_asset_verification.json)
7. [phase38_training_curves.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_training_curves.json)
8. [phase38_final_verification.json](file:///C:/orbit_runs/sft_v2_2/phase38_training/reports/phase38_final_verification.json)

Phase 38 is complete. Phase 39 has not started.
