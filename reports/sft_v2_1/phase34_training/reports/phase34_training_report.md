# PHASE 34 — CONTROLLED MULTILINGUAL SFT v2.1 TRAINING REPORT

**Date:** 2026-12-29  
**Model:** ORBIT-LLM v0.2 (`13,817,856` parameters, 6 layers, 6 heads, `d_model=384`, `context_length=256`, 8K Byte-Level BPE)  
**Isolated Run Root:** `C:\orbit_runs\sft_v2_1\phase34_training\`  
**Initialization Checkpoint:** `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` (`sha256: 2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`)  
**Phase Status & Verdict:** **PASS**

---

## 1. Executive Summary & Verdict

Phase 34 executed a reproducible, strictly isolated **3-epoch (`1,461`-step)** supervised fine-tuning run on the audited **SFT v2.1** multilingual corpus (`C:\orbit_runs\sft_v2_1\processed\`) starting strictly from the pretrained `v0.2 best` base checkpoint (never from SFT v1).

- **Training completion:** Completed all **1,461 optimizer steps across 3 full epochs** (`487` steps/epoch) in **512.37 seconds (~8m 32s)** on the NVIDIA GeForce RTX 3050 6GB Laptop GPU using `torch.bfloat16` AMP, without early stopping, interruption, NaNs, or Infs (`0` non-finite losses, `0` non-finite gradient norms).
- **Validation progression (`sft_v2_1\processed\val.jsonl`, BF16 Trainer Eval):** Validation cross-entropy improved monotonically across all 9 periodic evaluations from **3.351767** (`ppl = 28.5531`) at step `0` to **2.961367** (`ppl = 19.3244`) at step `1,458` (`orbit_sft_v2_1_best.pt`), with final step `1,461` (`orbit_sft_v2_1_latest.pt`) at **2.961441** (`ppl = 19.3258`).
- **Per-language FP32 validation (`864` examples, `74,594` supervised tokens):** Every language improved markedly from `v0.2 best` to `orbit_sft_v2_1_best.pt`: **English `-31.19%` PPL** (`31.7684 -> 21.8587`), **Hindi `-31.45%` PPL** (`23.4149 -> 16.0507`), **Tamil `-28.34%` PPL** (`26.5372 -> 19.0164`), **Telugu `-37.49%` PPL** (`33.3700 -> 20.8589`), and **Overall `-32.31%` PPL** (`28.5495 -> 19.3255`).
- **Asset & split integrity:** All **324 / 324** protected assets matched SHA-256 checksums identically before and after training (**0** missing, **0** mismatches), `sft_v2_1\processed\test.jsonl` remained completely unopened/unmodified (`sha256: 43bdaaf938bcfb7704628c09f732f2e98eddd75bc56e928fc48df485c07e6033`), and `ORBIT-LLM` repository working tree remained untouched (`0` modified source files).

**Final Verdict — PASS:** Training completed cleanly across all 3 epochs (`1,461` steps), produced integrity-verified `orbit_sft_v2_1_best.pt` and `orbit_sft_v2_1_latest.pt` checkpoints inside `C:\orbit_runs\sft_v2_1\phase34_training\checkpoints\`, and preserved all 324 protected assets unchanged. Generation-quality comparison against SFT v1 is explicitly deferred to independent Phase 35 evaluation (no quality claims are inferred from training/validation loss alone).

---

## 2. Protected Asset & Dataset Integrity

All **324** immutable baseline assets were snapshotted in [protected_hashes_before.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/protected_hashes_before.json) and independently re-verified post-training in [phase34_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_protected_asset_verification.json) (`missing_count: 0`, `mismatch_count: 0`):

| Protected Asset | Path | Verified SHA-256 | Status |
| :--- | :--- | :--- | :---: |
| Pretrained `v0.2 best` (Init Source) | `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` | Intact |
| Pretrained `v0.2 latest` | `C:\orbit_runs\pretraining_v2\orbit_pretraining_latest.pt` | `d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07` | Intact |
| Pretrained `v0.1 latest` | `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt` | `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b` | Intact |
| SFT v1 `best` checkpoint | `C:\orbit_runs\sft_v1\phase29_training\checkpoints\orbit_instruction_tuning_best.pt` | `e717a1dfcdd677cd2cbb51a831c8b668f8f4937bc8a4826a4661bb9550199153` | Intact |
| SFT v1 `latest` checkpoint | `C:\orbit_runs\sft_v1\phase29_training\checkpoints\orbit_instruction_tuning_latest.pt` | `a46674739255735c16fffb83a263f2929f5da02f949d173f9b22eb29d5b24737` | Intact |
| Model config | `ORBIT-LLM\configs\model_config.json` | `26bf0dcf4aca32d3e3178bc907f52abadac91f14d656f38e45ada7eb5d44f13a` | Intact |
| Global SFT config | `ORBIT-LLM\configs\sft_config.json` | `52c8627b0286c368996d09ab77001adfab19c6d01c1d2472b4fdc3563cec9c27` | Intact |
| Production tokenizer (`vocab.json` / `merges.txt`) | `checkpoints\tokenizer_production_v1\` | `eeb55e4e...300e1318` / `018e5c4f...effe3ca1fe` | Intact |
| SFT v2.1 `train.jsonl` | `C:\orbit_runs\sft_v2_1\processed\train.jsonl` | `ef1c5e7b8c56b81f66ee90dc66babb8a84e672bcec9c5cc536331bced5df9331` | Intact |
| SFT v2.1 `val.jsonl` | `C:\orbit_runs\sft_v2_1\processed\val.jsonl` | `14fdcda62b8c34e0d9b1d9a12118d0f07c79281aac0b63948c2faddc5e19b0a7` | Intact |
| SFT v2.1 `test.jsonl` | `C:\orbit_runs\sft_v2_1\processed\test.jsonl` | `43bdaaf938bcfb7704628c09f732f2e98eddd75bc56e928fc48df485c07e6033` | **Never Loaded / Intact** |

### SFTDataset Loading Counts (`context_length=256`, `COMPACT_ROLE_FORMAT`)

- **Training split (`train.jsonl`):** `15,564` examples (`3,926 en`, `3,945 hi`, `3,852 ta`, `3,841 te`), **`0` skipped**, `1,327,953` supervised assistant tokens, `17,220` supervised EOS targets.
- **Validation split (`val.jsonl`):** `864` examples (`218 en`, `219 hi`, `214 ta`, `213 te`), **`0` skipped**, `74,594` supervised assistant tokens, `938` supervised EOS targets.
- **Test split (`test.jsonl`):** Byte-verified by SHA-256 only (`864` records, `1,427,697` bytes); never opened or tokenized by any training or evaluation loader.

---

## 3. Configuration & Pre-Training Validation (`--preflight-only`)

Dedicated configuration at [phase34_training_config.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/phase34_training_config.json) (global `configs/sft_config.json` left unmodified) computed exact optimizer steps from `15,564` examples and `effective_batch_size = 32` (`batch_size=8`, `grad_accum=4`, `drop_last=False`):
- Microbatches per epoch: `ceil(15,564 / 8) = 1,946` (`1,945` full + `1` trailing microbatch of `4` examples).
- Optimizer steps per epoch (`_iter_accumulation_windows(..., 4)`): `ceil(1,946 / 4) = 487`.
- **Total optimizer steps (`3` epochs):** `3 × 487 = 1,461` steps.
- **Warmup & schedule:** `warmup_steps = 146` (`9.993%` of `1,461`), `AdamW` (`lr=3e-5 -> 3e-6` cosine decay, `weight_decay=0.01`, `betas=[0.9, 0.95]`, `max_grad_norm=1.0`), `eval_interval=162` (`9` periodic evals + `final_full_eval` at step `1,461`), `save_interval=487` (`1` checkpoint per epoch boundary), `early_stopping_patience=3`, `pin_memory=false`, `num_workers=0`, `seed=42`.

All **10 preflight checks** passed in [preflight_checks.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/logs/preflight_checks.json) before training began:
1. **Dataset hash verification:** Exact match on `train.jsonl`, `val.jsonl`, `test.jsonl`.
2. **Tokenizer compatibility:** `vocab_size = 8,000`, `(PAD, BOS, EOS, UNK) = (0, 1, 2, 3)`.
3. **Strict weight loading (`v0.2 best`):** `0` missing keys, `0` unexpected keys, `13,817,856` params, `0` NaN/Inf.
4. **Step & scheduler curve:** Verified linear warmup from `2.055e-7` (step `1`) -> `3.0e-5` (step `146`) -> `3.000039e-6` (step `1,461`).
5. **SFTDataset masking & padding:** Prompt tokens & padded tail (`attention_mask == 0`) received `-100`; assistant turns & EOS tokens carried valid supervision targets across sampled `train` and `val` batches.
6. **Test-split isolation:** Verified only `train.jsonl` and `val.jsonl` passed to `SFTDataset`.
7. **CUDA & BF16 support:** RTX 3050 6GB (`6,143.5 MB` total, `5,153.0 MB` free before launch), `torch.cuda.is_bf16_supported() == True`.
8. **Forward/backward smoke check without optimizer updates:** Loss `3.541840`, `100` nonzero finite gradient tensors, peak VRAM `642.69 MB`, real model SHA-256 unchanged afterward (`weights_unchanged: true`).
9. **Isolated temporary 1-step optimizer smoke test:** Cloned temporary model ran BF16 forward/backward, `clip_grad_norm_` (`6.175051`), `AdamW.step()`, `scheduler.step()`, and temp checkpoint round-trip in `tempfile.TemporaryDirectory()`, preserving real `model` parameters identically.

---

## 4. Training Metrics & Comparison with Phase 29

From [phase34_training_metrics.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_metrics.json) and [phase34_training_curves.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_curves.json):

### Phase 34 Validation Curve (`sft_v2_1\processed\val.jsonl`, BF16 Trainer Eval)

| Step | Epoch | LR (post-step) | Train Loss | Val Loss (BF16) | Val PPL | Best Checkpoint Updated |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 (`v0.2 best`) | 0 | — | — | 3.351767 | 28.5531 | Baseline |
| 162 | 1 | `2.9990e-5` | 3.118725 | 3.099827 | 22.1941 | Yes |
| 324 | 1 | `2.8798e-5` | 3.210391 | 3.044344 | 20.9963 | Yes |
| 486 | 1 | `2.5786e-5` | 3.087374 | 3.016407 | 20.4178 | Yes |
| 648 | 2 | `2.1401e-5` | 3.033981 | 2.997514 | 20.0357 | Yes |
| 810 | 2 | `1.6290e-5` | 2.940816 | 2.985009 | 19.7867 | Yes |
| 972 | 2 | `1.1211e-5` | 3.069428 | 2.973382 | 19.5580 | Yes |
| 1134 | 3 | `6.9142e-6` | 3.049994 | 2.968404 | 19.4608 | Yes |
| 1296 | 3 | `4.0354e-6` | 2.983682 | 2.964410 | 19.3833 | Yes |
| 1458 | 3 | `3.0003e-6` | 2.770673 | **2.961367** | **19.3244** | **Yes (`best.pt`)** |
| 1461 | 3 | `3.0000e-6` | 2.795053 | 2.961441 | 19.3258 | Final (`latest.pt`) |

### Direct Training Telemetry Comparison: Phase 29 (`sft_v1`) vs Phase 34 (`sft_v2_1`)

| Metric | Phase 29 (`sft_v1 / processed_v2`) | Phase 34 (`sft_v2_1 / processed`) |
|---|---|---|
| **Training / Validation Examples** | `21,600` / `1,200` | `15,564` / `864` |
| **Steps / Epochs** | `2,025` steps (`675`/epoch, 3 epochs) | `1,461` steps (`487`/epoch, 3 epochs) |
| **Warmup Steps (~10%)** | `150` (`7.4%`) | `146` (`9.99%`) |
| **Wall-Clock Time** | `809.37 s` (`13m 29s`) | `512.37 s` (`8m 32s`) |
| **Mean Throughput (tok/s)** | `5,904.50` (`min 1,727.33`, `max 10,765.08`) | `9,300.44` (`min 2,926.64`, `max 14,530.98`) |
| **Step-1 Train Loss / Last-Step Train Loss** | `3.572738` -> `2.805460` | `3.629293` -> `2.795053` |
| **Train Loss Min / Max** | `2.479282` / `3.864246` | `2.742790` / `3.629293` (`mean 3.143400`) |
| **Grad Norm Mean (Min – Max)** | `2.5864` (`2.0031` – `4.2797`) | `2.2504` (`1.8324` – `3.4176`) |
| **Non-Finite Loss / Grad Steps** | `0` / `0` | `0` / `0` |
| **Peak CUDA Allocated / Reserved (MB)** | `865.13` / `1,042.0` | `863.23` / `1,064.0` |
| **Host Process RSS Min – Max (MB)** | `1,761.54` – `2,017.83` | `1,788.47` – `1,815.90` |

---

## 5. Per-Language Validation Results & Phase 29 Context

From [phase34_per_language_validation.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_per_language_validation.json) (`fp32` `evaluate_sft_by_language` on `sft_v2_1\processed\val.jsonl`, `864` examples, `74,594` supervised tokens):

### Pre-SFT Baseline (`v0.2 best`) vs `orbit_sft_v2_1_best.pt` (Step 1,458)

| Subset | Examples | Sup. Tokens | Pre-SFT Loss | Post-SFT Loss | Delta Loss | Pre-SFT PPL | Post-SFT PPL | PPL Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 864 | 74,594 | 3.351641 | **2.961425** | **-0.390216** | 28.5495 | **19.3255** | **-32.31%** |
| **English (`en`)** | 218 | 17,616 | 3.458472 | 3.084598 | -0.373874 | 31.7684 | 21.8587 | -31.19% |
| **Hindi (`hi`)** | 219 | 18,254 | 3.153371 | 2.775755 | -0.377616 | 23.4149 | 16.0507 | -31.45% |
| **Tamil (`ta`)** | 214 | 18,787 | 3.278549 | 2.945301 | -0.333248 | 26.5372 | 19.0164 | -28.34% |
| **Telugu (`te`)** | 213 | 19,937 | 3.507656 | 3.037782 | -0.469874 | 33.3700 | 20.8589 | **-37.49%** |

### Epoch-by-Epoch FP32 Per-Language Progression (`orbit_sft_v2_1_*`)

| Checkpoint Stage (Step) | Overall Loss (PPL) | `en` Loss (PPL) | `hi` Loss (PPL) | `ta` Loss (PPL) | `te` Loss (PPL) |
|---|---:|---:|---:|---:|---:|
| Step `0` (`v0.2 best`) | 3.3516 (28.55) | 3.4585 (31.77) | 3.1534 (23.41) | 3.2785 (26.54) | 3.5077 (33.37) |
| Step `487` (Epoch 1 End) | 3.0166 (20.42) | 3.1290 (22.85) | 2.8245 (16.85) | 2.9989 (20.06) | 3.1100 (22.42) |
| Step `974` (Epoch 2 End) | 2.9734 (19.56) | 3.0941 (22.07) | 2.7878 (16.25) | 2.9555 (19.21) | 3.0536 (21.19) |
| Step `1,458` (`best.pt`) | **2.9614** (**19.33**) | **3.0846** (**21.86**) | **2.7758** (**16.05**) | **2.9453** (**19.02**) | 3.0378 (20.86) |
| Step `1,461` (`latest.pt`) | **2.9614** (**19.33**) | 3.0847 (21.86) | 2.7758 (16.05) | 2.9453 (19.02) | **3.0376** (**20.86**) |

**Cross-Phase Validation Interpretation Note:** In Phase 29, `processed_v2\val.jsonl` yielded `2.892633` overall (`18.0408` PPL), largely driven by Tamil (`2.786016`, `-55.49%` PPL) and Telugu (`2.893001`) where repetitive short extractive/quiz/translation templates artificially lowered token cross-entropy, while Hindi validation tokens dominated (`25,361` HI vs `15,677` TA). On `sft_v2_1`, supervised validation tokens are balanced (`17,616` EN / `18,254` HI / `18,787` TA / `19,937` TE), cross-split leakage is `0`, and repetitive boilerplate templates were removed. Direct raw loss numbers between Phase 29 (`processed_v2\val`) and Phase 34 (`sft_v2_1\val`) are therefore evaluated on non-identical distributions; comparative behavioral evaluation requires Phase 35 on shared prompts and held-out splits.

---

## 6. Checkpoints & Post-Training Verification

From [phase34_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_checkpoint_integrity.json) — all **6** checkpoints saved strictly under `C:\orbit_runs\sft_v2_1\phase34_training\checkpoints\` passed `verify_checkpoint_integrity` and `ORBITModel(model_cfg).load_state_dict(..., strict=True)` (`13,817,856` params, `0` missing/unexpected keys, `8,000` vocab compatibility, `0` NaN/Inf tensors):

| Checkpoint File | Step | Epoch (0-idx) | Size (MB) | SHA-256 | Strict Reload |
|---|---:|---:|---:|---|:---:|
| `orbit_sft_v2_1_initial_step_0.pt` | 0 | 0 | 52.75 | `07ecb18876fd4fd8945465354afacf3fb9895aa9ba7a3c1c68ab8ed631f17de6` | PASS |
| `orbit_sft_v2_1_step_487.pt` | 487 | 0 | 158.26 | `73ecd9812b9eebf111a085efb41bc6f84c7200b9407cb49b6030141a9b14a32b` | PASS |
| `orbit_sft_v2_1_step_974.pt` | 974 | 1 | 158.26 | `8b2d13dce572b579764be32517fba3af0cfc5386b964ffc294de1b35c9087c4f` | PASS |
| `orbit_sft_v2_1_best.pt` | 1458 | 2 | 158.26 | `0c05f0c5505bf7af3f82b93e37627debfbe6e30e983a3fe984d6824ad38e0779` | PASS |
| `orbit_sft_v2_1_step_1461.pt` | 1461 | 2 | 158.26 | `790b1d435a17b19ba29c4ece41810fcd77aea7e350dec27da5a102b61d62ecff` | PASS |
| `orbit_sft_v2_1_latest.pt` | 1461 | 2 | 158.26 | `223b9fac6a64d0d3c99442ea68e450593ebf7f9e84caeba89957f48ba0752c0f` | PASS |

---

## 7. Hardware & Memory Telemetry

From [phase34_environment_and_memory.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_environment_and_memory.json) (`103` background samples at 5s intervals):
- **Software stack:** Windows 11, Python `3.14.3`, PyTorch `2.14.1+cu126`, CUDA `12.6`, cuDNN `91002`.
- **GPU (RTX 3050 6GB Laptop GPU, compute 8.6):** Trainer peak allocated VRAM `863.23 MB` (~14.0% of 6,143.5 MB), max live allocated `771.0 MB`, max CUDA reserved `1,064.0 MB`.
- **Host RAM (23.69 GB total):** Training process RSS remained tightly bounded at **`1,788.47 – 1,815.90 MB`** (`pin_memory=false`, `num_workers=0`), finishing cleanly with system-wide available RAM ranging `556.98 – 1,871.14 MB` due to background desktop apps.

---

## 8. Required Phase 34 Deliverables Index

1. [phase34_training_report.md](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_report.md) — This report
2. [phase34_training_config.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_config.json) (and run config [phase34_training_config.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/phase34_training_config.json))
3. [phase34_training_metrics.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_metrics.json)
4. [phase34_per_language_validation.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_per_language_validation.json)
5. [phase34_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_checkpoint_integrity.json)
6. [phase34_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_protected_asset_verification.json)
7. [phase34_environment_and_memory.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_environment_and_memory.json)
8. [phase34_training_curves.json](file:///C:/orbit_runs/sft_v2_1/phase34_training/reports/phase34_training_curves.json)

Additional raw run logs and evaluations reside under [logs](file:///C:/orbit_runs/sft_v2_1/phase34_training/logs) and [evaluations](file:///C:/orbit_runs/sft_v2_1/phase34_training/evaluations).

**Boundary:** Phase 35 evaluation has not started; `orbit_sft_v2_1_best.pt` and the untouched `sft_v2_1\processed\test.jsonl` are ready for independent comparative testing against `v0.2 best` and Phase 29 SFT v1 upon your authorization.
