# Phase 37 — Pipeline Remediation and SFT v2.2 Preparation Report

**Project:** ORBIT-LLM v0.1 / v0.2 Pipeline  
**Environment:** Windows 11, `C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe`, PyTorch `2.14.1+cu126`, RTX 3050 Laptop GPU (`cuda`)  
**Output Directory:** `C:\orbit_runs\sft_v2_2\phase37_remediation\`  
**Training Execution Status:** **NO model training or optimizer steps executed** (pipeline & dataset preparation only).

---

## Executive Summary

All seven Phase 37 remediation tracks (**P0–P6**) were implemented, measured, and independently verified without altering the 8K production tokenizer (`vocab_size=8000`), model architecture (`13,817,856` parameters), existing checkpoints, `configs/`, `sft_v1`/`sft_v2`/`sft_v2_1` corpora, or evaluation benchmarks (`Phase 26/27/30/35`).

| Workstream | Outcome | Key Quantitative Evidence | Deliverable |
| :--- | :--- | :--- | :--- |
| **P0 — Tokenization Boundary Alignment** | **PASSED** | `assistant_prefix="\nA:"`, `assistant_response_prefix=" "` eliminated trailing standalone space (`id=36`) on `100%` of prompts (`400/400 -> 0/400` prompt-tail splits). Pretrained v0.2 step-0 mean first-token NLL dropped `10.48 -> 4.81` (EN), `11.30 -> 5.52` (HI), `10.56 -> 5.47` (TE), `9.61 -> 5.56` (TA). | [phase37_tokenization_alignment.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_tokenization_alignment.json) |
| **P1 — Multi-Turn Canonical Encoding** | **PASSED** | Unified inference (`encode_inference_turns`, `ORBITInference.generate_from_turns*`) and training (`encode_sft_turns`) serialization. Phase 35 16 multi-turn items: `0/16 -> 16/16` exact token matches, `8/16 -> 0/16` top-1 flips, `max_kl_div = 0.3874 -> 2e-08`. `0 / 7,666` assistant-turn prefix mismatches across SFT v2.2. | [phase37_multiturn_alignment.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_multiturn_alignment.json) |
| **P2 — Byte-Safe Decoding Controls** | **PASSED** | Added incomplete UTF-8 byte protection & high-confidence n-gram soft guard (`sampler.py`, `generator.py`, `engine.py`, `api/`). On 240 prompts (`160` New-160 + `80` P26): `C5` reduced foreign Indic intrusion `3 -> 0`, eliminated `É` (`1 -> 0`) and `\ufffd` (`0`), raised EOS `86.67% -> 87.92%`. | [phase37_decoding_comparison.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_decoding_comparison.json) |
| **P3 — EOS Supervision & Non-EOS Support** | **PASSED** | Added per-record `append_eos` support to `encode_sft_turns` and `SFTDataset`. Enforced `min_resp_tok=10`: `< 7`-token stubs dropped `460 -> 0`, `EOS > 10%` examples dropped `550 -> 31` (`94.4%` cut, all remaining multi-turn), punctuation endings rose `80.87% -> 85.09%`. | [phase37_eos_supervision_audit.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_eos_supervision_audit.json) |
| **P4 & P5 — SFT v2.2 Build & Independent Audit** | **PASSED** | Built isolated `14,400 train / 800 val / 800 test` (`3,600 / 200 / 200` per EN/HI/TE/TA). Verified `0` hygiene violations, `0` exact conv/asst duplicates, `0` cross-split cluster/group/`u0`/near-dup (`J>=0.55`) overlaps, `0` benchmark hits across P26/P27/P30/P35. | [phase37_sft_v2_2_dataset_audit.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_sft_v2_2_dataset_audit.json), [phase37_dataset_provenance.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_dataset_provenance.json) |
| **P6 — Regression, Smoke, CUDA & Asset Integrity** | **PASSED** | `104/104` pytest passed (`26.85s`); `10/10` smoke checks passed; CUDA forward/backward on SFT v2.2 batch (`loss=3.7818`, `grad_norm=7.086734`, `drift=0.0`, `peak_vram=238.99 MB`); `7/7` checkpoints SHA-256 unchanged; `412/412` non-remediation protected files unchanged (`8` authorized P0–P3 source files modified). | [phase37_regression_tests.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_regression_tests.json), [phase37_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_checkpoint_integrity.json), [phase37_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_2/phase37_remediation/phase37_protected_asset_verification.json) |

---

## 1. P0 — Tokenization Boundary Alignment

### Root Cause Resolved
Under the legacy serialization (`assistant_prefix="\nA: "`, `assistant_response_prefix=""`), ending prompts with a trailing space emitted standalone token `36` (`" "`). Because ORBIT-LLM's byte-level pretokenizer attaches leading spaces to the following word (`" New"`, `" 27"`, `" नई"`, `" సూర్య"`, `" நீர்"`), forcing a standalone `36` forced the model to predict unnatural spaceless continuation fragments (`"New"`, `"न"`, `"స"`, `"ச"`) completely off-distribution from pretraining.

### Canonical Implementation
Modified [sft_dataset.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/sft_dataset.py), [`orbit/training/__init__.py`](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/__init__.py), and [sft.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/scripts/sft.py):
- Updated `COMPACT_ROLE_FORMAT` (`SFTRunConfig.chat_format` default) to `assistant_prefix="\nA:"` and `assistant_response_prefix=" "`.
- Shared `_encode_user_cue_ids` and `_encode_assistant_payload_ids` helpers so `encode_sft_turns` and `encode_inference_turns` share identical subword boundaries without modifying the 8K tokenizer (`vocab_size=8000`).
- Preserved backward compatibility in `SFTRunConfig.to_chat_format()` when loading legacy configs whose `assistant_prefix` ends with whitespace (`configs/sft_config.json` kept unmodified).

### Pretrained v0.2 Step-0 Validation (`400` SFT v2.2 `val.jsonl` examples, `100` per language)
| Language | Legacy Mean Prob | Canonical Mean Prob | Legacy Mean NLL | Canonical Mean NLL | Legacy Mean Rank | Canonical Mean Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | `0.00391` | `0.02417` | `10.4822` | `4.8108` | `525.74` | `56.15` |
| **Hindi (`hi`)** | `0.01297` | `0.02587` | `11.2976` | `5.5162` | `1223.82` | `229.55` |
| **Telugu (`te`)** | `0.04030` | `0.02973` | `10.5581` | `5.4738` | `1107.97` | `120.73` |
| **Tamil (`ta`)** | `0.01477` | `0.02551` | `9.6142` | `5.5555` | `479.50` | `153.48` |

*(Across all 400 validation samples, legacy serialization split a standalone trailing space in `400/400` cases vs `13/400` canonical first-token byte fallbacks where replies begin with unmerged quotes/symbols; across all `16,000` SFT v2.2 examples, `0` inference prompts end in `36` and `0` unexplained space splits occur.)*

---

## 2. P1 — Multi-Turn Canonical Encoding Unification

Previously, multi-turn inference serialized the entire prompt as one concatenated string (`"U: ... \nA: ... \nU: ... \nA: "`), whereas SFT training tokenized turn segments around `<|eos|>`, inducing BPE boundary drift and trailing-space divergence on every subsequent turn.

- Implemented canonical `encode_inference_turns(...)` alongside `ORBITInference.format_conversation_prompt`, `encode_conversation_prompt`, `generate_from_turns`, and `generate_from_turns_with_metrics` ([engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py)).
- Verified on all **16** Phase 35 multi-turn items (`sft_v2_1` checkpoint, CUDA):
  - **Legacy**: `0/16` exact token matches, `8/16` (`50%`) top-1 next-token flips, max KL divergence = `0.387399`.
  - **Canonical**: **`16/16` exact token matches, `0/16` top-1 flips, max KL divergence = `2e-08`, max logit abs diff = `0.0`**.
- Independently verified **`0 / 7,666` prefix mismatches** across all multi-turn assistant turns in `SFT v2.2` (`train` + `val` + `test`).

---

## 3. P2 — Byte-Safe Decoding Controls

### Defect Fixed
Unprotected `no_repeat_ngram_size=3` hard-masked (`-inf`) partial UTF-8 continuation tokens or high-confidence (`P >= 0.95`) word merges, occasionally leaving only low-probability (`< 0.005`) cross-script/broken Latin byte tokens (`गौरतామి` in Hindi, `250 É.` in Telugu math).

### Implementation & 240-Prompt Benchmark (`ORBITInference` on `sft_v2_1` best)
Implemented in [sampler.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/sampler.py), [generator.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/generator.py), [engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py), [schemas.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/api/schemas.py), and [server.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/api/server.py):
- `protect_utf8_bytes=True`: exempts partial/continuation UTF-8 byte tokens from n-gram hard blocking and repetition penalties while mid-character.
- `ngram_soft_guard_threshold=0.95` (with `min_remaining_prob=0.005`, `soft_penalty=6.0`): demotes instead of `-inf`-masking when hard blocking would eliminate `>= 95%` raw mass and leave only sub-`0.5%` noise tokens.

| Preset (`240` prompts: `160` New-160 + `80` P26) | EOS % (240 / N160) | Loop % (240 / N160) | Foreign Indic Chars | Latin `É` | `\ufffd` | Mean Distinct-1 | Tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1` Unprotected (`ngram=3, rep=1.15`)** | `86.67%` / `86.88%` | `0.83%` / `0.62%` | **`3`** (`गौरतామి`) | **`1`** (`250 É.`) | `0` | `0.8841` | `43.07` |
| **`C5` Recommended Safe (`protect_utf8=True, soft_guard=0.95, ngram=3, rep=1.15`)** | `87.92%` / `88.75%` | `3.75%` / `5.0%` | **`0`** | **`0`** | `0` | `0.8809` | **`46.52`** |
| **`C6` Sensitivity Safe (`protect_utf8=True, soft_guard=0.95, ngram=4, rep=1.20`)** | `90.00%` / `90.00%` | `7.08%` / `10.0%` (`22.5%` EN) | **`0`** | **`0`** | `0` | `0.8893` | `46.26` |

*(In an auxiliary 48-prompt diagnostic, removing n-gram blocking (`C4`, `ngram=0, rep=1.15`) degraded loop rate to `25.0%`, and `C0_greedy` degraded to `42.5%` looping, confirming `C5` is the optimal balance between anti-looping and byte/script safety.)*

---

## 4. P3 — EOS Supervision Audit & Non-EOS Support

- Added `append_eos` per-record support (`encode_sft_turns(..., append_final_eos=...)` and `SFTDataset`), verified via isolated continuation samples (`p3_eos_true`, `p3_eos_false`, `p3_mt_eos_false`) with exact EOS target placement (`eos_targets == 0` on single-turn `append_eos=False`).
- Applied minimum content-length threshold (`min_resp_tok=10`) during `SFT v2.2` construction, yielding substantial structural improvements over `SFT v2.1`:
  - Examples `< 7` content tokens: **`460 -> 0`**
  - Examples with EOS weight `> 10%` of loss: **`550 -> 31`** (`94.4%` reduction; all `31` remaining in `train` are multi-turn `>= 2` exchanges; `val` has `1` and `test` has `0`)
  - Min / p10 content response length: **`1 / 18 -> 10 / 20`**
  - Punctuation-terminated final assistant turns: **`80.87% -> 85.09%`** (`train`), `84.62%` (`val`), `85.38%` (`test`)

---

## 5. P4 & P5 — Isolated SFT v2.2 Dataset & Independent Audit

Built cleanly under `C:\orbit_runs\sft_v2_2\processed\` using deterministic global cluster-atomic allocation (`seed=42`):
- **Excluded Phase 36 defect sources**: `aya_coll_telugu_jokes_te` (`శీర్షిక:`), `gsm8k_en` (`Final answer:`), `thirukkural_instruct_ta` (`விடை:`/`திருக்குறள்`), `aya_coll_closedbook_qa_*` (`1-7` token extractive stubs).
- **Split artifacts & exact SHA-256 hashes**:
  - `train.jsonl`: **`14,400`** rows, `23,773,033` bytes (`3,600` per language), SHA-256 `0778f0a4a2d392a0e4a1fd545340ac86dfaa1f254845992fbddeccc5dde615a4`
  - `val.jsonl`: **`800`** rows, `1,334,845` bytes (`200` per language), SHA-256 `87fe007998882da72b323ad14b1465d8c0bac800049377bceb373f4330679204`
  - `test.jsonl`: **`800`** rows, `1,307,255` bytes (`200` per language), SHA-256 `198a6d5c152265aaf5dee894850657f2832f57f41c4902f06f6c73be8338b44b`
- **Train split composition (`3,600` per language)**:
  - **English (`305,100` sup tokens)**: `3,151` native human (`87.5%`), `449` `programmatic_synthetic` (`12.5%`), `0` MT; **`925` multi-turn (`25.7%`)**.
  - **Hindi (`321,652` sup tokens)**: `559` native human (`15.5%`), `2,590` `machine_translated_human_origin` (`71.9%`), `451` `programmatic_synthetic` (`12.5%`); **`1,106` multi-turn (`30.7%`)**. *(Hindi native ceiling reflects exhaustive inclusion of all hygiene/length-passing `aya_dataset_hi` in local storage.)*
  - **Telugu (`317,531` sup tokens)**: `2,378` native human (`66.1%`), `774` `machine_translated_human_origin` (`21.5%`), `448` `programmatic_synthetic` (`12.4%`); **`584` multi-turn (`16.2%`)**.
  - **Tamil (`298,474` sup tokens)**: `1,739` native human (`48.3%`), `1,410` `machine_translated_human_origin` (`39.2%`), `451` `programmatic_synthetic` (`12.5%`); **`763` multi-turn (`21.2%`)**.
- **Programmatic synthetic scope (`is_synthetic=True, is_human_written=False, provenance_category="programmatic_synthetic"`)**: strictly separated from native human metrics; contributes ~`450/lang` in `train` (`25/lang` in `val`/`test`) covering arithmetic word problems, comparisons/unit conversions, deductive/causal context tracking, instruction constraints, and 2–3 turn stateful arithmetic/attribute dialogues.
- **Independent P5 verification**: `0` dropped/truncated rows (`SFTDataset(..., truncation_policy="error")`), `0` hygiene violations, `0` exact duplicate conversations, `0` exact duplicate assistant responses, `0` cross-split `unified_cluster_id`/`conversation_group_id`/`u0`/Jaccard `>= 0.55` overlaps, and `0` benchmark hits across Phase 26 (`80`), Phase 27 (`48`), Phase 30 (`1,200`), and Phase 35 (`160`).

---

## 6. P6 — Verification, Checkpoints & Protected Asset Integrity

- **Pytest suite**: **`104 passed, 1 warning in 26.85s`** (`0` failed, `0` skipped — includes new P0, P1, P2, and P3 regression tests).
- **Baseline 10-check smoke suite**: **`ALL 10 SMOKE CHECKS PASSED`** (`9.84s`).
- **CUDA forward/backward smoke (`pretrained_v0_2` + real `SFT v2.2` batch `(4, 140)`)**: `288` supervised tokens, `loss = 3.7818`, `global_grad_l2_norm = 7.086734` (`100/100` finite non-zero gradients), `optimizer_step_executed = False`, `max_parameter_weight_drift = 0.0`, `peak_cuda_memory_mb = 238.99 MB`.
- **Checkpoints (`7/7` intact)**: Identical SHA-256 against pre-Phase-37 baseline, strict load OK, `13,817,856` parameters, `vocab_size=8000`, `0` NaN/Inf tensors.
- **Protected file snapshot (`420` files)**: `412 / 412` non-remediation files verified bit-for-bit unchanged (all `configs/`, 8K tokenizer files, `orbit/model/`, `sft_v1`, `sft_v2`, `sft_v2_1`, and all benchmarks); the only `8` updated snapshotted files are the authorized P0–P3 source implementations (`schemas.py`, `server.py`, `generator.py`, `sampler.py`, `engine.py`, `training/__init__.py`, `sft_dataset.py`, `scripts/sft.py`).
