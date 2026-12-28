# Phase 28 — Step 8: SFT Pipeline Implementation & Test Report

**Verification Date**: `2026-12-28`  
**Python Environment**: `C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe` (`Python 3.14.3`, `PyTorch 2.14.1+cu126`, `CUDA RTX 3050 6GB`)  
**Status**: `PASSED` (`98/98` pytest + `10/10` smoke checks + `preflight_ok`, zero protected file modifications)

---

## 1. Files Implemented for Phase 28 SFT Infrastructure

| File | Role & Key Exports / Features |
| :--- | :--- |
| [orbit/training/sft_dataset.py](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/sft_dataset.py) | `SFTChatFormat`, `COMPACT_ROLE_FORMAT`, `normalize_sft_turns`, `encode_sft_turns` (`parse_special_tokens=False`, assistant-only `-100` masking, per-turn `<|eos|>` supervision, `drop_trailing_turns`/`truncate_tail`/`error` truncation policies), `SFTDataset`, `collate_sft_batch`, `create_sft_dataloader`, `group_aware_sft_split`, `evaluate_sft_by_language`. |
| [orbit/training/__init__.py](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/__init__.py) | Exports SFT dataset, format, collation, dataloader, splitting, and per-language evaluation APIs. |
| [configs/sft_config.json](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/configs/sft_config.json) | Stage-specific SFT defaults: `batch_size=8`, `gradient_accumulation_steps=4` (`effective_batch_size=32`), `context_length=256`, `learning_rate=3e-5`, `min_learning_rate=3e-6`, `warmup_steps=150`, `epochs=3`, `max_steps=2025`, `eval_interval=225`, `save_interval=675`, `early_stopping_patience=3`, `amp_dtype="bfloat16"`, `pin_memory=false`, `training_stage="instruction_tuning"`. |
| [scripts/sft.py](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/scripts/sft.py) | `SFTRunConfig`, `_assert_safe_sft_checkpoint_dir`, `launch_sft`, CLI supporting `--init-from-weights`, `--resume`, `--resume-from`, `--preflight-only`, `ResumableSeededSampler`, token-weighted `ORBITTrainer` integration, and end-of-run `evaluate_sft_by_language`. |
| [tests/test_sft.py](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/tests/test_sft.py) | Dedicated 12-test SFT verification suite covering EN/HI/TE/TA encoding, multi-turn EOS supervision, prompt/padding masking math, truncation, splitting, isolated checkpoint/resume, and CPU/CUDA parity. |

---

## 2. Exact Commands & Verified Test Results

### 2.1 SFT Launcher Preflight (`--preflight-only`)
Command:
```powershell
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe scripts\sft.py --config configs\sft_config.json --preflight-only
```
Result (`exit 0`, zero output directories created):
- `status`: `"preflight_ok"` (`dataset_class: "SFTDataset"`, `packed_sequences_used: false`, `resolved_device: "cuda"`)
- **Tokenizer**: `ORBITByteLevelBPE`, `vocab_size = 8000`, `PAD=0, BOS=1, EOS=2, UNK=3`
- **Source Checkpoint**: `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` (`step=22314`, `epoch=2`, `sha256=2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`)
- **Training Split (`train.jsonl`)**: `21,600` examples (`5,400` each for `en`, `hi`, `ta`, `te`), `0` skipped, **`1,438,339` supervised tokens**, **`21,985` EOS targets**
- **Validation Split (`val.jsonl`)**: `1,200` examples (`300` each for `en`, `hi`, `ta`, `te`), `0` skipped, **`80,716` supervised tokens**, **`1,220` EOS targets**

### 2.2 Full Pytest Suite (`98 Passed, 0 Failed`)
Command:
```powershell
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe -m pytest tests/ -v
```
Result: **`98 passed, 1 warning in 30.96s`** (`1` pre-existing `StarletteDeprecationWarning` from `fastapi/testclient.py`; `0` failures, `0` skipped tests).

All `12` tests in [tests/test_sft.py](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/tests/test_sft.py) passed:
1. `test_single_turn_multilingual_encoding_and_roundtrip` — exact EN/HI/TE/TA round-trips, prompt `-100` masking, and `parse_special_tokens=False` injection protection.
2. `test_multi_turn_conversation_masking_and_eos_supervision` — 2-turn conversation supervises both assistant turns + `2` `<|eos|>` targets while masking user turns; validates `format_prompt_for_inference`.
3. `test_empty_inputs_and_invalid_turns_handling` — validates `ValueError` enforcement and `drop_unfit=True` counting.
4. `test_sft_collate_dynamic_padding_and_attention_mask` — validates dynamic batch padding, `-100` padding targets, and boolean `attention_mask`.
5. `test_sft_truncation_policies` — verifies `drop_trailing_turns`, `truncate_tail` (preserving final `<|eos|>`), `error`, and prompt-overflow `fits=False`.
6. `test_assistant_only_loss_masking_zero_prompt_and_padding_sensitivity` — proves exact loss match against supervised-only indices and bit-identical loss + gradients when padded token IDs change.
7. `test_eos_handling_and_language_balanced_eval` — verifies `evaluate_sft_by_language` produces per-language loss/perplexity cleanly with zero weight mutation or gradient creation.
8. `test_group_aware_sft_split_and_determinism` — verifies deterministic splits with `seed=42` and zero `conversation_group_id` overlap across splits.
9. `test_sft_dataset_preprocessing_determinism` — verifies two consecutive JSONL loads yield identical tensors and token statistics.
10. `test_sft_launcher_protected_dirs_and_config_validation` — confirms `_assert_safe_sft_checkpoint_dir` blocks `checkpoints/`, `configs/`, `data/`, `C:\orbit_runs\pretraining_v1`, `C:\orbit_runs\pretraining_v2`, and source checkpoint directory.
11. `test_sft_checkpoint_save_and_resume_with_trainer` — executes isolated toy 2-step SFT + resume to step 4 inside `tmp_path` only, confirming provenance recording and unchanged source checkpoint bytes.
12. `test_sft_forward_backward_cpu_and_cuda_parity` — confirms finite losses and gradients on CPU and CUDA (`< 1e-4` loss agreement).

### 2.3 End-to-End Smoke Suite (`10/10 Passed`)
Command:
```powershell
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe scripts\run_smoke_test.py
```
Result: **`ALL 10 SMOKE CHECKS PASSED.`** (`device=cuda`, smoke loss `6.1020 -> 5.5051`, generation & API/Frontend integration verified).
