# Phase 37 — Recommendations for Future SFT v2.2 Training & Evaluation

> **Scope Notice:** No model training, weight updates, or optimizer steps were executed in Phase 37. The recommendations below synthesize the verified P0–P6 diagnostics and define concrete parameters for an authorized future **Phase 38** run.

---

## 1. Canonical Training & Serialization Configuration

- **Always use `COMPACT_ROLE_FORMAT` (`assistant_prefix="\nA:"`, `assistant_response_prefix=" "`)**: Never fall back to `"\nA: "` (`configs/sft_config.json` still carries the historical value to keep protected Phase 29–35 configs intact). An isolated candidate config has been pre-written to [`sft_v2_2_training_config_candidate.json`](file:///C:/orbit_runs/sft_v2_2/manifests/sft_v2_2_training_config_candidate.json) pointing cleanly to `C:\orbit_runs\sft_v2_2\processed\`.
- **Enforce `truncation_policy="error"` on SFT v2.2**: All `14,400` train / `800` val / `800` test records fit strictly inside `context_length=256` under `COMPACT_ROLE_FORMAT` (`0` truncated). Passing `--truncation-policy error` prevents silent loss of trailing assistant responses.
- **Initialize strictly from `pretrained_v0_2` best checkpoint (`2cb37978...`)**: Do not resume weights from `sft_v1` or `sft_v2_1`, both of which were trained under the legacy space-split boundary (`\nA: `).

## 2. Recommended Training Hyperparameters (RTX 3050 6 GB VRAM)

| Parameter | Recommended Value | Rationale |
| :--- | :---: | :--- |
| `batch_size` / `grad_accum` | `4` / `8` (effective `32`) | Matches CUDA smoke VRAM footprint (`238.99 MB` peak at batch 4, seq 140) comfortably inside 6 GB VRAM and Windows 24 GB RAM constraints. |
| `amp_dtype` | `bfloat16` (`use_amp=True`) | Hardware-supported on RTX 3050 (`compute 8.6`) without gradient scaling overflow. |
| `learning_rate` / `min_lr` | `4e-5` / `4e-6` | Gentle cosine decay suited to `14,400` examples (`450` optimizer steps/epoch; `1,350` steps over `3` epochs) to prevent overwriting pretrained multilingual competence while adapting to the fixed `\nA:` boundary. |
| `warmup_steps` / `early_stopping_patience` | `60` / `3` | Smooth warmup (~13% of epoch 1) with validation monitoring against `val.jsonl` (`800` examples); keep `test.jsonl` locked exclusively for post-training evaluation. |

## 3. Recommended Production Decoding Preset

Deploy **`C5_safe_utf8_softguard_ngram3_rep115`**:
- `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`
- `repetition_penalty=1.15`, `no_repeat_ngram_size=3`
- `protect_utf8_bytes=True`, `ngram_soft_guard_threshold=0.95` (`min_remaining_prob=0.005`, `soft_penalty=6.0`)

**Rationale & Caveat:** On the 240-prompt benchmark, `C5` eliminated all cross-Indic byte corruption (`3 -> 0`) and Latin `É` corruption (`1 -> 0`) while lifting EOS completion (`86.67% -> 87.92%`) and throughput (`46.52 tok/s`). Note that `C5`'s `-6.0` soft demotion on `P >= 0.95` trigrams can allow occasional recurring structured tokens (e.g., `× 95 × 86...`), giving a `3.75%` loop rate vs `C1`'s `0.83%` (and `C6`'s `7.08%`). If evaluating strictly for zero looping in English open-ended text, `C5` remains preferable over `C6` (`22.5%` EN trigram repeat). For all multi-turn evaluation suites, invoke `ORBITInference.generate_from_turns_with_metrics` rather than manually joining string prompts.

## 4. Known Data & Capacity Realities to Watch in Phase 38+

1. **Hindi native ratio ceiling (`15.5%`)**: Because all qualifying local `aya_dataset_hi` examples were exhausted (`559` in train after dedup & length filtering), Hindi supervision still relies `71.9%` on cleaned `machine_translated_human_origin` (`indic_align_oasst_hi`, `indic_instruct_oasst1_hi`, `indic_instruct_dolly_hi`). Acquiring additional native Hindi instruction corpora remains valuable in a future data cycle.
2. **Capacity ceiling (`13.82M` parameters, `context_length=256`, `vocab_size=8000`)**: Pipeline remediation removed the systemic tokenization bugs (`P0/P1`), corrupt UTF-8 decoding failures (`P2`), short-stub EOS distortion (`P3`), and noisy/leaking dataset artifacts (`P4/P5`). Future Phase 38 evaluation should expect clear improvements in formatting consistency, multi-turn prefix fidelity, and clean Indic script generation, while keeping realistic expectations for closed-book trivia and multi-hop arithmetic reasoning at `13.82M` scale.
3. **Always guard benchmarks during training selection**: Keep `Phase 26`, `Phase 27`, `Phase 30`, `Phase 35` (`160`), and `C:\orbit_runs\sft_v2_2\processed\test.jsonl` untouched until after final checkpoint selection.
