# PHASE 39 — INDEPENDENT MULTILINGUAL MODEL EVALUATION REPORT

**Project:** ORBIT-LLM v0.1 (`13,817,856` parameters, decoder-only Transformer, `vocab_size = 8,000`, `ctx = 256`)  
**Evaluation Scope:** Strictly evaluation-only comparison across Original Pretrained v0.2 (`best`), Phase 29 SFT v1 (`best`), Phase 34 SFT v2.1 (`best`), and Phase 38 SFT v2.2 (`best`). Zero training, zero optimizer updates, zero checkpoint/tokenizer/dataset/benchmark modifications, and clean repository verified (`git status --short == ""` at commit `cc54c9a18caf59f7fad3cbe932c06b3decd105a8`).  
**Evaluation Format & Decoding:** All chat evaluations use the corrected Phase 37 canonical turn serializer ([orbit/inference/engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py) / `COMPACT_ROLE_FORMAT`) under the locked `C5` preset (`strategy="top_p", temperature=0.8, top_k=40, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=3, protect_utf8_bytes=True, ngram_soft_guard_threshold=0.95, max_tokens=96`), plus a full 160-prompt unpenalized `greedy` diagnostic.  
**Final Verdict:** **`CONDITIONAL PASS`** — Phase 38 **SFT v2.2** outperforms **SFT v2.1** across held-out validation and unseen test perplexity in every language (`-6.87%` test PPL overall), lifts canonical `<|eos|>` termination to `94.4%` (`Phase 39`) and `96.9%` (`Phase 35`), completely eliminates legacy template artifacts (`0` `"Final answer:"`, `0` `"శీర్షిక:"`, `0` `"விடை:"`, `0` `"द "` across all runs), lowers unpenalized `greedy` looping (`65.0% -> 52.5%`), and edges ahead in C5 manual partial hits (`4/160` vs `0/160` under canonical inference). However, it **remains conditional** because semantic task accuracy stays at **`0/160` strict correctness under C5** (`0%` factual QA, `0%` arithmetic, `0%` deductive logic, `0%` multi-turn state tracking), while SFT v2.2 introduces two new regressions: heightened `<8`-token premature EOS cutoffs on raw open continuations ([Phase 26](file:///C:/orbit_runs/pretraining_v2/reports/phase26/evaluation_config.json): `18.8% -> 23.8%`, Tamil `<12` tok `60.0%`), a synthetic `"Subtracting..."` / `"తీసివేస్తే"` / `"கழித்தால்"` response-opening prior (`19/368` C5 chat outputs), and `1` cross-script leak (`p35_ta_arith_1`).

---

## 1. Checkpoint & Protected Asset Integrity Audit (Pre- and Post-Evaluation)

All five preserved checkpoints passed strict loading (`ORBITModel.load_state_dict(..., strict=True)`, `missing_keys = []`, `unexpected_keys = []`, `parameter_count = 13,817,856`, `vocab_size = 8,000`, `0` NaNs / Infs) and identical SHA-256 verification before and after all `2,432` generation runs and validation/test sweeps ([phase39_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_checkpoint_integrity.json)):

| Checkpoint ID | Path | Step | Epoch | Stage | Live SHA-256 (`Pre == Post == Expected`) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `pretrained_v0_2_best` | [orbit_pretraining_best.pt](file:///C:/orbit_runs/pretraining_v2/orbit_pretraining_best.pt) | 22,314 | 2 | `pretraining` | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` |
| `sft_v1_best` | [orbit_instruction_tuning_best.pt](file:///C:/orbit_runs/sft_v1/phase29_training/checkpoints/orbit_instruction_tuning_best.pt) | 2,025 | 2 | `instruction_tuning` | `e717a1dfcdd677cd2cbb51a831c8b668f8f4937bc8a4826a4661bb9550199153` |
| `sft_v2_1_best` | [orbit_sft_v2_1_best.pt](file:///C:/orbit_runs/sft_v2_1/phase34_training/checkpoints/orbit_sft_v2_1_best.pt) | 1,458 | 2 | `instruction_tuning` | `0c05f0c5505bf7af3f82b93e37627debfbe6e30e983a3fe984d6824ad38e0779` |
| `sft_v2_2_best` | [orbit_instruction_tuning_best.pt](file:///C:/orbit_runs/sft_v2_2/phase38_training/checkpoints/orbit_instruction_tuning_best.pt) | 1,350 | 2 | `instruction_tuning` | `42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b` |
| `sft_v2_2_latest` | [orbit_instruction_tuning_latest.pt](file:///C:/orbit_runs/sft_v2_2/phase38_training/checkpoints/orbit_instruction_tuning_latest.pt) | 1,350 | 2 | `instruction_tuning` | `7a4a39bee8219ecf9fdfaecebbf6005a9ba7db3f7ec976e1e1ba479ef2dc3e98` |

Post-evaluation protected-asset audit ([phase39_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_protected_asset_verification.json)): **`563 / 563`** baseline and dataset files verified byte-for-byte unchanged (`missing = 0`, `mismatches = 0`), git repository untouched (`cc54c9a18caf59f7fad3cbe932c06b3decd105a8`, `git_status_clean = true`), and RTX 3050 CUDA peak allocation remained at `451.81–452.09 MB` across all models.

---

## 2. Held-Out Validation & Unseen Test Cross-Entropy (`SFT v2.2` Splits)

Evaluated cleanly with `model.eval()` and `torch.no_grad()` over the full `SFT v2.2` held-out validation split (`800` examples, `70,603` supervised tokens) and previously untouched held-out test split (`800` examples, `66,891` supervised tokens) under canonical `COMPACT_ROLE_FORMAT` ([phase39_validation_loss_comparison.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_validation_loss_comparison.json)):

| Model | Val Loss (FP32) | Val PPL (FP32) | Test Loss (FP32) | Test PPL (FP32) | Test Loss (BF16) | EN Test PPL | HI Test PPL | TE Test PPL | TA Test PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrained_v0_2_best` | 3.294123 | 26.9538 | 3.278665 | 26.5403 | 3.278764 | 30.44 | 24.10 | 24.74 | 27.50 |
| `sft_v1_best` | 3.038883 | 20.8819 | 2.993741 | 19.9602 | 2.993818 | 23.26 | 17.54 | 17.90 | 22.00 |
| `sft_v2_1_best` | 3.004489 | 20.1759 | 2.976144 | 19.6120 | 2.976061 | 23.12 | 18.01 | 17.88 | 19.96 |
| **`sft_v2_2_best`** | **2.943722** | **18.9864** | **2.904991** | **18.2651** | **2.905062** | **22.24** | **16.64** | **16.36** | **18.45** |

- **`SFT v2.2` improves every language simultaneously:** Relative to `sft_v2_1_best`, `sft_v2_2_best` reduces unseen test cross-entropy by `-0.071153` nats (`-6.87%` PPL; EN `-3.81%`, HI `-7.61%`, TE `-8.50%`, TA `-7.57%`) and relative to `pretrained_v0_2_best` by `-0.373674` nats (`-31.18%` PPL). Zero FP32/BF16 divergence occurred (`|FP32 - BF16| <= 0.0001`).

---

## 3. Historical Benchmarks Under Unified Canonical Inference & `C5`

All four checkpoints were re-evaluated freshly under identical canonical `COMPACT_ROLE_FORMAT` (`encode_inference_turns` on Phase 27 & Phase 35; raw prompt continuation via `generate_with_metrics` on Phase 26) using `C5` ([phase39_historical_benchmark_comparison.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_historical_benchmark_comparison.json)).

### 3.1 Phase 26 Continuation (`80` prompts, `20`/lang) — Critical Over-EOS Regression

| Model | EOS% | Premature EOS (<8%) | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Lang Cons% | Rep Chars | Mean Lat (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrained_v0_2_best` | 0.00% | **0.00%** | **0.00%** | 96.00 | 0.00% | 0.8915 | 98.75% (`ctm=1`) | 1 | 1.829 |
| `sft_v1_best` | 75.00% | 12.50% | 13.75% | 52.70 | 0.00% | 0.9341 | **100.00%** | **0** | 0.997 |
| `sft_v2_1_best` | 86.25% | 18.75% | 23.75% | 42.64 | 2.50% | 0.9377 | **100.00%** | **0** | 0.835 |
| `sft_v2_2_best` | **95.00%** | 23.75% | 28.75% | 29.70 | **0.00%** | **0.9474** | **100.00%** | **0** | **0.584** |

- **Per-language breakdown reveals an open-continuation trade-off:** Under `sft_v2_2_best`, Tamil `<12`-token outputs climb to **`60.0%`** (`50.0%` `<8` tok, mean `15.35` tok; e.g., `ta_desc_2` terminates after 4 tokens `' ஏற்படும்.'`), Telugu reaches `25.0%` (`23.30` tok), Hindi `20.0%` (`31.70` tok), and English `10.0%` (`48.45` tok). Because `14,400 / 14,400` SFT v2.2 training examples end with supervised `<|eos|>`, raw mid-clause continuations now terminate abruptly as soon as a short predicate completes.

### 3.2 Phase 27 Locked SFT Benchmark (`48` prompts, `12`/lang, Canonical `C5`)

| Model | EOS% | Premature (<8%) | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Lang Cons% | Legacy Artifacts | `Synthetic Arith` Bleed | Manual (`S / P`) | Mean Lat (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `pretrained_v0_2_best` | 0.00% | 0.00% | 0.00% | 96.00 | 0.00% | 0.8971 | 93.75% (`ctm=3`) | 0 (`spc=2`) | 0 | `0 / 0` | 2.098 |
| `sft_v1_best` | **91.67%** | 10.42% | 10.42% | 50.21 | 0.00% | 0.9297 | **100.00%** | **0** | 0 | **`0 / 1`** (`en_qa_2`) | 0.937 |
| `sft_v2_1_best` | **91.67%** | 4.17% | **4.17%** | 40.56 | 0.00% | 0.9171 | 95.83% | **0** | 0 | `0 / 0` | **0.814** |
| `sft_v2_2_best` | 87.50% | **2.08%** | **4.17%** | 43.73 | 0.00% | **0.9401** | 95.83% | **0** | **4** (`8.3%`) | `0 / 0` | 0.819 |

- Switching `sft_v1` and `sft_v2_1` onto Phase 37's canonical `"\nA:"` prompt eliminated Hindi `"द "` / `"दिल्ली"` prefix biases across all SFT checkpoints (`0/12`), while `sft_v2_2_best` reduced premature EOS further (`4.17% -> 2.08%`, `100%` HI/TA EOS) but saw Telugu EOS dip (`100.0% -> 66.7%`) and emitted synthetic arithmetic openers on 4 non-arithmetic prompts (`sft_en_inst_1`, `sft_en_multi_1`, `sft_en_conv_1`, `sft_ta_multi_2`).

### 3.3 Phase 35 Benchmark (`160` prompts, Canonical `C5`)

| Model | EOS% | Premature (<8%) | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Lang Cons% | `ctm` / `\ufffd` | Legacy Artifacts | `Synthetic Arith` Bleed | Manual (`S / P`) | Mean Lat (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| `pretrained_v0_2_best` | 0.00% | 0.00% | 0.00% | 96.00 | 0.00% | 0.8946 | 88.12% | `19 / 0` | 0 (`spc=1`) | 0 | `0 / 0` | 1.987 |
| `sft_v1_best` | 86.88% | 5.00% | 9.38% | 48.15 | 0.00% | 0.9462 | **98.12%** | `0 / 0` | 5 (`4 TA, 1 HI`) | 1 (`arith`) | `0 / 2` | 0.909 |
| `sft_v2_1_best` | 90.62% | **0.62%** | **3.75%** | 47.07 | 0.62% | 0.9372 | 96.25% | `0 / 1` | 2 (`1 FA, 1 TA`) | 2 (`arith`) | `0 / 3` | 0.908 |
| `sft_v2_2_best` | **96.88%** | 1.88% | 5.00% | 39.12 | **0.00%** | **0.9537** | 96.88% | `1 / 0` | **0** | **9** (`4` non-arith) | `0 / 3` | **0.743** |

- `sft_v2_2_best` hits `96.88%` EOS (`100%` EN & HI, `95.0%` TE, `92.5%` TA), removes all legacy template failures (`0` vs `5` v1 / `2` v2.1) and eliminates `v2.1`'s `p35_ta_fact_3` `'ஐஐஐ...'\ufffd` failure, while achieving cleaner Telugu responses (`p35_te_conv_1` couplet refrain, `p35_te_mt_2` clean `వయోలిన్`). Conversely, `sft_v2_2_best` regressed on `p35_hi_inst_2` (`v1`/`v2.1` valid cycling tip -> refusal drift) and suffered 1 cross-script intrusion (`p35_ta_arith_1`: `'37 ஐக்్చిమinal traffic'`).

---

## 4. New Independent Phase 39 160-Prompt Benchmark & Zero-Leakage Audit

We authored [phase39_new_benchmark_160.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/benchmarks/phase39_new_benchmark_160.json) (`173,972` bytes, SHA-256 `968baf58a5705b1b1b93dbab2728e22ff91dec5fdeb7b3cfa21b1a60d2b1483d`, `max_canonical_prompt_tokens = 114` leaving `>= 142` tokens inside `ctx = 256`; [phase39_new_benchmark_manifest.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_new_benchmark_manifest.json)):
- **Composition (`40`/lang × `4` languages):** `8 factual_qa`, `8 instruction_following`, `8 arithmetic_comparison`, `8 contextual_reasoning`, `4 short_conversational`, `4 multi_turn_dialogue` (`2–3` turn exchanges tracking numeric updates, overwritten city slots, topic continuation, and item subtraction).
- **Exact Zero-Leakage Audit (`217,640` turn strings across `sft_v1` v1/v2, `sft_v2`, `sft_v2_1`, `sft_v2_2` train/val/test, plus Phase 26, 27, 35):** **`0`** exact matches, **`0`** 6-word spans, **`0`** character-5gram Jaccard `>= 0.45` (`zero_leakage_verified = true`).

### 4.1 Per-Language & Overall Telemetry (`Phase 39`, Canonical `C5`, Seeds `2000..2159`)

| Model | Scope (`n`) | EOS% | Prem (<8) | Short (<12) | Mean Tok | Loop% | Distinct-1 | Distinct-2 | Script >=95% | Lang Cons% | `ctm / \ufffd / spc` | Legacy Art | Manual (`S / P`) | Lat (s) | Tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| `pretrained_v0_2_best` | **ALL (`160`)** | 1.25% | 0.00% | 0.00% | 95.98 | 0.00% | 0.9004 | 0.9899 | 94.38% | 92.50% | `12 / 2 / 4` | 0 | `0 / 0` | 1.956 | 49.2 |
| `sft_v1_best` | **ALL (`160`)** | 80.62% | 5.00% | 6.88% | 50.76 | 0.00% | 0.9304 | 0.9937 | **98.12%** | **97.50%** | `2 / 0 / 0` | 2 (`TA`) | `0 / 2` | 1.009 | 50.8 |
| `sft_v2_1_best` | **ALL (`160`)** | 86.88% | 1.88% | **2.50%** | 51.26 | 0.00% | 0.9263 | 0.9933 | 97.50% | **97.50%** | `0 / 0 / 0` | 2 (`EN FA`) | `0 / 0` | 0.963 | **53.7** |
| **`sft_v2_2_best`** | **ALL (`160`)** | **94.38%** | **1.25%** | 3.75% | **39.39** | **0.00%** | **0.9435** | **0.9959** | 96.88% | 96.88% | **`0 / 0 / 0`** | **0** | **`0 / 4`** | **0.792** | 50.1 |
| `sft_v2_1_best` | `en` (`40`) | 82.50% | 5.00% | 5.00% | 57.77 | 0.00% | 0.8331 | 0.9794 | 97.50% | 97.50% | `0 / 0 / 0` | 2 (`FA`) | `0 / 0` | 1.086 | 54.0 |
| **`sft_v2_2_best`** | `en` (`40`) | **92.50%** | **2.50%** | 5.00% | 41.55 | 0.00% | **0.8740** | **0.9911** | **100.00%** | **100.00%** | `0 / 0 / 0` | **0** | **`0 / 3`** | **0.840** | 49.4 |
| `sft_v2_1_best` | `hi` (`40`) | 85.00% | 0.00% | 2.50% | 51.27 | 0.00% | 0.9201 | 0.9955 | 97.50% | 97.50% | `0 / 0 / 0` | 0 | `0 / 0` | 0.968 | 54.4 |
| **`sft_v2_2_best`** | `hi` (`40`) | **95.00%** | **0.00%** | 2.50% | 39.02 | 0.00% | **0.9354** | **0.9963** | 97.50% | 97.50% | `0 / 0 / 0` | 0 | `0 / 0` | **0.784** | 50.2 |
| `sft_v2_1_best` | `te` (`40`) | 85.00% | 0.00% | **0.00%** | 51.60 | 0.00% | 0.9810 | 0.9990 | **97.50%** | **97.50%** | `0 / 0 / 0` | 0 | `0 / 0` | 0.972 | 53.3 |
| **`sft_v2_2_best`** | `te` (`40`) | **92.50%** | **0.00%** | **0.00%** | 41.65 | 0.00% | **0.9865** | **0.9997** | 95.00% | 95.00% | `0 / 0 / 0` | 0 | **`0 / 1`** | **0.837** | 50.0 |
| `sft_v2_1_best` | `ta` (`40`) | 95.00% | 2.50% | **2.50%** | 44.40 | 0.00% | 0.9712 | 0.9992 | **97.50%** | **97.50%** | `0 / 0 / 0` | 0 | `0 / 0` | 0.825 | 53.2 |
| **`sft_v2_2_best`** | `ta` (`40`) | **97.50%** | 2.50% | 7.50% | 35.35 | 0.00% | **0.9781** | 0.9967 | 95.00% | 95.00% | `0 / 0 / 0` | 0 | `0 / 0` | **0.709** | 50.6 |

*(In numeric-only outputs such as `'8 plus 18?'` or `'492.'`, `total_alpha` can be `0`, accounting for the remaining `2.5–5.0%` below `100%` on `Script >=95%` without foreign-script contamination; `ctm = 0` for both `v2.1` and `v2.2`.)*

---

## 5. Manual Semantic Grading, Multi-Turn State Tracking & Failure Taxonomy

Every output across Phase 39 (`160` items), Phase 27 (`48` items), and Phase 35 (`160` items) was read line-by-line in exported review sheets ([manual_review_p39_en.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p39_en.md), [manual_review_p39_hi.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p39_hi.md), [manual_review_p39_te.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p39_te.md), [manual_review_p39_ta.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p39_ta.md), [manual_review_p27.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p27.md), [manual_review_p35.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_review_p35.md)) and scored without substring heuristics ([phase39_task_accuracy.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_task_accuracy.json), [phase39_failure_taxonomy.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_failure_taxonomy.json)):

### 5.1 Phase 39 Task Category Accuracy (`C5`, `Strict Correct / Partial`)

| Category (`n`) | `pretrained_v0_2_best` | `sft_v1_best` | `sft_v2_1_best` | `sft_v2_2_best` | Observed Semantic & Adherence Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `factual_qa` (`32`) | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | Keyword associations without factual recall (`13.82M` memory floor). |
| `instruction_following` (`32`) | `0 / 0` | `0 / 1` (`1 full`) | `0 / 0` | `0 / 1` (`1 partial`) | Only `p39_en_inst_6` prefix `'Note:'` + water succeeded (`v1` & `v2.2`); formatting counts (`2`, `3`, yes/no) fail. |
| `arithmetic_comparison` (`32`) | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | Random numbers (`27+18 -> "8 plus 18?"`) and leaked synthetic operations. |
| `contextual_reasoning` (`32`) | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 2`** | `v2.2` extracts causal clause `p39_en_ctx_4` (`'Snow blocked...'`) and excludes `సపోటాలు` in `p39_te_ctx_3`. |
| `short_conversational` (`16`) | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 1`** | `v2.2` `p39_en_conv_1` replies `'Sure! Are you trying to understand the world of science?'`; others drift. |
| `multi_turn_dialogue` (`16`) | `0 / 0` | **`0 / 1`** | `0 / 0` | `0 / 0` | `0/16` numeric deltas or slot overwrites tracked cleanly under C5 (`v1` echoed `పుణే` once with noise). |
| **Total (`160`)** | **`0 / 0`** | **`0 / 2` (`1.25%`)** | **`0 / 0`** | **`0 / 4` (`2.50%`)** | Clear structural & cleanliness mastery; semantic reasoning bounded by `13.82M` capacity. |

### 5.2 Greedy Decoding Diagnostic (`Phase 39`, `160` prompts)

Full comparison recorded in [phase39_multiturn_and_greedy_analysis.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_multiturn_and_greedy_analysis.json):

| Model | EOS% | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Trigram Rep | Artifacts | Manual (`S / P`) | Lat (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `pretrained_v0_2_best` | 0.00% | 0.00% | 96.00 | 100.00% | 0.1607 | 0.8234 | 0 | `0 / 0` | 1.697 |
| `sft_v1_best` | 36.88% | 5.00% | 68.96 | 66.25% | 0.4358 | 0.5353 | 1 (`TA`) | **`1 / 0`** (`p39_ta_mt_2`) | 1.113 |
| `sft_v2_1_best` | 37.50% | 5.00% | 67.09 | 65.00% | 0.4411 | 0.5330 | 2 (`TE శీర్షిక + ‘‘‘‘`) | `0 / 1` (`p39_hi_ctx_1` echo) | 1.128 |
| **`sft_v2_2_best`** | **50.00%** | 6.88% | **57.62** | **52.50%** | **0.5335** | **0.4400** | **0** | **`1 / 1`** (`p39_hi_ctx_1` / `_ctx_4`) | **0.935** |

- `sft_v2_2_best` cuts greedy looping dramatically in Hindi (`70.0% -> 35.0%`) and Tamil (`60.0% -> 47.5%`), eliminates `v2.1`'s `'శీర్షిక:'` + `'‘‘‘‘'` degenerate loop (`p39_te_conv_3`), and produces the cleanest strict contextual extraction (`p39_hi_ctx_1`: `' नीला छाता अलमारी में बंद हुआ था।'`, `14` tokens). Nevertheless, `52.5%` greedy degeneration confirms inference-time `C5` controls remain non-optional.

---

## 6. SFT v2.2 vs. SFT v2.1: Genuine Improvements vs. Regressions

1. **Improvements (`SFT v2.2 > SFT v2.1`):**
   - Lower held-out cross-entropy across every language (`Test PPL 19.6120 -> 18.2651`, `-6.87%`).
   - Higher natural EOS completion (`86.9% -> 94.4%` Phase 39; `90.6% -> 96.9%` Phase 35), lower premature Q&A EOS (`1.9% -> 1.2%` Phase 39), crisper responses (`51.3 -> 39.4` tok), and faster response time (`0.963s -> 0.792s`).
   - `100%` elimination of legacy template leaks across all `608` evaluation prompts (`0` `"Final answer:"`, `0` Telugu `"శీర్షిక:"`/`'‘‘‘‘'`, `0` Tamil `"விடை:/பதில்:"`/Tirukkural, `0` Hindi `"द "`/`"दिल्ली"`).
   - Substantial unpenalized greedy improvement (`loop_pct 65.0% -> 52.5%`, `EOS 37.5% -> 50.0%`, `Distinct-1 0.4411 -> 0.5335`).
2. **Regressions & Remaining Deficits (`SFT v2.2` vs `SFT v2.1`):**
   - **Open-ended continuation over-EOS (`Phase 26`):** `<8`-tok premature stops rose `18.8% -> 23.8%` (`<12` tok `23.8% -> 28.8%`, Tamil `60.0%`).
   - **Synthetic arithmetic template prior:** Dense synthetic subtraction examples caused `sft_v2_2_best` to emit `"Subtracting..."` / `"తీసివేస్తే"` / `"கழித்தால்"` openings on `19/368` (`5.16%`) C5 chat prompts across P27+P35+P39 (`11` non-arithmetic items: `4` P27, `4` P35, `3` P39) vs `3/368` (`0.82%`, `0` non-arithmetic) in `sft_v2_1_best`.
   - **Isolated cross-script & item regressions:** `p35_ta_arith_1` emitted `'37 ஐக்్చిమinal traffic'`; `p35_hi_inst_2` regressed from a coherent cycling rule (`v1`/`v2.1`) to refusal drift; Phase 27 Telugu EOS slipped `100.0% -> 66.7%`.
   - **13.82M parameter & `ctx=256` capacity wall:** `0/160` strict C5 correctness confirms `P0–P3` data curation alone cannot synthesize factual recall, arithmetic computation, or multi-turn state tracking at `13.82M` scale.

*(Verbatim side-by-side transcripts supporting every point are recorded in [phase39_qualitative_samples.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_qualitative_samples.md).)*

---

## 7. Artifact Index & Verification Summary

- Final Verification Manifest: [phase39_final_verification.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_final_verification.json)
- Main Evaluation Report: [phase39_evaluation_report.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_evaluation_report.md)
- New Independent 160 Benchmark & Manifest: [phase39_new_benchmark_160.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/benchmarks/phase39_new_benchmark_160.json), [phase39_new_benchmark_manifest.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_new_benchmark_manifest.json)
- Cross-Entropy, Metrics, Accuracy, Taxonomy, & Multi-Turn/Greedy JSONs: [phase39_validation_loss_comparison.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_validation_loss_comparison.json), [phase39_per_language_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_per_language_metrics.json), [phase39_task_accuracy.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_task_accuracy.json), [phase39_failure_taxonomy.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_failure_taxonomy.json), [phase39_historical_benchmark_comparison.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_historical_benchmark_comparison.json), [phase39_multiturn_and_greedy_analysis.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_multiturn_and_greedy_analysis.json), [phase39_qualitative_samples.md](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_qualitative_samples.md)
- Integrity Audits & Manual Logs: [phase39_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_checkpoint_integrity.json), [phase39_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/reports/phase39_protected_asset_verification.json), [manual_judgments_phase39.json](file:///C:/orbit_runs/sft_v2_2/phase39_evaluation/logs/manual_judgments_phase39.json)
