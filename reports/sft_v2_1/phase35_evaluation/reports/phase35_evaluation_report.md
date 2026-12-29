# PHASE 35 — INDEPENDENT MULTILINGUAL SFT v2.1 EVALUATION REPORT

**Project:** ORBIT-LLM v0.1 (`13,817,856` parameters, decoder-only Transformer, `vocab_size = 8,000`, `ctx = 256`)  
**Evaluation Scope:** Strictly evaluation-only comparison across Original Pretrained v0.2 (`best`), Phase 29 SFT v1 (`best`), and Phase 34 SFT v2.1 (`best`). Zero training, zero optimizer updates, zero checkpoint/tokenizer/dataset modifications, and clean repository verified (`git status --short == ""`).  
**Evaluation Verdict:** **`CONDITIONAL PASS`** — Phase 34 SFT v2.1 delivers clear structural, formatting, stopping-calibration, and linguistic-cleanliness improvements over SFT v1 (eliminating Tamil quiz/Tirukkural boilerplate, halving Q&A premature EOS cutoffs, mitigating Hindi `"द "`/`"दिल्ली"` prefix priors, and lowering latency), **but** fails to achieve meaningful semantic task accuracy (`0/160` unambiguous `correct` answers and `2/160` `partial_or_ambiguous` on the independent 160-prompt benchmark), introduces minor new dataset-derived template artifacts (`"శీర్షిక:"` in Telugu, cross-lingual `"Final answer:"` mimicry, and 1 cross-script character intrusion), shows higher `greedy` looping on New-160 prompts, and exhibits shorter early `<|eos|>` cutoffs on incomplete Phase 26 continuations.

---

## 1. Checkpoint & Tokenizer Integrity Audit (Pre- and Post-Evaluation)

All three checkpoints were loaded under `ORBITModel.load_state_dict(..., strict=True)` against [model_config.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/configs/model_config.json) and production tokenizer [tokenizer_production_v1](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/checkpoints/tokenizer_production_v1) (`vocab_size = 8000`, `PAD=0, BOS=1, EOS=2, UNK=3`), with SHA-256 verified both before and after all 1,944 generation runs and held-out loss sweeps ([phase35_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_checkpoint_integrity.json)).

| Model ID | Checkpoint Path | Step | Epoch | Params | Missing / Unexpected Keys | NaNs / Infs | Live SHA-256 (`Pre = Post`) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| `pretrained_v0_2` | [orbit_pretraining_best.pt](file:///C:/orbit_runs/pretraining_v2/orbit_pretraining_best.pt) | 22,314 | 2 | 13,817,856 | `[] / []` | `0 / 0` | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` |
| `sft_v1` | [orbit_instruction_tuning_best.pt](file:///C:/orbit_runs/sft_v1/phase29_training/checkpoints/orbit_instruction_tuning_best.pt) | 2,025 | 2 | 13,817,856 | `[] / []` | `0 / 0` | `e717a1dfcdd677cd2cbb51a831c8b668f8f4937bc8a4826a4661bb9550199153` |
| `sft_v2_1` | [orbit_sft_v2_1_best.pt](file:///C:/orbit_runs/sft_v2_1/phase34_training/checkpoints/orbit_sft_v2_1_best.pt) | 1,458 | 2 | 13,817,856 | `[] / []` | `0 / 0` | `0c05f0c5505bf7af3f82b93e37627debfbe6e30e983a3fe984d6824ad38e0779` |

---

## 2. Held-Out Cross-Entropy on Deduplicated SFT v2.1 Validation & Test Splits

Evaluated over the complete deduplicated, zero-leakage splits (`864` validation examples / `74,594` supervised tokens; `864` test examples / `73,449` supervised tokens) in both FP32 and BF16 ([phase35_validation_loss_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_validation_loss_comparison.json)).

| Model | Val Loss (FP32) | Val PPL (FP32) | Val Loss (BF16) | Test Loss (FP32) | Test PPL (FP32) | Test Loss (BF16) | EN Test PPL | HI Test PPL | TE Test PPL | TA Test PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrained_v0_2` | 3.351641 | 28.5495 | 3.351685 | 3.354763 | 28.6388 | 3.354901 | 32.7849 | 25.1909 | 31.8170 | 25.7559 |
| `sft_v1` | 2.966661 | 19.4269 | 2.966711 | **2.969963** | **19.4912** | **2.970091** | **21.6344** | **17.0036** | 21.6878 | **18.2124** |
| `sft_v2_1` | **2.961425** | **19.3255** | **2.961418** | 2.973356 | 19.5574 | 2.973419 | 22.5108 | 17.9491 | **19.9815** | 18.2727 |

> [!NOTE]
> Both SFT models reduce held-out cross-entropy substantially relative to `pretrained_v0_2` (`-0.3902` val / `-0.3814` test nats for `sft_v2_1`). On this zero-leakage v2.1 distribution, `sft_v2_1` leads marginally on validation loss (`2.9614` vs `2.9667`), driven mainly by Telugu (`3.1575 -> 3.0378` val; `3.0767 -> 2.9948` test), while `sft_v1` holds a tiny overall test-loss edge (`2.9700` vs `2.9734`) due to EN (`21.63` vs `22.51` PPL) and HI (`17.00` vs `17.95` PPL). Raw losses must not be compared directly with Phase 29's `sft_v1/processed_v2` numbers (`val=2.8926`, `test=2.8476`) because SFT v2.1 removed duplicated/template-concentrated examples.

---

## 3. Historical Benchmarks (Locked Phase 27 & Phase 26) & Comparison with Phase 30

All three checkpoints were evaluated under identical `controlled_preferred` settings (`T=0.8, top_k=40, top_p=0.9, rep_pen=1.15, no_repeat_ngram=3, seed=42, max_tokens=96`) and `greedy` (`T=1.0, top_k=0, top_p=1.0, rep_pen=1.0, ngram=0`). Phase 30 previously reported `controlled_preferred` and `balanced_unpenalized` ([phase30_generation_metrics.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_generation_metrics.json)); full historical tables are stored in [phase35_historical_benchmark_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_historical_benchmark_comparison.json).

### 3.1 Phase 27 Locked Benchmark (`48` prompts, `12`/lang) — `controlled_preferred`

| Source / Run | Model | EOS% | Premature EOS (<8) | Short (<12 tok) | Mean Tok | Loop% | Distinct-1 | Script >=95% | Lang Cons% | Auto Exact Hits (`32`) | Manual (`Correct / Partial`) | Mean Lat (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Phase 30 Reported | `pretrained_v0_2` | 0.00% | — | — | 96.00 | 0.00% | 0.7650 | 79.17% | 70.83% | 2 / 32 (6.25%) | — | 1.7652 |
| Phase 30 Reported | `sft_v1` | 87.50% | — | — | 54.65 | 0.00% | 0.8586 | 100.00% | 100.00% | 3 / 32 (9.38%) | — | 1.1775 |
| Phase 35 Fresh | `pretrained_v0_2` | 0.00% | 0.00% | 0.00% | 96.00 | 0.00% | 0.7650 | 79.17% | 70.83% | 2 / 32 (6.25%) | `0 / 0` | 2.2685 |
| Phase 35 Fresh | `sft_v1` | **87.50%** | 8.33% | 12.50% | 54.65 | 0.00% | **0.8586** | **100.00%** | **100.00%** | 3 / 32 (9.38%) | `0 / 0` | 1.4418 |
| Phase 35 Fresh | `sft_v2_1` | 83.33% | **2.08%** | **2.08%** | 49.46 | 0.00% | 0.8520 | **100.00%** | **100.00%** | **4 / 32 (12.50%)** | `0 / 2` | **1.1752** |

- **Phase 30 Reproducibility:** Phase 35 reproduced `pretrained_v0_2` and `sft_v1` output text metrics bit-for-bit (`mean_tok=96.00/54.65`, `d1=0.7650/0.8586`, `EOS=0.0%/87.5%`, `auto_hits=2/32` and `3/32`), differing only in wall-clock runtime load (`latency`).
- **Key Phase 27 v2.1 Gains:** Short responses (`<12` tokens) dropped from `6/48` (`12.50%`, including `3` TE + `2` TA + `1` HI) down to `1/48` (`2.08%`, `0` in HI/TE/TA), `premature_eos` dropped `8.33% -> 2.08%`, Hindi `"द "` start vanished (`1/12 -> 0/12`), Hindi `"दिल्ली"` starts fell (`8/12 -> 6/12`), Tamil `"விடை:"` and Tirukkural filler fell (`1/12 -> 0/12`), and `sft_en_qa_2` retrieved `"carbon dioxide"` (`partial_or_ambiguous`).

### 3.2 Phase 26 Continuation Benchmark (`80` prompts, `20`/lang) — Fresh Runs

| Config | Model | EOS% | Premature EOS% | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Script >=95% | Lang Cons% | Rep Chars | Mean Lat (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `controlled_preferred` | `pretrained_v0_2` | 0.00% | 0.00% | 0.00% | 96.00 | 0.00% | 0.8104 | 100.00% | 98.75% | 2 | 2.1723 |
| `controlled_preferred` | `sft_v1` | 75.00% | **12.50%** | **15.00%** | 52.60 | 0.00% | 0.8645 | **100.00%** | **100.00%** | **0** | 1.2090 |
| `controlled_preferred` | `sft_v2_1` | **86.25%** | 21.25% | 25.00% | 42.46 | 0.00% | **0.8989** | **100.00%** | **100.00%** | **0** | **1.0651** |
| `greedy` | `pretrained_v0_2` | 0.00% | 0.00% | 0.00% | 96.00 | 100.00% | 0.1307 | **100.00%** | **100.00%** | **0** | 1.8656 |
| `greedy` | `sft_v1` | 41.25% | **23.75%** | **37.50%** | 60.27 | 60.00% | 0.4671 | **100.00%** | **100.00%** | 1 | 1.3190 |
| `greedy` | `sft_v2_1` | **55.00%** | 30.00% | 46.25% | 48.80 | **47.50%** | **0.5742** | **100.00%** | **100.00%** | **0** | **1.0092** |

- **Critical Contrast on Continuation Prompts:** While `sft_v2_1` reduced greedy looping on Phase 26 open continuations (`60.00% -> 47.50%`) and raised Distinct-1 (`0.8645 -> 0.8989` controlled; `0.4671 -> 0.5742` greedy), its stronger `A: ...<|eos|>` conditioning triggered more premature `<8`-token (`12.50% -> 21.25%`) and `<12`-token (`15.00% -> 25.00%`; TA `40.0% -> 55.0%`) terminations when continuation prompts ended mid-clause rather than asking a direct question.

---

## 4. New Independent 160-Prompt Evaluation Suite & Zero-Leakage Audit

We authored [phase35_new_benchmark_160.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/benchmarks/phase35_new_benchmark_160.json) (`169,415` bytes, SHA-256 `af051dd5a47ac889ce50317f3f54b715e94853641a0afe33a02f40bad51b13ff`, max prompt `98` tokens within `ctx=256`), locked prior to running any inference ([phase35_new_benchmark_manifest.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_new_benchmark_manifest.json)):
- **Structure (`40`/lang × `4` languages, non-translated originals):** `8 factual_qa`, `8 instruction_following`, `8 arithmetic_comparison`, `8 contextual_reasoning`, `4 short_conversational`, `4 multi_turn_dialogue` (`116` verifiable closed-answer items; `44` rubric/signal-guided items).
- **Zero-Leakage Audit (`41,420` records scanned across `sft_v2_1`, `sft_v1/processed_v2`, Phase 27, and Phase 26):** `0` exact matches, `0` 6-word span overlaps, `0` corpus Jaccard `>= 0.55`, `0` historical Jaccard `>= 0.45` (`zero_leakage_verified = true`).

### 4.1 Overall & Per-Language Results (`controlled_preferred`, `seeds 1000..1159`)

| Model | Scope (`n`) | EOS% | Premature (<8) | Short (<12) | Complete% | Mean Tok | Distinct-1 | Distinct-2 | Script >=95% | Lang Cons% | Auto Hits | Manual (`C / P`) | Lat (s) | Tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `pretrained_v0_2` | **ALL (`160`)** | 1.88% | 0.00% | 0.00% | 1.88% | 95.33 | 0.7893 | 0.9511 | 88.75% | 86.25% | 16 / 116 (13.79%) | `0 / 0` | 2.2603 | 42.53 |
| `sft_v1` | **ALL (`160`)** | 83.75% | 5.00% | 11.25% | 78.75% | 51.72 | 0.8659 | 0.9654 | **100.00%** | **100.00%** | 21 / 116 (18.10%) | `0 / 2` | 1.3900 | 37.96 |
| `sft_v2_1` | **ALL (`160`)** | **86.88%** | **1.88%** | **5.00%** | **85.00%** | 48.33 | **0.8753** | **0.9700** | 99.38% | 98.75% | 18 / 116 (15.52%) | `0 / 2` | **1.1021** | **44.21** |
| `sft_v1` | `en` (`40`) | **85.00%** | 2.50% | 7.50% | **82.50%** | 59.52 | **0.7968** | **0.9452** | 100.00% | 100.00% | 6 / 29 | `0 / 1` | 1.5245 | 40.90 |
| `sft_v2_1` | `en` (`40`) | 77.50% | 2.50% | **2.50%** | 75.00% | 58.70 | 0.7730 | 0.9421 | 100.00% | 100.00% | 7 / 29 | `0 / 0` | **1.3899** | **42.17** |
| `sft_v1` | `hi` (`40`) | 77.50% | 2.50% | 10.00% | 75.00% | 52.62 | 0.8860 | 0.9718 | 100.00% | **100.00%** | 2 / 29 | `0 / 0` | 1.3847 | 38.59 |
| `sft_v2_1` | `hi` (`40`) | **87.50%** | 2.50% | **7.50%** | **85.00%** | 45.70 | **0.9050** | **0.9811** | 100.00% | 97.50% | 4 / 29 | `0 / 1` | **1.0250** | **44.84** |
| `sft_v1` | `te` (`40`) | 87.50% | 7.50% | 15.00% | 80.00% | 47.95 | 0.8786 | 0.9690 | **100.00%** | **100.00%** | 7 / 29 | `0 / 1` | 1.3429 | 36.45 |
| `sft_v2_1` | `te` (`40`) | **97.50%** | **0.00%** | **7.50%** | **97.50%** | 41.52 | **0.9141** | **0.9801** | 97.50% | 97.50% | 4 / 29 | `0 / 0` | **0.8972** | **46.55** |
| `sft_v1` | `ta` (`40`) | 85.00% | 7.50% | 12.50% | 77.50% | 46.77 | 0.9022 | 0.9755 | 100.00% | 100.00% | 6 / 29 | `0 / 0` | 1.3078 | 35.93 |
| `sft_v2_1` | `ta` (`40`) | 85.00% | **2.50%** | **2.50%** | **82.50%** | 47.40 | **0.9091** | **0.9769** | 100.00% | 100.00% | 3 / 29 | `0 / 1` | **1.0965** | **43.29** |

Zero replacement characters (`U+FFFD = 0`) and zero special-token leaks (`0`) occurred across all 480 New-160 `controlled_preferred` outputs for every checkpoint ([phase35_per_language_metrics.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_per_language_metrics.json)).

---

## 5. Manual Semantic Grading vs. Automatic String Matching

> [!IMPORTANT]
> **Raw substring matching (`auto_exact_answer_hits`) cannot be used as semantic accuracy on ORBIT-LLM.** Line-by-line inspection of all outputs in [manual_review_en.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/logs/manual_review_en.md), [manual_review_hi.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/logs/manual_review_hi.md), [manual_review_te.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/logs/manual_review_te.md), [manual_review_ta.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/logs/manual_review_ta.md), and [manual_review_p27.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/logs/manual_review_p27.md) reveals that `pretrained_v0_2` (`16/116`), `sft_v1` (`21/116`), and `sft_v2_1` (`18/116`) automatic hits are overwhelmingly substring collisions and copied prompt fragments ([phase35_task_accuracy.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_task_accuracy.json)).

### 5.1 New-160 Task Accuracy by Category (`controlled_preferred`)

| Category (`n`) | `pretrained_v0_2` Auto / Manual (`C/P`) | `sft_v1` Auto / Manual (`C/P`) | `sft_v2_1` Auto / Manual (`C/P`) | Observed Behaviour |
| :--- | :---: | :---: | :---: | :--- |
| `factual_qa` (`32`) | `2/32` · `0 / 0` | `1/32` · `0 / 0` | `3/32` · `0 / 0` | Auto hits are false substrings (`"4"` in `"$1.4"`, `"400"`; `"తేనె"` inside prompt noun `"తేనెటీగలు"`). |
| `instruction_following` (`32`) | `0/4` (`5/28` sig) · `0 / 0` | `0/4` (`3/28` sig) · `0 / 0` | `0/4` (`6/28` sig) · **`0 / 1`** | `sft_v2_1` `p35_hi_inst_2` produces 1 valid grammatical Hindi cycling rule (`partial_or_ambiguous`). |
| `arithmetic_comparison` (`32`) | `2/32` · `0 / 0` | `3/32` · `0 / 0` | `3/32` · `0 / 0` | `0%` mathematical accuracy; false hits from `"38"` in `"384"`, `"30"` in `"300"`, `"9"` in `"1958"`, random `"42"`. |
| `contextual_reasoning` (`32`) | `11/32` · `0 / 0` | `14/32` · `0 / 0` | `9/32` · `0 / 0` | Auto hits echo prompt words (`"cactus"`, `"Lina"`, `"गेहूँ"`, `"నీరు"`, `"காற்று"`) or `"no"` inside `"know"`/`"not"`. |
| `short_conversational` (`16`) | `—` (`3/16` sig) · `0 / 0` | `—` (`3/16` sig) · `0 / 0` | `—` (`6/16` sig) · `0 / 0` | Signal counts reflect lexical keyword hits without conversational coherence. |
| `multi_turn_dialogue` (`16`) | `1/16` · `0 / 0` | `3/16` · **`0 / 2`** | `3/16` · **`0 / 1`** | No numerical Turn-2 updates solved; `sft_v1` `en_mt_2`/`te_mt_2` & `sft_v2_1` `ta_mt_4` achieve partial Turn-1 carryover. |
| **Total (`160`)** | **`16/116` · `0 / 0` (`0.0%`)** | **`21/116` · `0 / 2` (`0.0% / 1.25%`)** | **`18/116` · `0 / 2` (`0.0% / 1.25%`)** | SFT masters `U:/A:` turn register (`83.75–86.88%` EOS), not semantic reasoning/QA. |

---

## 6. Decoding Diagnostics: `controlled_preferred` vs. `greedy` vs. Multi-Seed Sweep

Metrics across `controlled_preferred`, unpenalized `greedy`, and `multiseed24` (`24` `_1` items × seeds `7, 123, 999`) are consolidated in [phase35_generation_diagnostics.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_generation_diagnostics.json).

### 6.1 Controlled vs. Greedy Comparison (New-160 & Phase 27)

| Benchmark | Config | Model | EOS% | Short (<12%) | Mean Tok | Loop% | Distinct-1 | Auto Hits | Manual (`C / P`) | Lat (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| New-160 (`160`) | `controlled_preferred` | `sft_v1` | 83.75% | 11.25% | 51.72 | **0.00%** | 0.8659 | 21 / 116 | `0 / 2` | 1.3900 |
| New-160 (`160`) | `controlled_preferred` | `sft_v2_1` | **86.88%** | **5.00%** | 48.33 | **0.00%** | **0.8753** | 18 / 116 | `0 / 2` | **1.1021** |
| New-160 (`160`) | `greedy` | `pretrained_v0_2` | 0.00% | 0.00% | 96.00 | 100.00% | 0.1104 | 6 / 116 | `0 / 0` | 1.9360 |
| New-160 (`160`) | `greedy` | `sft_v1` | **48.12%** | 10.62% | 60.04 | **57.50%** | **0.5052** | 21 / 116 | `0 / 4` | 1.2464 |
| New-160 (`160`) | `greedy` | `sft_v2_1` | 43.12% | **5.62%** | 63.79 | 66.25% | 0.4483 | 16 / 116 | `0 / 3` | **1.0747** |
| Phase 27 (`48`) | `greedy` | `pretrained_v0_2` | 0.00% | 0.00% | 96.00 | 100.00% | 0.1050 | 1 / 32 | `0 / 0` | 1.9253 |
| Phase 27 (`48`) | `greedy` | `sft_v1` | 29.17% | 10.42% | 72.69 | 75.00% | 0.3551 | 6 / 32 | **`1 / 1`** | 1.3954 |
| Phase 27 (`48`) | `greedy` | `sft_v2_1` | **43.75%** | **6.25%** | 62.56 | **62.50%** | **0.4589** | 5 / 32 | `0 / 0` | **1.2546** |

- **Repetition Suppression Reality:** Under `greedy`, all three models still degenerate heavily (`57.5–100.0%` loops on New-160). Thus `0.00%` looping in `controlled_preferred` relies strictly on inference-time `repetition_penalty=1.15` and `no_repeat_ngram_size=3`. Under `greedy` on New-160, `sft_v2_1` looped slightly more than `sft_v1` (`66.25%` vs `57.50%`), including 3 Telugu runs degenerating into repeated `'‘‘‘‘...'` left-quote tokens (`p35_te_fact_3`, `p35_te_ctx_4`, `p35_te_conv_4`), whereas on Phase 27 (`75.0% -> 62.5%`) and Phase 26 (`60.0% -> 47.5%`) `sft_v2_1` looped less.

### 6.2 Multi-Seed Stability (`multiseed24`: 24 items × seeds `7, 123, 999`, `controlled_preferred`)

| Model | EOS% (`Mean ± SD`) | Premature EOS% (`Mean ± SD`) | Short <12% (`Mean ± SD`) | Tokens (`Mean ± SD`) | Distinct-1 (`Mean ± SD`) | Latency s (`Mean ± SD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pretrained_v0_2` | `0.00 ± 0.00%` | `0.00 ± 0.00%` | `0.00 ± 0.00%` | `96.00 ± 0.00` | `0.7903 ± 0.0140` | `2.2966 ± 0.3234` |
| `sft_v1` | `88.89 ± 8.67%` | `4.17 ± 4.17%` | `20.83 ± 4.17%` | `44.68 ± 5.69` | `0.8818 ± 0.0161` | `0.9654 ± 0.1419` |
| `sft_v2_1` | **`90.28 ± 4.81%`** | **`1.39 ± 2.41%`** | **`8.33 ± 4.17%`** | `41.31 ± 8.59` | **`0.8888 ± 0.0186`** | **`0.9493 ± 0.2172`** |

SFT v2.1 cuts cross-seed variance on EOS termination almost in half (`SD 8.67% -> 4.81%`) and consistently keeps ultra-short cutoffs (`<12` tok) below half of `sft_v1` across independent seeds (`8.33%` vs `20.83%`).

---

## 7. Multi-Turn Context Retention (`16` New-160 + `8` Phase 27 Dialogues)

Full dialogue-by-dialogue evaluation is stored in [phase35_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_multiturn_analysis.json).

- **New-160 (`16` two-turn dialogues, `4`/lang):**
  - Under `controlled_preferred`, zero models solved any Turn-2 arithmetic state update (`EN 23+5=28`, `HI 120+45=165`, `HI 5:00-25m=4:35`, `TE 30-6=24`, `TA 25-7=18`). Partial context carryover occurred on `0/16` (`pretrained_v0_2`), `2/16` (`sft_v1`: `p35_en_mt_2` retaining Nina/painting/palette, `p35_te_mt_2` verbatim Turn-1 `వయోలిన్`), and `1/16` (`sft_v2_1`: `p35_ta_mt_4` tying added water to Turn-1 bacteria growth `"தண்ணீர் கலந்தால் பாக்டீரியாக்கள் வளர முடியும்"`).
  - Under `greedy`, `sft_v1` achieved `2/16` partial verbatim extracts (`p35_en_mt_3` `"Please walk to track 5."`, `p35_te_mt_2`) and `sft_v2_1` achieved `2/16` (`p35_te_mt_2`, `p35_ta_mt_4` `"பாக்டீரியாக்கள், தேனில் ஈரப்பதம்..."`; `p35_en_mt_3` looped `"Please walk to track 5."` to 96 tokens).
- **Phase 27 (`8` continuations):** `sft_v1` `greedy` produced the only crisp single-entity Turn-2 answer across the entire evaluation (`sft_te_conv_1` -> `"గోదావరి"`, 5 tokens); `sft_v2_1` `controlled_preferred` fixed `sft_ta_conv_1` Tamil verb grammar (`"பாயும் தாமதம் ஆகும்"` -> `"பாய்கிறது"`), though echoing both Turn-1 rivers.

---

## 8. Failure Analysis, Language Findings, and Root-Cause Provenance

Quantitative root-cause diagnostics linking inference artifacts directly to training corpora and step-0 token probabilities are recorded in [phase35_failure_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_failure_analysis.json) and verbatim examples in [phase35_qualitative_samples.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_qualitative_samples.md).

1. **Hindi Opening Bias (`"द "` and `"दिल्ली"`):**  
   - Phase 27 (`seed=42`, 12 HI prompts): `sft_v1` opened `8/12` with `"दिल्ली..."` + `1/12` with `"द..."`; `sft_v2_1` reduced this to `6/12` `"दिल्ली..."` and `0/12` `"द..."`. On varied-seed New-160 (`40` HI) and MultiSeed-24 (`18` HI runs), **both** SFT models produced `0` `"दिल्ली"` prefixes.  
   - *Logit mechanism verified:* Token `id=453` (`"द"`, start of `"दिल्ली"`) had step-0 probability `0.0175` (rank #17 on `sft_hi_inst_1`) and `0.0378` (rank #5 on `p35_hi_inst_1`) in `sft_v1`, dropping ~30–34% in `sft_v2_1` to `0.0122` (rank #21) and `0.0248` (rank #7). Seed `42`'s first uniform draw `u = 0.8823` repeatedly hit the nucleus tail around rank ~17–21 on Phase 27 Wikipedia-style prompts, proving the prior was attenuated but remains encoded from `pretrained_v0_2`.
2. **Tamil Improvement (Major Success of v2.1 Curation):**  
   - `sft_v1`'s `processed_v2/train.jsonl` contained `2,809` Tamil `"விடை"`/`"பதில்"` prefixes and `535` memorized Tirukkural grammar strings (`வரதராசனார்` / `என்னும் குற`). That caused `19/40` (`controlled_preferred`) and `30/40` (`greedy`) `"விடை:"`/`"பதில்:"` leaks plus `5/40` Tirukkural recitations on New-160.  
   - `sft_v2_1/processed/train.jsonl` reduced these to `127` and `110`, completely eliminating both artifacts at inference (`0/40` across controlled and greedy New-160, `0/12` Phase 27) while shrinking Q&A `<12`-token Tamil cutoffs from `12.5% -> 2.5%`.
3. **New SFT v2.1 Dataset Artifacts (Regressions to Fix Next Cycle):**  
   - *Telugu `"శీర్షిక:"` (`Title:`) prefix leak:* `sft_v2_1` emitted `"శీర్షిక:"` at the start of `5/40` (`controlled_preferred`) and `6/40` (`greedy`) Telugu New-160 outputs (plus `3` greedy `'‘‘‘‘'` loops), tracing directly to `286` `aya_coll_telugu_jokes_te` training responses containing `"శీర్షిక"` (vs only `2` in `sft_v1`).  
   - *English `"Final answer:"` CoT mimicry & cross-lingual leak:* Adding `164` `gsm8k_en` examples (`0` in `sft_v1`) taught `13.82M` to emit `"Final answer: <wrong_num>"` (`4/48` Phase 27, `5/160` New-160) including leaking English `"Final answer: 75"` into Telugu `p35_te_arith_5`.  
   - *Cross-script intrusion:* `sft_v2_1` produced 1 intra-word Telugu-in-Hindi contamination (`p35_hi_fact_6`: `"गौरतామి"`), nudging New-160 `lang_consistent_pct` from `100.0% -> 98.75%`.

---

## 9. Protected Asset Verification Summary

Post-evaluation integrity audit ([phase35_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_protected_asset_verification.json)):
- **Immutable Baseline Files (`347` files including tokenizer, configs, datasets, historical reports):** `0` missing, `0` SHA-256 or byte mismatches (`before == after`).
- **Locked Benchmark (`phase35_new_benchmark_160.json`):** SHA-256 verified untouched (`af051dd5a47ac889ce50317f3f54b715e94853641a0afe33a02f40bad51b13ff`).
- **Model Checkpoints (`3/3`):** Verified intact (`13,817,856` params, `vocab=8000`, `0` NaN/Inf).
- **ORBIT-LLM Git Working Tree:** Clean (`git status --short` returned empty string).

---

## 10. Final Verdict & Concrete Next Recommendations

**Verdict: `CONDITIONAL PASS`**

- **Why Conditional (Not Unconditional PASS):** While Phase 34 SFT v2.1 materially improved formatting cleanliness in Tamil (`-100%` quiz/Tirukkural boilerplate), Q&A response completeness (`78.75% -> 85.00%` on New-160), short `<12`-token cutoff reduction (`11.25% -> 5.00%` New-160; `12.50% -> 2.08%` Phase 27), latency (`1.390s -> 1.102s`), and validation perplexity (`19.43 -> 19.33`), **neither** SFT v1 nor SFT v2.1 yet crosses the threshold into reliable semantic instruction following, arithmetic (`0/32`), closed-book QA (`0/32`), contextual logic (`0/32`), or multi-turn computation (`0/16`) at `13.82M` parameters and `ctx=256`. Furthermore, runtime repetition penalties remain mandatory (`66.25%` greedy loops without them).
- **Recommended Pre-Phase-36 Actions (Do Not Execute Until Approved):**
  1. **Clean two newly exposed v2.1 training templates before any further SFT:** strip `"శీర్షిక:"` headers from `aya_coll_telugu_jokes_te` and remove/strip English `"Final answer:"` CoT suffixes (or drop multi-step GSM8K examples that exceed `13.82M` compute capacity and leak across scripts).
  2. **Add an `<|eos|>` continuation boundary guard / mix:** include partial-sentence continuation negatives or adjust continuation prompts so Stage-2/3 SFT does not over-terminate incomplete passages like Phase 26 (`25.0% <12` tok).
  3. **Upgrade automated benchmark scorers:** enforce Unicode script-aware word boundaries (`(?<![\w\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F])`) so `"4"` no longer matches `"400"` or `"తేనె"` matches `"తేనెటీగలు"`, and reserve semantic claims for manual/verified checks.
  4. **Evaluate capacity scaling next:** at `13.82M` parameters, data curation alone cannot unlock multi-step reasoning or arithmetic; meaningful semantic gains beyond assistant formatting require scaling model depth/width and extended pretraining alongside cleaned SFT data.

---

## Appendix — Phase 35 Artifact Index

- [phase35_evaluation_report.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_evaluation_report.md)
- [phase35_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_checkpoint_integrity.json)
- [phase35_validation_loss_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_validation_loss_comparison.json)
- [phase35_historical_benchmark_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_historical_benchmark_comparison.json)
- [phase35_new_benchmark_manifest.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_new_benchmark_manifest.json)
- [phase35_per_language_metrics.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_per_language_metrics.json)
- [phase35_task_accuracy.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_task_accuracy.json)
- [phase35_generation_diagnostics.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_generation_diagnostics.json)
- [phase35_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_multiturn_analysis.json)
- [phase35_qualitative_samples.md](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_qualitative_samples.md)
- [phase35_failure_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_failure_analysis.json)
- [phase35_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase35_evaluation/reports/phase35_protected_asset_verification.json)
