# Phase 30 — Independent Multilingual SFT Evaluation Report

## FINAL VERDICT: **CONDITIONAL PASS**

**Summary Justification**: Phase 29 supervised fine-tuning delivered large, statistically consistent improvements on held-out SFT cross-entropy (`-40.10%` test perplexity across all four languages), natural `<|eos|>` termination (`0.0% -> 87.50%` on the 48 locked Phase 27 prompts; `0.0% -> 75.00%` on the 80 Phase 26 prompts), script consistency (`92.84% -> 100.00%`), language-mixing elimination (`14/48 -> 0/48`), zero UTF-8 replacement errors, and `33%–49%` lower inference latency, without overfitting or protected-asset drift. However, **verifiable factual QA, arithmetic, reasoning, and semantic instruction fulfillment remain weak (`3/32 = 9.38%` exact hits)**, Hindi outputs exhibit a frequent `"दिल्ली"` opening prior (`8/12` Phase 27 Hindi prompts), Tamil/Telugu continuations exhibit some over-short `<|eos|>` cutoffs (`<12` tokens), and unpenalized decoding still loops frequently (`58.75%–70.83%`). These findings justify **CONDITIONAL PASS**.

---

## 1. Protected Assets & Checkpoint Integrity

All **91 protected files** (original pretrained checkpoints, tokenizer, model/generation/SFT configs, `processed/`, `processed_v2/`, Phase 27 locked benchmark, Phase 23–29 reports, and Phase 29 checkpoints) passed pre- and post-evaluation SHA-256 checks with **0 errors** ([phase30_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_protected_asset_hashes.json)).

Strict checkpoint loading (`strict=True`) verified in [phase30_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_checkpoint_integrity.json):

| Checkpoint | Role | Step | Params | Missing/Unexpected | NaN/Inf | Verified SHA-256 |
|---|---|---:|---:|:---:|---:|---|
| `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` | Pretrained v0.2 baseline | 22,314 | 13,817,856 | 0 / 0 | 0 / 0 | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` |
| `C:\orbit_runs\sft_v1\phase29_training\checkpoints\orbit_instruction_tuning_best.pt` | SFT v0.2 evaluated | 2,025 | 13,817,856 | 0 / 0 | 0 / 0 | `e717a1dfcdd677cd2cbb51a831c8b668f8f4937bc8a4826a4661bb9550199153` |
| `C:\orbit_runs\sft_v1\phase29_training\checkpoints\orbit_instruction_tuning_latest.pt` | Phase 29 latest integrity check | 2,025 | 13,817,856 | Audited | Valid | `a46674739255735c16fffb83a263f2929f5da02f949d173f9b22eb29d5b24737` |

Both evaluated models share identical `ORBITConfig` (`vocab_size=8000`, `n_layers=6`, `n_heads=6`, `d_model=384`, `context_length=256`, `PAD=0, BOS=1, EOS=2, UNK=3`), `checkpoints/tokenizer_production_v1`, and `ORBITInference -> AutoregressiveGenerator`.

---

## 2. Locked Generation Configuration

Locked before running any Phase 30 evaluations ([phase30_generation_config.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/logs/phase30_generation_config.json)):

1. **`controlled_preferred` (Primary)**: `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `penalize_prompt_tokens=false`, `max_new_tokens=96`, `seed=42`, `stop_on_eos=true`. Matches Phase 26 Config E and Phase 27 locked evaluation config.
2. **`balanced_unpenalized` (Secondary Diagnostic)**: `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.0`, `no_repeat_ngram_size=0`, `penalize_prompt_tokens=false`, `max_new_tokens=96`, `seed=42`, `stop_on_eos=true`. Matches Phase 26 Config A baseline and isolates model-intrinsic EOS and repetition changes without decoder blocking.

**Prompt Format Note for Phase 27 (`48` items)**: Without altering `sft_eval_benchmark.json` (`sha256: 9fc56389...`), all 48 items' `"turns"` were formatted identically for both models using ORBIT-LLM's actual SFT training template (`COMPACT_ROLE_FORMAT`: `U: {user}\nA: `, with `<|eos|>\n` separating multi-turn history) rather than the pre-Phase-28 `"### User:"` draft field.

---

## 3. Held-Out Test Set Evaluation (`processed_v2\test.jsonl`)

Evaluated read-only in [phase30_test_metrics.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_test_metrics.json) (`sha256: 8cf5b31f7203b552d2a0323ae7847389dc170c21f0196630ed57ba1dd959b262`):
- **Dataset counts verified**: `1,200` examples (`300` per language `en`, `hi`, `ta`, `te`), `0` skipped, `1,221` supervised EOS targets, **`81,905` assistant-supervised tokens**.
- **Token-count note vs prompt expectation (`82,582`)**: Pre-remediation `processed\test.jsonl` (Phase 28) had `82,582` supervised tokens; after Phase 28.3's cluster reassignment removed cross-split leakage, remediated `processed_v2\test.jsonl` has **`81,905`** supervised tokens (`en=21,085`, `hi=26,857`, `ta=16,942`, `te=17,021`).

| Metric (`processed_v2\test.jsonl`, `fp32`) | Pretrained v0.2 | SFT v0.2 | Difference | Change % |
|---|---:|---:|---:|---:|
| **Overall Test Loss** (`81,905` toks) | 3.360135 | **2.847591** | -0.512544 | -15.25% |
| **Overall Test Perplexity** | 28.7931 | **17.2462** | -11.5469 | **-40.10%** |
| Overall Test Loss (`bf16`) | 3.360194 | **2.847594** | -0.512600 | -15.26% |
| Overall Test Perplexity (`bf16`) | 28.7948 | **17.2462** | -11.5486 | -40.11% |
| **English (`en`) Loss / PPL** | 3.446681 / 31.3960 | **3.091404 / 22.0079** | -0.355277 / -9.3881 | -29.90% PPL |
| **Hindi (`hi`) Loss / PPL** | 3.213930 / 24.8767 | **2.837096 / 17.0661** | -0.376834 / -7.8106 | -31.40% PPL |
| **Tamil (`ta`) Loss / PPL** | 3.495745 / 32.9749 | **2.567863 / 13.0379** | -0.927882 / -19.9370 | **-60.46% PPL** |
| **Telugu (`te`) Loss / PPL** | 3.348638 / 28.4639 | **2.840554 / 17.1253** | -0.508084 / -11.3386 | -39.84% PPL |

Validation reference (`processed_v2\val.jsonl`, Phase 29): `fp32` loss improved `3.370517` -> `2.892633` (`ppl 29.0936 -> 18.0408`, `-37.99%` PPL). Generalization from validation (`18.04`) to unseen test (`17.25`) shows **zero overfitting**.

---

## 4. Main Comparison Table: Generation Benchmarks

From [phase30_generation_metrics.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_generation_metrics.json) (`512` total runs in `772.65s`):

### A. Phase 27 Locked Benchmark (`48` prompts) — Primary `controlled_preferred`

| Metric | Pretrained v0.2 | SFT v0.2 | Difference |
|---|---:|---:|---:|
| Validation Loss Reference (`val.jsonl`, `fp32`) | 3.370517 | 2.892633 | -0.477884 |
| Held-out Test Loss (`test.jsonl`, `fp32`) | 3.360135 | 2.847591 | -0.512544 |
| Held-out Test Perplexity (`fp32`) | 28.7931 | 17.2462 | -11.5469 |
| Natural EOS Termination (`%`) | 0.00% (`0/48`) | **87.50%** (`42/48`) | **+87.50 pp** |
| Mean Generated Tokens | 96.00 | 54.65 | -41.35 |
| Distinct-1 | 0.7650 | **0.8586** | +0.0936 |
| Distinct-2 | 0.9375 | **0.9609** | +0.0234 |
| Distinct-3 (constrained by `ngram=3`) | 1.0000 | 1.0000 | 0.0000 |
| Repetitive Loop Rate (`%`) | 0.00% | 0.00% | 0.00 pp |
| Target-Script Purity (`%`) | 92.84% | **100.00%** | **+7.16 pp** |
| Language Consistency (`%`, `<3` foreign chars) | 70.83% (`14` mixed) | **100.00%** (`0` mixed) | **+29.17 pp** |
| Unicode Replacement Chars (`U+FFFD`) | 1 | **0** | -1 |
| Empty Outputs / Special-Token Leakage | 0 / 0 | 0 / 0 | 0 / 0 |
| Exact Answer Accuracy (`32` verifiable items) | 6.25% (`2/32`) | **9.38%** (`3/32`) | +3.13 pp (`+1` hit) |
| Instruction/Response Signal Hits (`16` items) | 5 hits (`4/16` prompts) | 6 hits (`4/16` prompts) | +1 hit |
| Mean Latency (`s/prompt`) / Throughput (`tok/s`) | 1.7652s / 57.46 | **1.1775s** / 47.26 | **-0.5877s (-33.3%)** / -10.20 |

### B. Phase 26 Multilingual Benchmark (`80` prompts) & Unpenalized Diagnostic (`balanced_unpenalized`)

| Benchmark & Config | Metric | Pretrained v0.2 | SFT v0.2 | Difference |
|---|---|---:|---:|---:|
| **Phase 26 (`80`) — `controlled_preferred`** | Natural EOS `%` | 0.00% (`0/80`) | **75.00%** (`60/80`) | **+75.00 pp** |
| Phase 26 (`80`) — `controlled_preferred` | Mean Tokens Generated | 96.00 | 52.60 | -43.40 |
| Phase 26 (`80`) — `controlled_preferred` | Distinct-1 / Distinct-2 | 0.8104 / 0.9608 | **0.8645 / 0.9683** | +0.0541 / +0.0075 |
| Phase 26 (`80`) — `controlled_preferred` | Target Script % / Lang Consistent % | 99.97% / 98.75% | **100.00% / 100.00%** | +0.03 / +1.25 pp |
| Phase 26 (`80`) — `controlled_preferred` | `U+FFFD` Total / Latency (`s`) | 2 / 2.0937s | **0 / 1.0651s** | -2 / **-49.1%** |
| **Phase 27 (`48`) — `balanced_unpenalized`** | Natural EOS `%` | 0.00% (`0/48`) | **52.08%** (`25/48`) | **+52.08 pp** |
| Phase 27 (`48`) — `balanced_unpenalized` | Repetitive Loop `%` / Max Repeat | 100.00% / 22.06 | **70.83%** / **11.88** | **-29.17 pp** / -10.18 |
| Phase 27 (`48`) — `balanced_unpenalized` | Distinct-1 / Distinct-2 / Distinct-3 | 0.2914 / 0.3735 / 0.4255 | **0.5436 / 0.6293 / 0.6771** | +0.2522 / +0.2558 / +0.2516 |
| **Phase 26 (`80`) — `balanced_unpenalized`** | Natural EOS `%` | 0.00% (`0/80`) | **61.25%** (`49/80`) | **+61.25 pp** |
| Phase 26 (`80`) — `balanced_unpenalized` | Repetitive Loop `%` / Max Repeat | 80.00% / 9.54 | **58.75%** / 11.31 | **-21.25 pp** / +1.77 |
| Phase 26 (`80`) — `balanced_unpenalized` | Distinct-1 / Distinct-2 / Distinct-3 | 0.5204 / 0.6758 / 0.7570 | 0.5894 / 0.6664 / 0.7093 | +0.0690 / -0.0094 / -0.0477 |

---

## 5. Per-Language Generation Summary (`controlled_preferred`)

From [phase30_per_language_results.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_per_language_results.json):

| Language | Dataset (`Pre -> SFT`) | EOS % | Target Script % | Lang Consistent % | Distinct-1 | Exact Hits (`P27`, /8) | Latency (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **EN** | Phase 27 (`12`) | `0.00 -> 66.67` | `100.00 -> 100.00` | `100.00 -> 100.00` | `0.7005 -> 0.7840` | `0 -> 1` | `1.53 -> 1.44` |
| **HI** | Phase 27 (`12`) | `0.00 -> 100.00` | `88.66 -> 100.00` | `16.67 -> 100.00` | `0.7752 -> 0.8448` | `1 -> 1` | `1.51 -> 1.43` |
| **TE** | Phase 27 (`12`) | `0.00 -> 100.00` | `89.31 -> 100.00` | `83.33 -> 100.00` | `0.8203 -> 0.9030` | `1 -> 0` | `1.50 -> 0.84` |
| **TA** | Phase 27 (`12`) | `0.00 -> 83.33` | `93.40 -> 100.00` | `83.33 -> 100.00` | `0.7639 -> 0.9028` | `0 -> 1` | `2.53 -> 1.01` |
| **EN** | Phase 26 (`20`) | `0.00 -> 75.00` | `100.00 -> 100.00` | `100.00 -> 100.00` | `0.7187 -> 0.7930` | — | `2.37 -> 1.17` |
| **HI** | Phase 26 (`20`) | `0.00 -> 75.00` | `100.00 -> 100.00` | `100.00 -> 100.00` | `0.8083 -> 0.8623` | — | `2.14 -> 1.18` |
| **TE** | Phase 26 (`20`) | `0.00 -> 75.00` | `100.00 -> 100.00` | `100.00 -> 100.00` | `0.8641 -> 0.8943` | — | `1.97 -> 1.06` |
| **TA** | Phase 26 (`20`) | `0.00 -> 75.00` | `99.90 -> 100.00` | `95.00 -> 100.00` | `0.8505 -> 0.9082` | — | `1.90 -> 0.85` |

---

## 6. Explicit Assessment of Phase 30 Evaluation Questions

1. **Did SFT improve instruction following?**
   - **Formally yes, semantically only marginally**: SFT learned single-turn assistant framing, response-length control, and `<|eos|>` stopping (`87.5%`), eliminating `"Don't Miss!"` / `"(System)"` leaks, yet factual/task accuracy on Phase 27 remained `9.38%` (`3/32`, all partial/lexical matches rather than logical derivations; details in [phase30_qualitative_analysis.md](file:///C:/orbit_runs/sft_v1/phase30_evaluation/reports/phase30_qualitative_analysis.md)).
2. **Did SFT preserve multilingual behavior?**
   - **Yes, and improved purity**: Test perplexity dropped in all 4 languages (`-29.90%` to `-60.46%`), and SFT reached `100.00%` target script & `100.00%` language consistency across every run (`0/128` mixed outputs vs `15/128` total across Pretrained Phase 27 + Phase 26).
3. **Did SFT improve or degrade generation quality?**
   - **Improved on formatting, EOS, script purity, latency, and diversity under `controlled_preferred`**, while preserving topical relatedness; under unpenalized decoding (`balanced_unpenalized`), loop frequency fell (`100% -> 70.83%` on Phase 27; `80% -> 58.75%` on Phase 26).
4. **Did SFT introduce any regressions?**
   - **Three minor/moderate behavioral regressions observed**: (a) Hindi entity-prefix bias (`8/12` Phase 27 Hindi answers start with `"दिल्ली..."`); (b) over-eager early `<|eos|>` cutoffs on `11/80` Phase 26 open continuations (notably Tamil `4–6` tokens) and `5/48` Phase 27 items (`6–9` tokens); (c) on Phase 26 `balanced_unpenalized`, un-stopped outputs showed slightly lower Distinct-2/3 (`0.757 -> 0.709` D3) and higher `max_repeated_seq_len` (`9.54 -> 11.31`). No catastrophic forgetting, UTF-8 corruption, or special-token leakage occurred.
5. **Is the model suitable for further controlled development?**
   - **Yes — for research and controlled next-stage scaling (e.g., cleaner non-extractive SFT data rebalancing, larger model capacity, or longer context in a future version)**, NOT for deployment as a factual QA, math, or reasoning assistant.

---

## 7. Complete Phase 30 Deliverables

- [phase30_evaluation_report.md](file:///C:/orbit_runs/sft_v1/phase30_evaluation/reports/phase30_evaluation_report.md)
- [phase30_qualitative_analysis.md](file:///C:/orbit_runs/sft_v1/phase30_evaluation/reports/phase30_qualitative_analysis.md)
- [phase30_test_metrics.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_test_metrics.json)
- [phase30_generation_metrics.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_generation_metrics.json)
- [phase30_per_language_results.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_per_language_results.json)
- [phase30_checkpoint_integrity.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_checkpoint_integrity.json)
- [phase30_generation_config.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/logs/phase30_generation_config.json)
- [phase30_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/metrics/phase30_protected_asset_hashes.json)
- Raw generation outputs: [phase27_benchmark_raw_outputs.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/generation_outputs/phase27_benchmark_raw_outputs.json), [phase26_multilingual_raw_outputs.json](file:///C:/orbit_runs/sft_v1/phase30_evaluation/generation_outputs/phase26_multilingual_raw_outputs.json)
