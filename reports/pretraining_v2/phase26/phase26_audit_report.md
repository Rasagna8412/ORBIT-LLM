# Phase 26 — Step 1: Phase 25 Audit Report

## 1. Scope & Files Inspected

Target directory: `C:\orbit_runs\pretraining_v2\reports\phase25\`

Files present and sizes verified:
- `evaluation_config.json` — `15,373` bytes
- `generated_samples.json` — `815,249` bytes
- `phase25_metrics.json` — `46,159` bytes
- `phase25_evaluation_report.md` — `10,039` bytes

Finding: Separate `phase25_implementation_report.md` and `phase25_test_report.md` files were not created; Phase 25 implementation and test summaries were consolidated into `phase25_evaluation_report.md` (Sections 1–2).

---

## 2. Sample Count, Language Distribution & Checkpoint Audit

1. **Evaluation sample count**: Confirmed `400` total samples (`200` per checkpoint).
   - `v0_1`: `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt` (global step `11157`) — `200` runs (`40` per config across 5 configs A–E).
   - `v0_2`: `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` (global step `22314`) — `200` runs (`40` per config across 5 configs A–E).
2. **Prompt distribution**: Confirmed `10` prompts in each of the 4 languages (`en`, `hi`, `te`, `ta`) = `40` prompts total.
3. **Configuration consistency**: Confirmed identical sampling parameters across all 400 runs:
   - `strategy = "top_p"`
   - `temperature = 0.8`
   - `top_k = 40`
   - `top_p = 0.9`
   - `seed = 42`
   - `max_tokens = 96`
   - `penalize_prompt_tokens = False`

---

## 3. EOS Handling & Prompt-Exclusion Verification

1. **Generated length & EOS termination**:
   - Out of `400` runs, `399` runs generated `96` tokens (`max_tokens`).
   - `1` run terminated early on EOS at `79` tokens: `v0_2 | D_no_repeat_ngram_3 | hi_reas_1`.
   - Re-execution via `ORBITInference` confirmed deterministic reproduction (`' एक टोकरी में डाल दिया जाएँ ।\nआपको के टोकर्स में दस सेब के लिए बंद है । अब टोकर के पास से बंद हो चुकी है !\nयदि आपका टोकने के लिए भी खुद ही नहीं है ?\nअखिलेश बंद करें ? ?'`).
   - Step-by-step logit probing confirmed EOS rank reached `5` at step `77` (`P(EOS) = 0.00428`) and rank `7` at step `79` (`P(EOS) = 0.00292`), inside `top_k = 40` and selected via stochastic sampling.
2. **No-repeat n-gram prompt exclusion (`penalize_prompt_tokens = False`)**:
   - Across `160` runs in Configs D and E (`no_repeat_ngram_size = 3`, `penalize_prompt_tokens = False`), `129` runs contained prompt token 3-grams within `generated_text`, confirming that prompt tokens are excluded from blocking history as intended.
   - Internal repeated 3-grams within generated tokens for Configs D and E were `0` (`any_internal_dup_trigrams_in_D_E = False`).

---

## 4. Metric Consistency & Measurement Artifacts Discovered

1. **Double-rounding discrepancy**:
   - Recomputation from raw per-run outputs matched `phase25_metrics.json` except for one `0.0001` rounding difference:
     - `v0_2 | E_rep_1.15_ngram_3 | mean_distinct_2`: `reported = 0.9647` vs `recomputed = 0.9648`, caused by rounding per-run Distinct-n scores prior to averaging.
2. **Re-encoding length drift (decoded text vs raw `generated_ids`)**:
   - `33` of the `399` `96`-token runs produced a different token count when `generated_text` was re-tokenized (`95`, `94`, or `99` instead of `96`).
   - Direct inspection of `5` affected runs via `AutoregressiveGenerator` confirmed `special_ids_sampled = []` (no `<|pad|>`, `<|bos|>`, `<|eos|>`, or `<|unk|>` leakage).
   - Two benign BPE round-trip mechanisms explain the drift:
     - `96 -> 95/94`: Adjacent generated BPE subword pieces decode into UTF-8 text that re-merges into fewer longer BPE tokens upon re-encoding.
     - `96 -> 99` (`te_gk_1`): Trailing incomplete UTF-8 byte sequence decodes to `U+FFFD` (`\ufffd`), whose 3-byte UTF-8 representation (`EF BF BD`) re-encodes into 3 byte-level tokens.

### Actionable Improvement for Phase 26 Metrics
- Compute token-level metrics (`Distinct-1/2/3`, unigram/bigram/trigram repetition rates, loop detection) directly on **raw `generated_ids`** from `AutoregressiveGenerator` (alongside decoded text/Unicode inspection) and average unrounded float metrics before final display rounding.
