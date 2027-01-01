# Phase 41A Configuration Comparison

**Target Model:** `sft_v2_2_best` (`13,817,856` params, `vocab_size=8000`)  
**Common Locked Decoding Parameters:** `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `penalize_prompt_tokens=False`, `protect_utf8_bytes=True`, `ngram_min_remaining_prob=0.005`, `stop_on_eos=True`, `max_new_tokens=96`

| Config ID | Soft Guard Threshold | Soft Penalty | Diffs vs `C5` (`/448`) | Invocation Path |
|---|---:|---:|---:|---|
| **`C5`** (Baseline) | `0.95` | `6.0` | `0` (`0` parity mismatches vs Phase 39) | `ORBITInference` default / `GenerationConfig` |
| **`C5-P45`** | `0.95` | `4.5` | `24` (`5.36%`) | `AutoregressiveGenerator.generate(GenerationConfig)` |
| **`C5-P30`** | `0.95` | `3.0` | `30` (`6.70%`) | `AutoregressiveGenerator.generate(GenerationConfig)` |
| **`C5-P20`** | `0.95` | `2.0` | `31` (`6.92%`) | `AutoregressiveGenerator.generate(GenerationConfig)` |
| **`C5-NONE`** | `None` (disabled) | `6.0` (unused) | `24` (`5.36%`) | `ORBITInference` / `GenerationConfig` |
| **`C5-P00`** (Ablation) | `0.95` | `0.0` | `31` (`6.92%`, **`0` diffs vs `C5-P20`**) | `AutoregressiveGenerator.generate(GenerationConfig)` |

---

## 1. Overall `448`-Prompt Quantitative Comparison & Statistical Tests vs `C5`

| Metric | `C5` | `C5-P45` | `C5-P30` | `C5-P20` | `C5-NONE` | `C5-P00` |
|---|---:|---:|---:|---:|---:|---:|
| **EOS Termination (%)** | `94.64%` (`424`) | `94.42%` (`423`) | `94.20%` (`422`) | `94.20%` (`422`) | **`94.87%`** (`425`) | `94.20%` (`422`) |
| **Premature EOS (`<8` tok)** | `5.58%` (`25`) | `5.58%` (`25`) | `5.58%` (`25`) | `5.58%` (`25`) | `5.58%` (`25`) | `5.58%` (`25`) |
| **Mean Tokens Generated** | `38.03` | `38.16` | `38.06` | `38.08` | `38.04` | `38.08` |
| **BPE `trigram_3plus` Loops (%)** | **`0.67%`** (`3`) | `2.01%` (`9`, `p=0.03125`) | `2.01%` (`9`, `p=0.03125`) | `2.01%` (`9`, `p=0.03125`) | **`0.00%`** (`0`, `p=0.25`) | `2.01%` (`9`, `p=0.03125`) |
| **Word Trigram / Contig `≥3×6t` Loops** | `0.00%` (`0`) | `0.00%` (`0`) | `0.00%` (`0`) | `0.00%` (`0`) | `0.00%` (`0`) | `0.00%` (`0`) |
| **Max Repeated Seq Len (tok)** | `4` | `6` | `8` | `8` | `4` | `8` |
| **Distinct-1 / Distinct-3** | `0.9005 / 0.9982` | `0.8998 / 0.9967` | `0.8995 / 0.9963` | `0.8994 / 0.9960` | `0.9014 / 0.9995` | `0.8994 / 0.9960` |
| **Cross-Script (`foreign_indic>0`)** | `1` (`0.22%`) | **`0`** (`0.00%`) | **`0`** (`0.00%`) | **`0`** (`0.00%`) | `1` (`0.22%`) | **`0`** (`0.00%`) |
| **Cross-Lang (`latin>=3` + XS)** | `2` (`0.45%`) | `1*` (`0.22%`) | `1*` (`0.22%`) | `1*` (`0.22%`) | `2` (`0.45%`) | `1*` (`0.22%`) |
| **Invalid UTF-8 / `\ufffd` / Empty / Special** | `0` | `0` | `0` | `0` | `0` | `0` |
| **Non-Arith Bleed (`n=368`)** | `10` | `10` | `10` | `10` | `10` | `10` |
| **Chat Semantic Strict / Partial (`n=368`)** | `0 / 7` | `0 / 7` | `0 / 7` | `0 / 7` | `0 / 7` | `0 / 7` |
| **Mean / Median Latency (s)** | `0.6664 / 0.5575` | `0.6481 / 0.5349` | `0.6487 / 0.5555` | **`0.6418 / 0.5380`** | `0.6426 / 0.5345` | `1.0487† / 0.6678` |
| **Mean Throughput (`tok/s`)** | `57.43` | `59.30` | `58.89` | **`60.04`** | `59.59` | `49.51†` |
| **Peak GPU VRAM Alloc (MB)** | `72.85` | `72.85` | `72.85` | `72.85` | `72.85` | `72.85` |

*\*Single remaining `cross_lang` item is `phase39:p39_te_arith_2` (`"(72,970 km), (20kg)"`), zero genuine language drift. †Includes one `113.43 s` Windows host scheduling pause on `phase35:p35_en_ctx_1` (`C5-P00` tokens are `448/448` identical to `C5-P20`).*

---

## 2. Suite-by-Suite Breakdown (`Phase 26 / 27 / 35 / 39`)

- **Phase 26 (`n=80` raw continuations):** `premature_eos_lt8 = 23.75%` (`19/80`) identically across all 6 configs; BPE loops jump `0.00% (C5) → 2.50% (2/80)` across `P45/P30/P20/P00` (`0%` in `C5-NONE`).
- **Phase 27 (`n=48` chat):** BPE loops double `2.08% (1/48, C5) → 4.17% (2/48, P45/P30/P20/P00)`, `0.00%` in `C5-NONE`; `0/48` strict and `0/48` partial across all 6.
- **Phase 35 (`n=160` chat):** `cross_script` drops **`1 (0.62%) → 0 (0.00%)`** in `P45/P30/P20/P00` (fixing `p35_ta_arith_1`), while `C5` & `C5-NONE` keep `1`; BPE loops rise `0.62% (1/160) → 1.25% (2/160)`; `0/160` strict and `3/160` partial identically across all 6.
- **Phase 39 (`n=160` chat):** BPE loops triple `0.62% (1/160, C5) → 1.88% (3/160, P45/P30/P20/P00)`; `0/160` strict and `4/160` partial identically across all 6; `1/160` SI-unit false-positive `cross_lang` (`p39_te_arith_2`) unchanged.

---

## 3. Per-Language Comparison (`n=112` overall / `n=92` chat / `n=20` Phase 26)

| Lang | Config | Overall (`n=112`) EOS% / Prem8% / Loop% / XS / XL | Chat (`n=92`) EOS% / Loop% / Tok | Phase 26 (`n=20`) EOS% / Prem8% / Tok |
|---|---|---|---:|---:|
| **EN** | `C5` | `92.86% / 3.57% / 0.89%(1) / 0 / 0` | `94.57% / 1.09%(1) / 39.67` | `85.00% / 10.00% / 48.45` |
| **EN** | `P45 / P30 / P20` | `92.86–94.64% / 3.57% / 1.79%(2) / 0 / 0` | `94.57–95.65% / 1.09%(1) / 39.3–39.5` | `85.0–90.0% / 10.00% / 48.4–48.8` |
| **EN** | `C5-NONE` | `93.75% / 3.57% / 0.00%(0) / 0 / 0` | `94.57% / 0.00%(0) / 40.05` | `90.00% / 10.00% / 47.50` |
| **HI** | `C5` | `97.32% / 3.57% / 0.89%(1) / 0 / 0` | `97.83% / 1.09%(1) / 37.59` | `95.00% / 15.00% / 31.70` |
| **HI** | `P45 / P30 / P20` | `96.43% / 3.57% / 0.89%(1) / 0 / 0` | `96.74% / 1.09%(1) / 37.73` | `95.00% / 15.00% / 31.70` |
| **HI** | `C5-NONE` | `96.43% / 3.57% / 0.00%(0) / 0 / 0` | `96.74% / 0.00%(0) / 38.12` | `95.00% / 15.00% / 32.35` |
| **TE** | `C5` | `91.96% / 4.46% / 0.89%(1) / 0 / 1` | `90.22% / 1.09%(1) / 42.75` | `100.00% / 20.00% / 23.30` |
| **TE** | `P45 / P30 / P20` | `91.96–92.86% / 4.46% / 1.79%(2) / 0 / 1` | `91.30% / 1.09%(1) / 42.66` | `95.0–100.0% / 20.00% / 24.6–25.8` |
| **TE** | `C5-NONE` | `92.86% / 4.46% / 0.00%(0) / 0 / 1` | `91.30% / 0.00%(0) / 42.33` | `100.00% / 20.00% / 23.30` |
| **TA** | `C5` | `96.43% / 10.71% / 0.00%(0) / 1 / 1` | `95.65% / 0.00%(0) / 39.36` | `100.00% / 50.00% / 15.35` |
| **TA** | `P45 / P30 / P20` | `94.64% / 10.71% / 3.57%(4) / 0 / 0` | `93.48% / 4.35%(4) / 39.3–39.8` | `100.00% / 50.00% / 15.35` |
| **TA** | `C5-NONE` | `96.43% / 10.71% / 0.00%(0) / 1 / 1` | `95.65% / 0.00%(0) / 38.96` | `100.00% / 50.00% / 15.35` |

---

## 4. Section 10 Candidate Selection Scorecard (Strict Non-Forcing Gate)

| Criterion | Required | `C5` (Base) | `C5-P45` | `C5-P30` | `C5-P20` | `C5-NONE` | `C5-P00` |
|---|---|---|---|---|---|---|---|
| Zero invalid UTF-8 | `0` | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`0`) |
| Zero cross-language contam. | `0` genuine / `0` strict | **FAIL** (`1` gen / `2` str) | **BORDERLINE** (`0` gen / `1` SI str) | **BORDERLINE** (`0` gen / `1` SI str) | **BORDERLINE** (`0` gen / `1` SI str) | **FAIL** (`1` gen / `2` str) | **BORDERLINE** (`0` gen / `1` SI str) |
| Zero / near-zero cross-script | `0` / near-`0` | **PASS** (`1`) | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`0`) | **PASS** (`1`) | **PASS** (`0`) |
| Repetition loops `≤ 1%` | `≤ 1.00%` | **PASS** (`0.67%`) | **FAIL** (`2.01%`, `p=0.031`) | **FAIL** (`2.01%`, `p=0.031`) | **FAIL** (`2.01%`, `p=0.031`) | **PASS** (`0.00%`) | **FAIL** (`2.01%`, `p=0.031`) |
| No premature EOS increase | delta `~0` | **PASS** (`5.58%`) | **PASS** (`5.58%`) | **PASS** (`5.58%`) | **PASS** (`5.58%`) | **PASS** (`5.58%`) | **PASS** (`5.58%`) |
| No semantic regression | `0` drops | **PASS** | **PASS** (`0/368` S, minor P26 `te_gk_2` drop) | **PASS** (`0/368` S, P26 `te_gk_2` stutter) | **PASS** (`0/368` S, `rmom`×7) | **BORDERLINE** (`neologisms`) | **PASS** |
| No unacceptable slowdown | no slowdown | **PASS** (`0.67s`) | **PASS** (`0.65s`) | **PASS** (`0.65s`) | **PASS** (`0.64s`) | **PASS** (`0.64s`) | **HOST SPIKE** (`113s` 1-item pause) |

**Selection Result:** No candidate satisfies all criteria simultaneously (`C5-P45/P30/P20/P00` eliminate Tamil cross-script contamination but fail `repetition loops ≤ 1%` at `2.01%` vs `0.67%`, `p = 0.03125`; `C5-NONE` reaches `0.00%` loops but fails to resolve `p35_ta_arith_1` and introduces improper-noun distortion). Per Section 10 rules, **the original `C5` baseline is retained.**
