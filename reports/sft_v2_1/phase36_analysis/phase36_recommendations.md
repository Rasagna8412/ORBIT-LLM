# PHASE 36 — EVIDENCE-BACKED REMEDIATION ROADMAP (`ORBIT-LLM`)

This document outlines a prioritized, strictly non-executed remediation plan derived from the read-only Phase 36 root cause investigation. Every recommendation targets an empirically observed failure mechanism in the tokenization, SFT data preparation, objective/hyperparameter schedule, decoding pipeline, or model capacity budget.

> [!IMPORTANT]
> **Critical Execution Order:** Pipeline interface bugs (leading-space BPE mismatch and shared-token byte corruption) and residual SFT dataset artifacts must be corrected **before** launching another SFT run or scaling model parameters. Simply running more epochs or scaling parameters over a broken SFT/inference boundary will preserve avoidable distribution mismatches.

---

## Priority Tier Summary

| Priority | Action Item | Primary Defect Addressed | Confidence | Requires New Training? |
| :--- | :--- | :--- | :---: | :--- |
| **P0 (Critical Fix)** | Unify SFT/Inference BPE Space Boundary (`"\nA:"` + `" "` with text) & Monolithic Multi-Turn Tokenization | Step-0 unspaced subword OOD shift + 8/16 multi-turn argmax flips (`KL=0.0760`) | **High** | Yes (SFT only after fix; inference helper alignment) |
| **P1 (Data Cleanup)** | Purge Residual v2.1 Artifacts (`శీర్షిక:`, `gsm8k_en Final answer:`, Tamil `விடை:`/`திருக்குறள்`, foreign-script chars) | `5/40` Telugu `శీర్షిక:` leaks, `5/160` cross-lingual `Final answer:`, `4,423×` step-0 template bias | **High** | Yes (`sft_v2_2` + SFT retrain) |
| **P2 (SFT Mix & Loss Balance)** | Rebalance Reasoning / Arithmetic / Native Multi-Turn Ratios & Add Continuation Negatives | Reasoning < 2% of tokens, zero native HI/TE/TA multi-turn, Phase 26 `<8`-tok EOS spike (`21.25%`) | **High** | Yes (`sft_v2_2` + SFT retrain) |
| **P3 (Optimization & Decoding)** | Tune SFT Optimization Budget (`lr` / epochs) & Protect Byte/Cross-Script Tokens Under `no_repeat_ngram` | Weak `3.72%` SFT weight adaptation; `× -> É` and `गौरतామి` caused by n-gram hard-blocking | **High** | Yes (SFT sweep) + Runtime decoding guard |
| **P4 (Eval Upgrade)** | Replace Raw Substring Matchers With Unicode Word-Boundary + Exact/Verifiable Evaluators | `18/116` false auto-hits (`"4"` in `"400"`, `"తేనె"` in `"తేనెటీగలు"`) masking `0/160` semantic truth | **High** | No (Evaluation suite only) |
| **P5 (Tokenizer & Scaling)** | Retrain Script-Balanced Tokenizer (`16K–24K`+) incl. Operators (`×`, `÷`) & Scale Model Depth/Width (`>=50M–150M+`) on Pretraining v2 | `50.4%` Latin / `12.1%` Tamil 8K vocab squeeze (`2.97 tok/word` in TE), `10.65M` non-emb capacity ceiling | **Medium–High** | Yes (Next-gen Pretraining + SFT) |

---

## P0 — Fix Leading-Space BPE Boundary Split & Multi-Turn Tokenization Divergence

- **Problem:** [byte_encoder.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/tokenizer/byte_encoder.py) merges a single leading ASCII space onto the following word (`pretokenize()`). However, [sft_dataset.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/sft_dataset.py) encodes `"\nA: "` (ending in standalone space `id=36`) separately from assistant text, forcing every assistant turn to start with an **unspaced subword token** (`[87,'S']` vs `[390,' S']`, `[58,'6']` vs `[1182,' 6']`, `[725,'श']` vs `[637,' श']`) rarely seen after `' '` in pretraining. Worse, [engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py) encodes joined multi-turn strings `"U: u1\nA: a1<|eos|>\nU: u2\nA: "`, merging `' '` onto Turn-1 assistant's first word while keeping Turn-2 ending in standalone `' '` `36`.
- **Evidence (High Confidence):**
  - Pretrained v0.2 given `"\nA: "` assigns `>65–75%` top-5 mass to punctuation (`"`, `“`, `(`, `'`), whereas stripping trailing `' '` (`"\nA:"`) restores pretraining word/digit priors and increases target first-token prob by **`15.5×` (`"6"`), `61.7×` (v2.1 `"27"`), `82×` (`"आठ"`), and `86×` (`"7"`)**.
  - On all 16 multi-turn New-160 dialogues, monolithic inference tokenization vs SFTDataset split tokenization differs by 1 token (`turn1_inf_vs_sft_prefix_exact_match == False` in 4/4 languages), creating `KL = 0.0760` and **flipping `8/16` (`50%`) of `sft_v2_1` argmax predictions**.
  - On `p35_te_fact_1`, trailing `' '` causes `sft_v2_1` to assign rank #3 (`0.0631`) to raw partial UTF-8 lead byte `[261]`.
- **Proposed Fix (Do Not Execute Yet):**
  1. Change `COMPACT_ROLE_FORMAT` / `encode_sft_turns()` so `prompt_str` ends WITHOUT trailing space (`"U: ...\nA:"`) and prepend `" "` directly to `a_text` before encoding assistant turns (`resp_str = " " + a_text + "<|eos|>"`), ensuring `" "` merges naturally with word 0 (`" The"`, `" 6"`, `" శ"`, etc.) just like pretraining.
  2. Synchronize `format_prompt_for_inference()` to end with `"\nA:"` (model learns to emit leading-space merged tokens directly after `":"`), AND ensure Turn-1 multi-turn training encoding matches inference encoding character-for-character and token-for-token.
- **Expected Metric Impact:** Eliminates Step-0 numeric/lexical embedding discontinuity across all 4 languages; improves `P(first_target_token)` by 1–2 orders of magnitude on numerals and entities; eliminates the `50%` multi-turn tokenization argmax flip.
- **Risks & Tradeoffs:** Existing v0.1/v0.2 SFT weights adapted partially to unspaced Step-0 tokens (`P("S" | "\nA: ") = 0.384`), so Stage-2 pretraining checkpoint `pretrained_v0_2` (which preserves native spaced word distributions!) should be used as the clean starting checkpoint when testing the corrected SFT format.
- **Validation Plan:** Re-run `encode_sft_turns` vs `format_prompt_for_inference` prefix identity test across single-turn and multi-turn sequences (require `100%` exact token match); compare step-0 target-answer log-likelihood on `sft_v2_1/val.jsonl`.

---

## P1 — Clean Residual Dataset-Induced Template Leaks (`sft_v2_2` Curation)

- **Problem:** Phase 33.1 removed most Tamil quiz/Tirukkural clutter (`2,729 -> 100` / `534 -> 107`), proving targeted dataset curation directly eliminates inference boilerplate (`19/40 -> 0/40` Tamil leaks). However, Phase 32/33.1 introduced or missed three specific artifacts in `sft_v2_1/processed/train.jsonl`.
- **Evidence (High Confidence):**
  - **Telugu `"శీర్షిక:"`:** `286` `aya_coll_telugu_jokes_te` records start with `"శీర్షిక"` (`Title:`), boosting `P("శీర్షిక")` at step 0 by **`4,423×`** (`0.000011 -> 0.048655`, median rank `1239 -> 7`) and causing `5/40` controlled & `6/40` greedy prefix leaks on New-160.
  - **Cross-Lingual `"Final answer:"`:** `164` `gsm8k_en` records all end with `"Final answer: <num>"` (`final_answer_count=164` vs `0` in any non-EN source), inflating arithmetic step-0 `"Final"` probability `888×` and triggering `5/160` New-160 & `4/48` P27 mimicry leaks (including English `"Final answer: 75"` inside Telugu `p35_te_arith_5`).
  - **Remaining Tamil, Hindi, Literal, & Foreign-Indic Noise:** `100` Tamil `விடை:`/`பதில்:`, `107` Tirukkural strings, `17` Hindi `"दिल्ली"` examples, `1` literal `"None"` in EN, and `7` cross-script Devanagari occurrences inside TE/TA records (`aya_train_tam_162778` etc.).
- **Proposed Fix:**
  - Strip `"శీర్షిక: ..."` prefix formatting from `aya_coll_telugu_jokes_te` or replace jokes lacking instruction utility with varied natural Telugu Q&A.
  - Remove GSM8K multi-step English-only `"Final answer:"` suffixes (or balance short localized calculation answers across EN/HI/TE/TA without English boilerplate strings) because 4–5 step GSM8K chains exceed a `13.82M` / `ctx=256` model's working memory and induce surface tag parroting.
  - Purge remaining `100` Tamil `விடை/பதில்`, `107` Tirukkural templates, `1` `"None"` record, HTML tags (`1` in HI), and scrub or script-validate cross-Indic character leaks (`7` in TE/TA).
- **Expected Metric Impact:** Reduces Telugu `"శీర్షిక:"` and cross-lingual `"Final answer:"` leaks from `5/40` & `5/160` toward `0%` (mirroring Phase 34's `19/40 -> 0/40` Tamil cleanup).
- **Risks & Tradeoffs:** Slightly reduces dataset size (~450–650 examples removed), requiring replacement with diverse human-quality Indic/EN instructions.
- **Validation Plan:** Audit step-0 prior logits (`శీర్షిక`, `Final`) post-SFT and verify `0` prefix leaks on New-160 and Phase 27.

---

## P2 — Rebalance Reasoning/Multi-Turn Composition & Fix Incomplete Continuation EOS Over-Stopping

- **Problem:** Even in `sft_v2_1`, instruction/chat surface style still dominates >96% of supervised tokens, while compositional reasoning, arithmetic computation, cross-turn state updates, and open-ended continuations are severely under-represented or imbalanced across languages.
- **Evidence (High Confidence):**
  - Programmatic reasoning (`340` examples, `8,401` tokens) + programmatic multi-turn (`257` examples, `14,100` tokens) together constitute only **`1.69%`** (`22,501 / 1,327,953`) of SFT v2.1 supervised tokens.
  - Only `897 / 15,564` (`5.76%`) training examples contain any equation, and only `222` (`1.43%`) involve multi-turn numeric updates.
  - `hi`, `te`, and `ta` have **`0` native human-authored multi-turn dialogues** (all `1,122` non-synthetic Indic multi-turn rows are machine-translated OASST1); `75.64%` (`2,984 / 3,945`) of Hindi is machine-translated.
  - Every SFT sequence (`17,220` assistant ends across `15,564` examples) ends with `<|eos|>`, pushing `P(eos)` to rank #1 (`0.23–0.46`) at step `5–8` on Phase 26 mid-clause completions (`21.25%` `<8`-token cutoffs vs `0%` in pretrained).
- **Proposed Fix:**
  - Increase verified single-step and 2-step arithmetic, comparison, contextual logic (yes/no, extraction, causal "why" without verbatim sentence echolalia), and constraint-following examples (`exact N items`, formatting, negation) to ~15–20% of SFT tokens across EN/HI/TE/TA, targeting simple 1–2 hop skills suited to a compact LM rather than multi-step GSM8K.
  - Include a ~5–8% **continuation/pretraining-replay mixture** (or explicitly separate chat prompts from non-EOS continuation prompts/system prefix) so the model does not equate short context length with immediate `<|eos|>` on incomplete sentences.
  - Source native Hindi instructions (`IndicAlign` native/wikihow subsets, filtered community Q&A) and author diverse multi-turn stateful dialogues in HI/TE/TA rather than relying on `indic_instruct_dolly_hi` translations.
- **Expected Metric Impact:** Improves simple arithmetic/contextual logic adherence from `0%` baseline and cuts Phase 26 mid-clause premature `<8`-tok EOS stops cleanly while keeping Q&A EOS completion >85%.
- **Risks & Tradeoffs:** Excessive synthetic repetition of small numeric templates can trigger overfitting/echoing; keep synthetic generators highly diverse with varied wording, units, and number ranges.
- **Validation Plan:** Held-out test evaluation separating single-step arithmetic, extractive/non-extractive contextual QA, negative constraints, and open continuation EOS stability.

---

## P3 — Safeguard Decoding Filters & Evaluate SFT Optimization Horizon

- **Problem 1 (Decoding Side Effects):** Relying on `repetition_penalty=1.15` + `no_repeat_ngram_size=3` masks underlying greedy loop collapse (`66.25%` on New-160), while **hard-blocking 3-grams interacts catastrophically** with (a) unmerged 2-byte symbols (`× = [199, 155]` blocked after `[36, 199]` -> emits `É = [199, 141]`) and (b) hyper-confident completions (`0.99998` `"लब"` blocked -> residual tail renormalized 50,000× -> Telugu `"ామి"` sampled inside Hindi `"गौरतామి"`).
- **Problem 2 (Under-Adaptation in SFT):** With `lr=3e-5` decayed over 3 epochs (`1,461` steps), `sft_v2_1` weights shifted only `3.72%` relative L2 from `pretrained_v0_2` (`3.50%` attn, `3.62%` FFN), and `val_loss` was still falling smoothly through step `1458` without plateauing or overfitting.
- **Proposed Fix (Do Not Execute Yet):**
  1. **Decoding Safeguards (Runtime):** Exempt single-byte fallback tokens (`partial_utf8_byte`, e.g., lead bytes `0x80–0xFF` where `\ufffd` appears in `decode([tid])`) from `no_repeat_ngram_size` blocking so multi-byte characters (`×`, `÷`, Indic aksharas) can never be corrupted mid-codepoint; also guard cross-script sampling (or avoid `no_repeat_ngram_size` masking when top-1 pre-block probability exceeds e.g. `0.95` unless a multi-token cycle actually occurs, or increase `no_repeat_ngram_size` / use soft logit penalties instead of `-inf` after partial subwords!).
  2. **SFT Optimization Sweep:** Test controlled SFT sweeps (`epochs = 5–6` or peak `lr = 5e-5` to `8e-5` with `val` early stopping + cosine warmup) *after* P0 BPE fix and P1/P2 dataset curation, tracking both held-out `val` loss and semantic accuracy.
  3. **Optional Inference-Time Alignment Check:** Evaluate whether Likelihood/DPO-style negative contrastive supervision or unlikelihood loss against repeated cycles reduces `greedy` collapse without relying solely on aggressive post-hoc n-gram masking.
- **Risks & Tradeoffs:** Higher `lr` risks catastrophic forgetting of pretraining factual knowledge unless pretraining replay (~5–10%) is mixed into SFT batches.
- **Validation Plan:** Track greedy loop rate, UTF-8 validity, cross-script error count (`0`), and val/eval trade-off curve across epochs 3, 5, 6.

---

## P4 — Upgrade Automated Evaluation Methodology (Mandatory)

- **Problem:** Phase 35's automated exact-answer metric (`16/116`, `21/116`, `18/116`) severely misleads automated tracking because substring checks hit `"4"` inside `"400"`, `"38"` inside `"384"`, `"తేనె"` inside `"తేనెటీగలు"`, and echoed prompt phrases (`2/32 -> 0/32` real accuracy).
- **Proposed Fix:**
  - Implement script-aware Unicode word boundaries (`(?<![\w\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F])`) and numeric parsing extraction (extract predicted final numbers / entities cleanly vs expected numbers).
  - Add a prompt-echo overlap penalty (flag any answer match occurring strictly inside a >=4-word verbatim copy from the input prompt).
  - Split benchmark tiers into: (a) **Format & Register Adherence** (EOS, language purity, no boilerplate), (b) **Local Context Copying / Reading Comprehension** (where target must be extracted/reasoned rather than echoed), and (c) **Simple Reasoning / State Tracking**.

---

## P5 — Next-Generation Tokenizer (`16K–24K+`) & Capacity Scaling (Post-Pipeline Fixes)

- **Does ORBIT-LLM need a new tokenizer & larger architecture eventually? YES — but ONLY AFTER validating P0–P4.**
- **Evidence (High Confidence / Medium–High):**
  - **8K Shared Vocab Inequality:** Latin consumes `50.44%` (`4,035/8,000`) while Tamil gets `12.12%` (`970`), Telugu `14.75%` (`1,180`), and Devanagari `17.88%` (`1,430`), forcing Telugu (`2.97 tok/word`) and Tamil (`2.82 tok/word`) to burn **`1.63–1.72×`** more tokens/positions than English (`1.73 tok/word`). Moreover, common Unicode math operators (`×`, `÷`) were left unmerged as 2-byte UTF-8 pairs `[199, 155]` and `[199, 187]`.
  - **Model Capacity Budget:** After `3,072,000` shared vocab/head parameters (`22.23%`) and `98,304` pos embeddings, only **`10,646,784` transformer parameters (`6` layers × `d_model=384`)** hold all syntax, grammar, cross-lingual representations, world knowledge, and reasoning across four unrelated scripts/families (`Indo-Aryan`, `Dravidian`, `Germanic`), trained on `83.17M` raw tokens (~249.5M token passes over 3 epochs). Expecting reliable closed-book factual QA or multi-step reasoning from a 10.65M-body quadrilingual model is mathematically unrealistic regardless of SFT data quality alone.
- **Proposed Next-Gen Path (v0.3 Architecture & Pretraining Phase — Hardware-Bounded for RTX 3050 6GB):**
  - Train a temperature-balanced (`α ≈ 0.5–0.7`) `16,000–24,000` vocabulary BPE tokenizer covering EN/HI/TE/TA fairly and explicitly preserving math operators (`×`, `÷`, `≤`, `≥`, `₹`).
  - Scale transformer body within 6GB VRAM using `bf16` + gradient checkpointing / accumulation (`e.g., 10–12 layers, d_model=512–640, GQA/RMSNorm/RoPE`, targeting ~`45M–85M` params and `ctx=512`) and expand clean pretraining corpus (`>=300M–500M+` raw multilingual tokens) **before** applying the repaired P0–P3 SFT pipeline.
- **Do NOT skip directly to scaling right now:** Scaling a `50M+` model while leaving `SFTDataset`'s Step-0 leading-space BPE split and unguarded `no_repeat_ngram_size=3` intact would carry those exact pipeline defects into an expensive training run.

---

## Direct Answers to Strategic Questions

1. **Is a new SFT dataset needed (`sft_v2_2`)?** **Yes** — to purge the `286` Telugu `శీర్షిక:` jokes, `164` GSM8K `Final answer:` templates, residual Tamil `விடை`/`திருக்குறள்` rows, `7` foreign-Indic character intrusions, add negative/continuation balance against Phase 26 early EOS spikes, and greatly expand simple multi-turn state tracking and arithmetic/logic examples across EN/HI/TE/TA.
2. **Must SFT training code / objective / hyperparameters change?** **Yes** — `orbit/training/sft_dataset.py` (`COMPACT_ROLE_FORMAT` trailing-space split) and multi-turn `engine.py` prefix encoding MUST be aligned first; then test higher LR/epochs and replay mixing once P0+P1 are clean.
3. **Must evaluation methodology change?** **Yes** — discontinue unguarded substring `auto_exact_answer_hits` (`18/116` false positives) in favor of Unicode script-aware boundary extraction + prompt-echo filtering + calibrated task rubrics.
4. **Is architecture scaling required?** **Yes for long-term capability, No for the immediate next diagnostic fix cycle.** Retaining the current `13.82M` `pretrained_v0_2` base model for one controlled **pipeline-fix + cleaned-SFT** experiment (`sft_v2_2`) directly isolates how much improvement comes from fixing P0–P3 cheaply (~10 min on RTX 3050) before committing multi-day compute to a `16K–24K` tokenizer and `~50M+` architecture scale-up.
