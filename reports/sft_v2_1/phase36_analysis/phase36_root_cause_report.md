# PHASE 36 — DEEP ROOT CAUSE ANALYSIS REPORT
## ORBIT-LLM v0.2: Instruction Following, Reasoning & Multilingual Capability

**Scope:** Strictly read-only audit of checkpoints, datasets, tokenizer, source implementation, training logs, and 1,944 Phase 35 generation traces (`0` model updates, `0` protected file modifications, clean Git tree at `138d2e05dfc1d5b813f8365b8303f600bd0b0309`).  
**Artifacts Directory:** `C:\orbit_runs\sft_v2_1\phase36_analysis\`

---

## 1. Executive Summary

Supervised fine-tuning from `pretrained_v0_2` (`22,314` Stage-2 pretraining steps, `13,817,856` params, `vocab=8000`, `ctx=256`) through `sft_v1` (Phase 29) and `sft_v2_1` (Phase 34) demonstrably succeeded at **surface register and stopping alignment**:
- Validated EOS completion on New-160 Q&A jumped from **`1.88%`** (`pretrained_v0_2`) to **`83.75%`** (`sft_v1`) and **`86.88%`** (`sft_v2_1`), cutting short `<12`-token cutoffs from `11.25%` (`sft_v1`) down to **`5.00%`** (`sft_v2_1`), halving multi-seed EOS variance (`SD 8.67% -> 4.81%`), eliminating Tamil `விடை:`/`பதில்:` (`19/40 -> 0/40`) and Tirukkural (`5/40 -> 0/40`) boilerplate, and lowering held-out `sft_v2_1/val.jsonl` cross-entropy from `3.3516` (`PPL 28.55`) to **`2.9614`** (`PPL 19.33`).

However, semantic capability remains absent (**`0/160` strict correct**, **`2/160` partial/ambiguous**, **`0/16` multi-turn arithmetic updates**), and `sft_v2_1` exhibited **`66.25%` greedy looping** plus new dataset artifacts (`5/40` Telugu `శీర్షిక:`, `5/160` `Final answer:`, `गौरतామి`, `250 É.`).

Our code, data, logit, and causal-attention forensics establish that this gap does **not** stem from broken Transformer attention masking or gradient bugs (the PyTorch model/trainer core is clean). Instead, **five interlocking root causes** — spanning a newly uncovered **tokenization boundary bug**, **decoding-filter interactions**, **SFT supervision deficits**, **residual template poisoning**, and **severe quadrilingual parameter/vocab bottlenecks** — fully explain every observed failure.

---

## 2. Failure Taxonomy Breakdown (New-160 & Phase 27)

Raw `auto_exact_answer_hits` (`16/116` base, `21/116` `sft_v1`, `18/116` `sft_v2_1`) are overwhelmingly **false substring collisions** (e.g., `"4"` matching `"400"`, `"38"` inside `"384"`, `"30"` inside `"300"`, `"తేనె"` inside prompt noun `"తేనెటీగలు"`, and verbatim prompt copies of `"Lina"`, `"cactus"`, `"गेहूँ"`). Auditing all `480` `controlled_preferred` and `480` `greedy` runs on New-160 ([phase36_failure_taxonomy.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_failure_taxonomy.json)) establishes the true mutually exclusive failure distribution:

### 2.1 New-160 (`160` prompts/model) Primary Mutually Exclusive Breakdown

| Primary Failure Category | `pretrained_v0_2` (`Ctrl`) | `sft_v1` (`Ctrl`) | `sft_v2_1` (`Ctrl`) | `sft_v1` (`Greedy`) | `sft_v2_1` (`Greedy`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `partial_valid_incomplete` (`0` exact strict!) | 0 (0.0%) | 2 (1.25%) | 2 (1.25%) | 4 (2.5%) | 3 (1.88%) |
| `wrong_entity_or_math_hallucination` | 1 (0.63%) | 67 (41.88%) | **83 (51.88%)** | 4 (2.5%) | 4 (2.5%) |
| `constraint_or_task_failure` | 1 (0.63%) | 30 (18.75%) | **35 (21.88%)** | 2 (1.25%) | 0 (0.0%) |
| `prompt_echo_and_drift` | 0 (0.0%) | 21 (13.13%) | **21 (13.13%)** | 33 (20.63%) | **39 (24.38%)** |
| `template_boilerplate_mimicry` | 0 (0.0%) | 22 (13.75%) | **11 (6.88%)** | 9 (5.63%) | 0 primary (`6` co-occurring TE) |
| `premature_short_cutoff` (`<12` tok + EOS) | 0 (0.0%) | 18 (11.25%) | **8 (5.00%)** | 16 (10.0%) | 9 (5.63%) |
| `unstructured_corpus_continuation` | **158 (98.75%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `degenerate_loop` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 92 (57.5%) | **105 (65.63%)** (`106` sec) |

- **What shifted from Base -> SFT v1 -> SFT v2.1:** `pretrained_v0_2` fails `98.75%` of the time simply because it never leaves article-continuation mode (`157/160` hit `max_tokens=96` without EOS; `28` emit raw `\nA:`/`(Don't Miss!)` tags; `35` mix scripts). SFT shifts almost all outputs into clean assistant register (`0/160` unstructured leaks), reducing template mimicry (`22 -> 11`) and premature cutoffs (`18 -> 8`), so the dominant observable error becomes **fluent, EOS-terminated semantic hallucination** (`83` QA/math/reasoning/MT + `35` instruction/chat = `118/160`, **`73.75%`**) alongside **`40` co-occurring prompt-echo hallucinations** (`21` primary + `19` secondary).
- **Phase 27 (`48` prompts):** Under `controlled_preferred`, `pretrained_v0_2` was `48/48` unstructured continuation; `sft_v1` had `18` constraint, `11` hallucination, `10` template (`9` Hindi `दिल्ली/द`, `2` Tamil `விடை`), `6` premature cutoff; `sft_v2_1` shifted to `25` constraint, `9` template (`6` Hindi `दिल्ली` on seed 42, `4` `Final answer:`), `8` hallucination, `3` prompt echo, `1` premature cutoff, `2` partial valid.

---

## 3. Code & Pipeline Forensics: Verified BPE Boundary Bug vs. Clean Model Core

Inspection of every architectural and training file ([phase36_architecture_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_architecture_audit.json), [phase36_training_objective_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_training_objective_audit.json)) verified:

### 3.1 Core Model & Trainer Implementation Are Clean
- `CausalSelfAttention` (`orbit/model/attention.py`): lower-triangular `causal_mask`, `key_keep | eye` avoids all-masked `-inf` rows/NaNs, float32 softmax, `d_head=64` (`6` heads × `6` layers × `d_model=384`).
- `ORBITModel` (`orbit/model/orbit_model.py`): Pre-Norm `ORBITLayerNorm` in FP32, GPT-2 residual projection scaling, exact weight tying (`lm_head.weight = token_embedding.embedding.weight`), valid `ignore_index=-100` shifted cross-entropy.
- `ORBITTrainer` (`orbit/training/trainer.py`): exact valid-token-weighted backward accumulation across accumulation windows.
- `SFTDataset` (`orbit/training/sft_dataset.py`): exact shifted target construction (`input_ids = full_ids[:-1]`, `target_ids = full_ids[1:]` with `-100` over prompt & padding tokens) and zero sequence truncation (`0/15,564` truncated or dropped turns in `sft_v2_1`).

### 3.2 Critical Uncovered Pipeline Bug #1: Leading-Space BPE Boundary Split & Multi-Turn Skew
`ORBITTokenizer` ([byte_encoder.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/tokenizer/byte_encoder.py)) merges a leading ASCII space (`' '`) onto the following `WORD`/`NUM` token (GPT-2 style: `" Six"` = `[390, 1617]`, `" 6"` = `[1182]`, `" श"` = `[637]`, `" ప"` = `[396]`, `" உ"` = `[676]`). However:
1. `encode_sft_turns()` encodes `prompt_str = "U: ...\nA: "` (producing trailing standalone space token `id=36`) **separately** from `a_text`. Consequently, **100% of SFT assistant turns begin with unspaced subwords** (`"S"` `[87]`, `"6"` `[58]`, `"श"` `[725]`, `"ప"` `[508]`, `"உ"` `[4083]`).
2. **Empirical Proof (`probe2`):** In `pretrained_v0_2`, after trailing standalone space `id=36`, >65–75% of probability mass collapses onto quotes/parens (`"`, `“`, `(`, `'`), because standalone `36` before unspaced words almost never occurs in pretraining! Simply moving `' '` across the boundary (`"\nA:"` -> predicting spaced words) immediately restores pretraining word/number distributions in **all 4 languages**, raising true target first-token probabilities by **`15.5×`** (EN `"6"`), **`61.7×`** (`sft_v2_1` `"27"`), **`82×`** (HI `"आठ"`), and **`86×`** (TE `"7"`), while eliminating the rank-#3 partial UTF-8 byte `[261]` prior in Telugu `p35_te_fact_1`.
3. **Training-vs-Inference Multi-Turn Divergence:** During multi-turn inference, `ORBITInference` (`engine.py`) calls `tokenizer.encode()` on the **joined string** `"U: u1\nA: a1<|eos|>\nU: u2\nA: "`. Unlike `SFTDataset`, this merges `' '` onto Turn-1 assistant word 0 (`turn1_inf_vs_sft_prefix_exact_match == False` across **all 4 languages**), creating `KL = 0.0760` and **flipping `8/16` (`50%`) of Turn-2 argmax predictions in `sft_v2_1`** (`7/16` in `sft_v1`).

---

## 4. Dataset, Supervision Objective & Training Dynamics Audit

Auditing all `21,600` (`sft_v1`) and `15,564` (`sft_v2_1`) training rows alongside raw pretraining/SFT logs ([phase36_dataset_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_dataset_audit.json), [phase36_training_objective_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_training_objective_audit.json)) reveals why Phase 34 improved style without unlocking reasoning:

| Metric (Training Split) | `sft_v1` (`processed_v2`) | `sft_v2_1` (`processed`) | Key Diagnostic Implication |
| :--- | ---: | ---: | :--- |
| Total Examples / Epochs / Steps | `21,600` / `3` / `2,025` | `15,564` / `3` / `1,461` | Conservative `lr=3e-5` yielded small `3.72%` (`v2.1`) and `4.53%` (`v1`) weight drift |
| Supervised / Masked Token Split | `52.11%` / `47.89%` | `64.89%` / `35.11%` | Better token efficiency, still `100%` terminated by `<|eos|>` (`1.30%` of supervised loss) |
| Short Responses `<=15` Tokens (TE / TA) | `46.93%` / `43.69%` | **`8.51%` / `5.37%`** | Explains `sft_v2_1`'s drop in Q&A premature cutoffs (`11.25% -> 5.00%`) |
| Extractive Prompt-Copy QA (`match%`) | `16.53%` (`34.44%` TE) | **`3.78%`** (`588` rows) | Curation removed extractive span-copy dominance, reducing `2.9667 -> 2.9614` cleanly |
| Examples with Any Equation (`=,+,-,*`) | `561` (`2.60%`) | **`897` (`5.76%`)** | Over 94% of SFT teaches non-computational conversational prose/facts |
| Programmatic Math + MT State Supervision | `~0%` (`16` heuristic) | `597` rows (**`1.69%` tokens**) | `22,501 / 1,327,953` tokens; overshadowed 58:1 by general text and `6,200:1` by pretraining |
| Native Human Multi-Turn (EN / HI / TE / TA) | `199 / 0 / 0 / 0` | **`270 / 0 / 0 / 0`** | **Zero native human multi-turn examples** in Hindi, Telugu, or Tamil (`1,122` MT OASST1) |
| Hindi Machine-Translation Dependence | High | **`75.64%`** (`2,984 / 3,945`) | Only `15.77%` (`622`) native human Hindi; `194` XQuAD human-translated |

### 4.1 Direct Provenance of `sft_v2_1` Regressions
- **Telugu `"శీర్షిక:"` (`5/40` ctrl, `6/40` greedy):** `aya_coll_telugu_jokes_te` contributes `286` examples (`35,331` tokens) prefixed with `"శీర్షిక:"`, pushing `sft_v2_1` step-0 probability of `"శీర్షిక"` from `0.000011` (`pretrained`, rank 1239) -> `0.009897` (`sft_v1`, rank 27) -> **`0.048655`** (`sft_v2_1`, rank 7, max `0.1534`, **`4,423×` increase**).
- **English `"Final answer:"` (`5/160` New-160, `4/48` P27):** `gsm8k_en` provides only `164` examples (`1.09%` of tokens), `100%` ending in `"Final answer:"`. A 13.82M model cannot execute 4–6 step arithmetic derivations, so it memorizes the `"Final answer: <wrong_num>"` surface frame (`888×` higher step-0 `"Final"` prob) and leaks it cross-lingually into Telugu `p35_te_arith_5`.
- **Training Trajectory & Pretraining Ratio:** Base `pretrained_v0_2` saw `33,471` total steps (`3` epochs × `83,172,859` raw tokens = `~249.5M` token passes; val loss `3.4517`). `sft_v2_1` ran only `3.98M` supervised token passes (`1.60%` of pretraining exposure) at `lr=3e-5`, changing FFN weights by just `3.62%` and attention weights by `3.50%`. Meanwhile `val_loss` was still decreasing smoothly (`3.3518 -> 3.0998 -> 2.9614` at step 1461) without overfitting.

---

## 5. Multilingual, Multi-Turn & Decoding Root Causes

### 5.1 Asymmetric 8K Tokenizer & Script Squeeze ([phase36_multilingual_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_multilingual_analysis.json))
- **50.44% English Dominance:** The 8,000-token shared BPE allocates `4,035` tokens (`50.44%`) to Latin vs `1,430` (`17.88%`) Devanagari, `1,180` (`14.75%`) Telugu, `970` (`12.12%`) Tamil, `149` digits, and `146` partial UTF-8 bytes.
- **1.72× Tokenization Penalty on Indic Scripts:** Prompt fertility on New-160 is `1.73` tok/word in EN vs `1.922` HI, `2.82` TA, and **`2.97` TE** — forcing Telugu and Tamil into ~1.6–1.7× deeper subword fragmentation per word and consuming more representation steps inside `d_model=384, n_layers=6`.

### 5.2 Decoding Interaction & Side Effects ([phase36_decoding_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_decoding_analysis.json))
- **Why `greedy` Collapses (`100%` Base, `66.25%` `sft_v2_1`):** Step-by-step entropy traces show `pretrained_v0_2` entropy drops `3.83 -> 1.52` within steps 7–22 into self-reinforcing loops; `sft_v2_1` slows entropy decay (`2.65 -> 1.80`) but still enters trigram cycles around steps 10–28 in `9/16` traced runs (plus `'‘‘‘‘'` collapse in 3 TE greedy outputs).
- **Exact Byte-Level Proof of `"गौरतామి"` (`p35_hi_fact_6`) & `"250 É."` (`p35_te_arith_7`):**
  - In `p35_hi_fact_6`, after emitting `"गौरतलब है कि, गौरत"`, `sft_v2_1` assigned **`0.99998`** probability to `'लब'` (`id=5082`). Because `[1820 ('ौर'), 344 ('त'), 5082 ('लब')]` had already appeared, **`no_repeat_ngram_size=3` hard-masked `5082`**, renormalizing the `0.00002` residual tail by ~50,000× and sampling rank-9 Telugu subword **`6138 ('ామి')`** (`"गौरतామి"`). (Separately, `7` TE/TA training rows also contain minor Devanagari characters like `'सुगंध'`, contributing trace cross-script noise).
  - In `p35_te_arith_7`, the shared 8K tokenizer splits `'×'` into `[199 (0xC3), 155 (0x97)]` and `'÷'` into `[199, 187]`. After writing `"300 × 10"`, predicting `" "` + lead byte `199` again triggered **`no_repeat_ngram_size=3` on `[36, 199, 155]`**, blocking `155` (`'×'`) and forcing `141` (`0x89`) — turning `'×'` into Latin-1 **`'É'` (`[199, 141]`)**!
- **Why Phase 26 Incomplete Continuations Over-Stop (`21.25%` `<8` tok):** Zero SFT training records lack trailing `<|eos|>`. On `p26` incomplete clauses (`te_reas_1`, `ta_gk_1`, `en_reas_3`), `sft_v2_1` drives `max P(eos)` to **`0.236–0.459` (rank #1)** by step 5–8 (vs `0.00003–0.0006` rank #128–552 in pretrained).

### 5.3 Multi-Turn Attention & Computation Failure ([phase36_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_multiturn_analysis.json))
- Forward-pass attention probes across all `16` New-160 multi-turn dialogues (`3` models) show Layers `L2`/`L3` allocate **`73.08%` / `61.54%`** attention to `final_prefix` (`\nA: `), while Layers `L4`/`L5` **do** retrieve Turn 1 (`24.2–28.7%` to `turn1_asst`, `26.5–31.0%` to `turn1_user`, raising `KL(full||turn2_only) = 0.1616` and changing `10/16` argmax words).
- Consequently, ORBIT-LLM **can copy/continue Turn-1 topical nouns** (`"మా తమ్ముడు... వయోలిన్"`, `"தண்ணீர்... பாக்டீரியா"`), **but fails every numerical state update (`0/16`)**: expected Turn-2 numerical tokens stay near noise (`"28"` prob `0.000333` rank 120; `"165"` prob `0.000219` rank 173; `"24"` prob `0.000318` rank 106; `"18"` prob `0.000363` rank 79) due to (1) Step-0 trailing-space BPE mismatch, (2) `8/16` multi-turn encoding skew, (3) `1.06%` programmatic MT training share, and (4) only `10.65M` non-embedding parameters across 4 scripts.

---

## 6. Architecture, Parameter Budget & Checkpoint Progression Audit

From [phase36_checkpoint_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_checkpoint_comparison.json):
- **Parameter Allocation (`13,817,856` total):** `token_embedding` (`8000 × 384`) uses **`3,072,000` (`22.23%`)**; `positional_encoding` uses `98,304` (`0.71%`); all `6` Transformer layers total **`10,646,784` (`77.05%`)**.
- **Capacity Ceiling Evidence:** Asking `10.65M` non-embedding parameters (`d_model=384, n_layers=6`) to serve simultaneously as a quadrilingual factual encyclopedia (`EN/HI/TE/TA`), arithmetic ALU, logic reasoner, and stateful dialogue tracker exceeds realistic small-LM capacity. Zero-shot factual recall and compositional multi-step math require substantially deeper/wider representations (`>=50M–150M+` parameters) and balanced vocabulary (`16K–24K`) — *once* pipeline bugs are resolved.

---

## 7. Protected Asset Verification Summary

Full post-audit verification ([phase36_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_protected_asset_verification.json)):
- **Immutable Baseline Files (`371` files verified pre = post):** `0` missing, `0` SHA-256 or byte mismatches.
- **Checkpoints (`3/3` identical SHA-256):** `pretrained_v0_2` (`2cb37978945b...`), `sft_v1` (`e717a1dfcdd6...`), `sft_v2_1` (`0c05f0c5505b...`).
- **Locked New-160 Benchmark (`phase35_new_benchmark_160.json`):** `af051dd5a47ac889ce50317f3f54b715e94853641a0afe33a02f40bad51b13ff` intact.
- **ORBIT-LLM Git Repository:** Clean (`HEAD 138d2e05dfc1d5b813f8365b8303f600bd0b0309`, `git status --short == ""`).

---

## 8. Final Phase 36 Conclusions

### 1. Overall Phase 36 Verdict
**`CONDITIONAL PASS`** — The read-only Phase 36 root cause audit completed with `100%` protected-asset integrity (`371/371` files intact, `12/12` deliverables verified) and confirms the core Transformer math/masking/trainer implementation is defect-free (`PASS`). However, pipeline readiness **critically requires fixing** a confirmed tokenization boundary bug (`SFTDataset` `' '` split & multi-turn inference skew), cleaning residual dataset template leaks, and protecting partial UTF-8 byte tokens during `no_repeat_ngram_size=3` decoding before authorizing further training or capacity scaling.

### 2. Top 5 Root Causes Ranked by Evidence Strength
1. **Quadrilingual Capacity & Asymmetric 8K Tokenizer Squeeze (`High`):** Only `10.65M` non-embedding parameters (`6` layers, `d_model=384`) carry 4 unrelated scripts (`50.4%` EN / `12.1%` TA / `14.8%` TE), with `1.72×` token fertility loss in Telugu (`2.97 tok/word`) and unmerged byte-split math symbols (`×`, `÷`). Directly limits closed-book recall, compositional reasoning, and numeric arithmetic (`0/160`).
2. **`SFTDataset` Leading-Space BPE Split & Multi-Turn Tokenization Divergence (`High` — Confirmed Code + Empirical Logit Bug):** Splitting `"\nA: "` (`id=36`) from `a_text` puts EVERY Step-0 assistant prediction into unspaced pretraining-rare tokens (crushing target numeric/word priors by `15.5×–86×`), while monolithic multi-turn inference tokenization flips **`8/16` (`50%`)** of Turn-2 argmax tokens (`KL=0.0760`).
3. **SFT Supervision Composition & Residual Template Poisoning (`High` — Confirmed Logit + Corpus Audit):** Reasoning (`5.76%` equations) and programmatic MT state updates (`1.69%` tokens) are starved; zero native human HI/TE/TA multi-turn data and `75.64%` Hindi MT dependence remain; `286` `aya_coll_telugu_jokes_te` rows boosted `"శీర్షిక"` prior `4,423×` (`5/40` leaks) and `164` `gsm8k_en` rows leaked `"Final answer:"` (`888×` prior boost).
4. **Decoding Heuristic Side Effects & EOS Over-Conditioning (`High` — Confirmed Byte-Level + Trajectory Proof):** `no_repeat_ngram_size=3` + `rep_pen=1.15` mask greedy collapse (`66.25%`) at the price of amplifying rank-9 Telugu tail `"ామి"` when `0.99998` `"लब"` is blocked (`"గౌరతామి"`) and blocking byte `155` of `[36, 199, 155]` (`× -> É` in `"250 É."`). Universal `<|eos|>` SFT termination drives `0.24–0.46` rank-1 EOS spikes at steps `5–8` on incomplete Phase 26 passages (`21.25%`).
5. **Conservative SFT Adaptation Budget & Substring Scorer Blindness (`High`):** `lr=3e-5` over `3` epochs shifted weights only `3.72%` (`3.98M` vs `~249.5M` pretraining token passes) with still-decreasing `val_loss`, while substring `auto_exact_answer_hits` (`18/116`) masked `0/160` semantic truth under digit/word-prefix collisions.

### 3. Should the Current Architecture Be Retained?
**Retain temporarily for one clean pipeline-fix verification cycle; scale afterward for real semantic competence.** The PyTorch code (`CausalSelfAttention`, weight tying, Pre-Norm, masking) is sound and verified bug-free, making it an ideal fast (~10-minute) validation vehicle on RTX 3050 (`865 MB` VRAM) to prove that fixing the BPE split, dataset templates, and decoding safeguards measurably improves accuracy cleanly. For downstream zero-shot factual QA and reliable multilingual reasoning across EN/HI/TE/TA, however, **`13.82M` / `8K` must eventually be scaled** (targeted balanced `16K–24K` tokenizer + larger depth/width within 6GB VRAM via accumulation/checkpointing + extended pretraining).

### 4. Is Another SFT Run on the Current `13.82M` Model Justified?
**Yes — ONLY ONCE, strictly AFTER executing P0 (BPE space-boundary & multi-turn unification), P1 (`శీర్షిక:` / `Final answer:` / residual noise purge), P2 (reasoning/constraint/continuation rebalancing), and P3 (byte-safe `no_repeat_ngram` + tuned SFT LR/epochs), initialized cleanly from `pretrained_v0_2`.** Running another SFT pass on the current broken `"A: "` token boundary or unchanged `sft_v2_1` dataset is **NOT justified**.

### 5. Exact Recommended Next Phase and Objective
**Recommended Next Phase:** **Phase 37 — Pipeline Bug Fixes, Tokenizer-Boundary Alignment, & Clean `sft_v2_2` Remediation (Zero Training Until Verified)**.  
**Objective:** (1) Fix leading-space SFT/inference tokenization alignment (`"\nA:"` + `" "`-merged targets, 100% single- and multi-turn parity tests), (2) add UTF-8 byte-token protection & peak-confidence safety to `apply_no_repeat_ngram_blocking`, (3) upgrade automated benchmark scorers with Unicode word boundaries & prompt-echo filters, and (4) construct `sft_v2_2` purging residual `శీర్షిక:` / `gsm8k_en Final answer:` leaks while adding continuation negatives and clean localized reasoning/multi-turn balance before an isolated Stage-2 verification SFT run (`Phase 38`).

### 6. Remaining Uncertainties Requiring Controlled Experimentation
1. How much **measurable strict accuracy** on simple 1-step arithmetic, extractive/non-extractive contextual QA, and 2-turn state tracking can be unlocked at `13.82M` params once P0 (`15.5×–86×` target first-token boost & eliminating `50%` MT argmax flips), P1–P2 data rebalancing, and tuned `lr`/epochs (`>3.72%` drift) are tested cleanly from `pretrained_v0_2` — versus how sharply the `10.65M` non-embedding ceiling caps factual QA and multi-step reasoning.
2. What exact mixture ratio of SFT vs pretraining continuation replay eliminates Phase 26 `<8`-token over-stopping without degrading New-160 Q&A `86.88%` EOS completion.
3. Whether unlikelihood / contrastive repetition training reduces `greedy` looping enough to remove or relax `no_repeat_ngram_size=3`.

---

## Appendix — Deliverable Index (`C:\orbit_runs\sft_v2_1\phase36_analysis\`)

- [phase36_root_cause_report.md](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_root_cause_report.md)
- [phase36_recommendations.md](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_recommendations.md)
- [phase36_failure_taxonomy.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_failure_taxonomy.json)
- [phase36_dataset_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_dataset_audit.json)
- [phase36_training_objective_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_training_objective_audit.json)
- [phase36_multilingual_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_multilingual_analysis.json)
- [phase36_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_multiturn_analysis.json)
- [phase36_decoding_analysis.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_decoding_analysis.json)
- [phase36_architecture_audit.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_architecture_audit.json)
- [phase36_checkpoint_comparison.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_checkpoint_comparison.json)
- [phase36_protected_asset_verification.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_protected_asset_verification.json)
- [phase36_final_verification.json](file:///C:/orbit_runs/sft_v2_1/phase36_analysis/phase36_final_verification.json)
