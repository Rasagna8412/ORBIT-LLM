# Phase 24 — ORBIT-LLM v0.1 vs v0.2 Controlled Generation Evaluation

## 1. Checkpoint & Integrity Verification

Both checkpoints were loaded independently through `verify_checkpoint_integrity` and `load_model_bundle` + `ORBITInference` on `cuda:0` (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Windows 11, Python 3.14.3, PyTorch `2.14.1+cu126`), using identical tokenizer `checkpoints/tokenizer_production_v1` and `configs/model_config.json`:

| Property | Baseline (`v0.1`) | Stage-2 Best (`v0.2`) |
|---|---|---|
| **Checkpoint Path** | `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt` | `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` |
| **SHA-256** | `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b` | `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8` |
| **Step / Epoch** | Step `11,157` / Epoch `0` | Step `22,314` / Epoch `2` |
| **Architecture** | `6` layers, `6` heads, `d_model=384`, `d_ff=1536`, `context_length=256`, `gelu`, `layernorm`, `learned` pos, `tie_word_embeddings=True` | Identical (`identical_architecture_verified = true`) |
| **Parameters / Vocab** | `13,817,856` params, `vocab_size = 8000` (tokenizer `8000`) | `13,817,856` params, `vocab_size = 8000` (tokenizer `8000`) |
| **NaN / Inf Parameters** | `0` NaN / `0` Inf | `0` NaN / `0` Inf |

- **Immutability Audit:** `53` protected files (both checkpoints, `v0.2 latest`, `tokenizer_production_v1`, `configs/`, `orbit/model/`, `orbit/generation/`, `orbit/inference/`, `data/tokenized/training/`, `data/tokenized/validation/`, and prior Phase 18/19/20/21/23 reports) had **`0` SHA-256 mismatches** after all generation runs.

---

## 2. Evaluation Design & Config D Limitation

### Controlled Multilingual Prompt Suite
- **40 fresh prompts** (`10` per language across `en`, `hi`, `te`, `ta`; `2` prompts per category across `general_knowledge`, `simple_explanation`, `short_description`, `basic_reasoning`, and `passage_continuation`).
- Screened against all `68,385` training (`64,966`) and validation (`3,419`) JSONL documents: **`0` prompt matches found** (`17` to `40` BOS+text tokens per prompt; `max_new_tokens = 96`, well within `context_length = 256`).

### Decoding Configurations (`seed = 42`, `max_new_tokens = 96`, `stop_on_eos = True`)

| Config ID | Label | Parameters | Execution Status |
|---|---|---|---|
| `A_greedy` | Greedy | `strategy="greedy"`, `temperature=1.0`, `top_k=0`, `top_p=1.0` | Evaluated (`40` prompts × `2` models = `80` runs) |
| `B_balanced` | Balanced | `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9` | Evaluated (`40` prompts × `2` models = `80` runs) |
| `C_nucleus` | Nucleus sampling | `strategy="top_p"`, `temperature=0.8`, `top_k=0`, `top_p=0.92` | Evaluated (`40` prompts × `2` models = `80` runs) |
| `D_repetition_controlled` | Repetition-controlled | `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15` | **NOT IMPLEMENTED — Not Simulated** |

**Explicit Config D Limitation:** Neither `orbit/generation/sampler.py` (`sample_next_token`), `orbit/generation/generator.py` (`GenerationConfig`), `orbit/inference/engine.py` (`ORBITInference`), nor `configs/generation_config.json` implements or accepts `repetition_penalty`. Following Phase 24 protocol (*"If repetition_penalty is not implemented, do not silently simulate it. Report the limitation."*), Config D was not silently simulated with a custom decoding wrapper. Total native runs executed: **`240`** (`120` per model).

---

## 3. Overall Quantitative Comparison (`120` runs per model)

| Metric | v0.1 Baseline | v0.2 Stage-2 | Delta (`v0.2 - v0.1`) |
|---|---:|---:|---:|
| **Mean Latency (s)** | `1.9817` | `1.7710` | **`-0.2107`** |
| **Mean Throughput (tok/s)** | `48.84` | `57.02` | **`+8.18`** |
| **Mean Tokens Generated** | `96.00` | `96.00` | `0.00` |
| **EOS Stops / Premature EOS** | `0 / 120` (`0.0%`) / `0` | `0 / 120` (`0.0%`) / `0` | `0.0%` |
| **Empty Outputs / Special-Token Leakage** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Distinct-1** | `0.4355` | `0.4236` | `-0.0119` |
| **Distinct-2** | `0.5521` | `0.5355` | `-0.0166` |
| **Distinct-3** | `0.6060` | `0.5856` | `-0.0204` |
| **Trigram Repetition Rate (`1 - D3`)** | `0.3940` | `0.4144` | `+0.0204` |
| **Mean Max Repeated Seq Length (tok)** | `18.65` | `19.37` | `+0.72` |
| **Repetitive Loop Runs** | `45 / 120` (`37.50%`) | `44 / 120` (`36.67%`) | `-0.83 pp` |
| **Replacement Char `\ufffd` (Interior / Trailing)** | `0` / `1` | **`0` / `0`** | `0` / **`-1`** |
| **Mean Expected Primary Script (%)** | `99.14%` | **`100.00%`** | **`+0.86 pp`** |
| **Language Mixing Count (>=5% other script)** | `0` | `0` | `0` |

---

## 4. Per-Language Comparison (`30` runs per language per model)

| Language | Model | Latency (s) | Tok/s | Distinct-1 | Distinct-2 | Distinct-3 | 3-gram Rep | Mean Max Rep Len | Loops (%) | Expected Script (%) | `\ufffd` (Int/Trail) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **English (`en`)** | `v0.1` | 2.0012 | 48.38 | 0.4195 | 0.5677 | 0.6333 | 0.3667 | 16.23 | 9/30 (30.00%) | 100.00% | 0 / 0 |
| **English (`en`)** | `v0.2` | 1.9437 | 50.49 | 0.4135 | 0.5551 | 0.6110 | 0.3890 | 17.70 | 9/30 (30.00%) | 100.00% | 0 / 0 |
| **Hindi (`hi`)** | `v0.1` | 1.9363 | 50.00 | 0.4684 | 0.5905 | 0.6482 | 0.3518 | 17.37 | 8/30 (26.67%) | 100.00% | 0 / 0 |
| **Hindi (`hi`)** | `v0.2` | 1.6824 | 60.04 | 0.4229 | 0.5356 | 0.5900 | 0.4100 | 18.50 | **12/30 (40.00%)** | 100.00% | 0 / 0 |
| **Telugu (`te`)** | `v0.1` | 2.0009 | 48.43 | 0.4425 | 0.5531 | 0.6004 | 0.3996 | 18.80 | 13/30 (43.33%) | 96.67% | 0 / 1 |
| **Telugu (`te`)** | `v0.2` | 1.7003 | 60.47 | 0.4233 | 0.5207 | 0.5652 | 0.4348 | 20.13 | 13/30 (43.33%) | **100.00%** | **0 / 0** |
| **Tamil (`ta`)** | `v0.1` | 1.9885 | 48.53 | 0.4115 | 0.4972 | 0.5418 | 0.4582 | 22.20 | 15/30 (50.00%) | 99.89% | 0 / 0 |
| **Tamil (`ta`)** | `v0.2` | 1.7576 | 57.09 | **0.4348** | **0.5308** | **0.5762** | **0.4238** | **21.13** | **10/30 (33.33%)** | **100.00%** | 0 / 0 |

---

## 5. Per-Decoding-Strategy Comparison (`40` runs per strategy per model)

| Strategy | Model | Latency (s) | Tok/s | Distinct-1 | Distinct-2 | Distinct-3 | 3-gram Rep | Mean Max Rep Len | Loops (%) | Expected Script (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_greedy`** | `v0.1` | 1.8841 | 51.50 | 0.1203 | 0.1316 | 0.1386 | 0.8614 | 41.70 | 33/40 (82.50%) | 97.50% |
| **`A_greedy`** | `v0.2` | 1.8161 | 53.06 | 0.1245 | 0.1363 | 0.1439 | 0.8561 | 41.10 | 34/40 (85.00%) | **100.00%** |
| **`B_balanced`** | `v0.1` | 2.0308 | 47.40 | 0.5260 | 0.6873 | 0.7724 | 0.2276 | 8.82 | 8/40 (20.00%) | 100.00% |
| **`B_balanced`** | `v0.2` | 2.1230 | 45.39 | 0.5231 | 0.6780 | 0.7568 | 0.2432 | 9.68 | **7/40 (17.50%)** | 100.00% |
| **`C_nucleus`** | `v0.1` | 2.0303 | 47.61 | 0.6600 | 0.8376 | 0.9069 | 0.0931 | 5.42 | 4/40 (10.00%) | 99.92% |
| **`C_nucleus`** | `v0.2` | 1.3740 | 72.62 | 0.6234 | 0.7923 | 0.8561 | 0.1439 | 7.33 | **3/40 (7.50%)** | **100.00%** |
| **`D_repetition_controlled`** | Both | — | — | — | — | — | — | — | — | *Not Implemented* |

### Loop Breakdown by Language × Config (`loops / 10`)

| Language | `A_greedy` (v0.1 → v0.2) | `B_balanced` (v0.1 → v0.2) | `C_nucleus` (v0.1 → v0.2) |
|---|---:|---:|---:|
| **English** | `6/10` → `7/10` | `2/10` → `2/10` | `1/10` → **`0/10`** |
| **Hindi** | `7/10` → `10/10` | `1/10` → `1/10` | `0/10` → `1/10` |
| **Telugu** | `10/10` → `9/10` | `1/10` → `3/10` | `2/10` → **`1/10`** |
| **Tamil** | `10/10` → `8/10` | **`4/10` → `1/10`** | `1/10` → `1/10` |

---

## 6. Qualitative Evaluation (From Actual Sample Inspection)

### Key Scientific Finding: `val_loss` vs `Distinct-n` vs Text Quality
In Phase 23, full validation perplexity improved cleanly across every language (`38.9432 → 31.5538`, `-18.97%`). Yet overall `Distinct-3` under stochastic decoding decreased slightly (`0.6060 → 0.5856`), particularly in Hindi (`0.6482 → 0.5900`). Inspecting the actual strings explains why:
1. **Why v0.1 showed higher Distinct-n in some runs:** v0.1 had flatter logits and frequently emitted noisy out-of-vocabulary pseudo-word blends (e.g., `'hasisle'`, `'haspicular'`, `'hasis'`, `बाइब्रेरी`, `सेबसाइट`, `ప్లేడ్కొండ`), inflating unique n-gram counts without semantic meaning.
2. **Why sharper logits in v0.2 helped locally yet worsened certain loops:** With lower cross-entropy, v0.2 produces more recognizable real words, cleaner local continuations, and **`100.00%`** script purity (`0` `\ufffd` chars vs `1` trailing byte truncation in v0.1 `te_gk_1 / B_balanced`; no dot collapse like v0.1 `te_desc_2 / A_greedy`). However, without an inference `repetition_penalty`, sharper probabilities lock more strongly onto frequent high-probability words/phrases when an early token repeats (`hi_gk_1 / B_balanced`: `"हमें हमें हमें..."`), pushing Hindi loop counts up (`8 → 12`).

### Dimension-by-Dimension Assessment
- **Grammatical quality:** Both v0.1 and v0.2 maintain valid script morphology and surface phrase structure on the first ~10–20 generated tokens. Beyond ~1–2 sentences, grammatical agreement, verb endings, and prepositional/postpositional roles break down frequently in all four languages.
- **Semantic coherence & Basic reasoning:** Neither model sustains multi-sentence logic or answers arithmetic/causal reasoning prompts (`9 AM + 3h`, `10 - 4` apples, `8 - 3` mangoes, `12 - 5` fruits all fail semantically in both v0.1 and v0.2). Noticeable improvement occurs mostly on the immediate 1–5 tokens (`en_gk_1`: v0.1 `"the world"` vs v0.2 `"the Sun"`).
- **Topic consistency & Corpus boilerplate bleed:** After ~15–30 tokens, both models drift sharply toward Wikipedia/news formatting priors (e.g., Hindi `"बाहरी कड़ियाँ"` / `"सन्दर्भ"`, Telugu film credit patterns `"సంగీతం:"`, Tamil news/case templates `"வழக்குப்பதிவு செய்துள்ளதாக தகவல்கள் தெரிவிக்கப்பட்டுள்ளது"`).
- **Language-specific observations:**
  - **English:** v0.2 stays on-domain slightly better locally (`en_gk_1` `"the Sun"`, `en_exp_1` uses `"house"` / `"natural resources"` instead of v0.1 `'haspicular'`, and `C_nucleus` achieved `0/10` loops). Multi-sentence coherence still fails.
  - **Hindi:** Largest regression in repetition (`loops 26.67% → 40.00%`), with catastrophic greedy/top-p token repetition in isolated runs (`hi_gk_1 / B_balanced` repeating `"हमें"`, `hi_exp_1 / C_nucleus` repeating `"उपन्यास"`).
  - **Telugu:** Fixed two severe v0.1 defects — eliminated v0.1's `A_greedy` `te_desc_2` 96-dot collapse (`'...'`) and `B_balanced` `te_gk_1` trailing `\ufffd`, reaching `100.00%` Telugu script integrity — while `B_balanced` loops rose (`1/10 → 3/10`).
  - **Tamil:** Clearest Stage-2 generation gain overall — loop rate dropped from `50.00%` to `33.33%` (`B_balanced` `40% → 10%`), `Distinct-3` increased `0.5418 → 0.5762`, and prompts like `ta_exp_1` (`B_balanced`) and `ta_reas_2` (`B_balanced`) escaped v0.1's immediate degenerate word loops (`ரெயர்ஸ் ரெயர்ஸ்...`), though factual accuracy remains absent.

---

## 7. Representative Examples & Failure Cases (Verbatim)

### Improvements in `v0.2` over `v0.1`
1. **Immediate context & subword cleanup (`en_gk_1` / `A_greedy` & `B_balanced`):**
   - Prompt: `The solar system consists of the Sun and the planets that orbit around`
   - `v0.1` (`B_balanced`, `D3=0.4362`): `" the world. This means that the Sun is a 'hasisle of the Sun's sun..."` (wrong completion `'world'` + pseudo-word `'hasisle'`)
   - `v0.2` (`B_balanced`, `D3=0.6809`): `" the Sun. This system is the most important \"study-friendly planet\"."` (correct opening token `'the Sun'`, though still degrades later)
2. **Elimination of `0%` script dot collapse (`te_desc_2` / `A_greedy`):**
   - Prompt: `సాయంత్రం వేళ సముద్ర తీరంలో అస్తమిస్తున్న సూర్యుని ఎర్రటి కిరణాలు నీటిపై పడి`
   - `v0.1` (`A_greedy`, `D3=0.0106`): `'................................................................................................'` (`0.0%` Telugu script)
   - `v0.2` (`A_greedy`, `D3=0.2340`): `', సూర్యుని తీరంలో అస్తమవుతుంది.\nసాయంత్రం వేళలో అస్తమవుతుంది...'` (valid Telugu script, though still repeats across newlines)
3. **Elimination of Tamil lexical collapse (`ta_reas_2` / `B_balanced`):**
   - Prompt: `வானத்தில் கருமேகங்கள் சூழ்ந்து குளிர்ந்த காற்று வேகமாக வீசத் தொடங்கும்போது விரைவில் மழை`
   - `v0.1` (`B_balanced`, `D3=0.1915`): `' ஏற்படுத்துவதில்லை.\nபய்யூனிஸ்டர் ரெயர்ஸ் ரெயர்ஸ் ரெயர்ஸ் ரெயர்ஸ்...'`
   - `v0.2` (`B_balanced`, `D3=0.7766`): `' ஏற்படுத்தியிருந்தாலும், அதனைத் தோன்றினாலும், கருமேகங்கள் சூழ்ந்து கொள்ளும்போது, உங்கள் கருமேகங்கள் சூழ்ந்து வருகின்றன...'`

### Shared & Regression Failure Cases
1. **Severe single-token collapse in `v0.2` (`hi_gk_1` / `B_balanced`, `D3=0.0319`):**
   - Prompt: `सौरमंडल में सूर्य केंद्र में स्थित है और सभी ग्रह उसकी परिक्रमा`
   - `v0.2`: `' और हमें हमें हमें हमें हमें हमें हमें...'` (`max_repeated_seq_len = 47`)
2. **Greedy loop stagnation in both models (`hi_reas_1` / `A_greedy`):**
   - `v0.1`: `' दस सेबसाइट हैं।\nयदि किसी टोकरी में दस सेबसाइट हैं, तो आपके लिए आपके लिए...'`
   - `v0.2`: `' दस सेब खाने के लिए एक सेब खाने के लिए एक सेब खाने के लिए...'`
3. **Arithmetic / reasoning failure across all runs (`en_reas_1`, `hi_reas_1`, `te_reas_1`, `ta_reas_1`):**
   - `en_reas_1` (`v0.2` `B_balanced`): `" on the direction of the clay.\nNetwork and other problems\nConsuming the direction of the direction..."`
4. **Wikipedia / boilerplate drift (`hi_desc_2` / `B_balanced`):**
   - `v0.2`: `"...यह नदी की सीमा पर स्थित एक मस्जिद है।\n\nबाहरी कड़ियाँ\n...सन्दर्भ\n...महाराष्ट्र का ज़िला"`
5. **Measurement note on multi-line repetition (`re` regex without `re.DOTALL`):**
   - Because `r'(.{6,60}?)\1{2,}'` matches single lines, cross-newline repetition loops such as `v0.2` `te_desc_2 / A_greedy` (`సాయంత్రం వేళలో అస్తమవుతుంది.\n` repeated `7×`) and `hi_exp_1 / C_nucleus` (`\nउपन्यास\n...`) are flagged accurately by `max_repeated_seq_len` / `max_consecutive_word_repeat`, whereas single-line regex alone undercounts multi-line loops.

---

## 8. Known Limitations & Recommendations for Next Phase

### Known Limitations
1. **No inference-time `repetition_penalty` or `no_repeat_ngram_size`:** Greedy collapses (`85.0%`) and occasional `B_balanced` collapses (`17.5%`) cannot be mitigated natively through `ORBITInference`.
2. **Zero EOS emission (`0 / 240` runs):** Natural prompt continuations always run to `max_new_tokens`.
3. **Capacity ceiling (`13.8M` params, `400 MB` pilot corpus, `ctx=256`):** Sufficient for script/subword fluency and initial phrase priors, insufficient for factual QA, arithmetic/multi-step reasoning, or sustained multi-sentence discourse.

### Recommendations for Phase 25+
1. **Inference & Decoding Upgrade (zero retraining needed):** Add `repetition_penalty` (`1.10–1.20`) and optional `no_repeat_ngram_size` (`3` or `4`) to `sampler.py`, `GenerationConfig`, and `ORBITInference`, then benchmark Config D (`repetition_penalty=1.15`) cleanly on both `v0.1` and `v0.2`.
2. **Data & Pretraining Hygiene:** Filter Wikipedia section boilerplate (`बाहरी कड़ियाँ`, `सन्दर्भ`, film-credit lists, repeated navigation footers) before expanding corpus volume; diagnose Hindi vocabulary fertility / repetitive documents in the Hindi subset.
3. **Scale & Fine-Tuning Roadmap:** Retain `v0.2` (`C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`) strictly as the Stage-2 pretrained baseline for a 13.8M research model; pursue curated instruction/completion SFT or larger corpus/model scaling only after inference repetition controls are validated.
