# Phase 31 — SFT Failure Analysis Report

## FINAL VERDICT: **PASS — Root causes sufficiently investigated**

**Overview**: Every major anomaly identified in Phase 30 (`3/32` exact-answer accuracy, `8/12` Hindi `"दिल्ली"` openings, premature `<12`-token Tamil/Telugu termination, and persistent unpenalized looping) has been traced quantitatively to verified empirical mechanisms across Phase 30 raw outputs, all `21,600` training records in `processed_v2\train.jsonl`, teacher-forced GPU EOS probabilities, step-0 logit/seed diagnostics, and all `100` checkpoint weight tensors. No training, optimization, parameter tuning, dataset modification, or protected-asset alteration occurred (`102 / 102` protected files verified with `0` mismatches in [phase31_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_protected_asset_hashes.json)).

---

## 1. Investigation A — Semantic Instruction Following (`3/32` Raw Hits -> `0/32` Genuine Reasoning)

Source artifact: [phase31_semantic_failure_analysis.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_semantic_failure_analysis.json) (`48` locked Phase 27 items under `controlled_preferred`).

### Observed Outcomes by Category (`sft_v0_2`)
- **Format / EOS Compliance**: `42 / 48` (`87.5%`) terminated naturally on `<|eos|>` inside one clean assistant turn (`0` special-token leaks, `100%` target script).
- **Verifiable Accuracy Audit (`32` items)**: `3 / 32` raw string matches (`sft_en_conv_1`, `sft_hi_reas_1`, `sft_ta_conv_1`), **all `3` audited as lexical echoes or coincidental keyword matches rather than resolved reasoning**:
  - `sft_en_conv_1` matched `"lemons"` inside a hallucinated nutrition list (`"Britchis fruits and lemons that have many of them..."`), without identifying which fruit tastes sourer.
  - `sft_hi_reas_1` matched `"ताजा"` inside `"...ताजा, बृहस्पति और मशीनों की तुलना में सेब निकाला"`, without answering yes/no.
  - `sft_ta_conv_1` matched `"வைகை"` by echoing the preceding assistant turn verbatim (`"காவிரி மற்றும் வைகை ஆகியவை தமிழ்நாட்டில் பாயும் தாமதம் ஆகும்"`).
- **Failure Mode Breakdown across `48` Phase 27 SFT Items**:
  - `prompt_keyword_echo`: `11` | `factual_qa_hallucination`: `8` | `arithmetic_computation_failure`: `8` | `logical_reasoning_failure`: `8` | `conversational_resolution_failure`: `8` | `instruction_constraint_or_content_failure`: `8` | `unrelated_hindi_delhi_prefix_bias`: `8` | `premature_eos_fragment` (`<12` toks): `5` | `lexical_echo_or_question_repeat`: `5` | `partial_topical_keywords_low_coherence`: `4` | `off_topic_or_hallucinated_explanation`: `4`.

### Attribution Across the 7 Root-Cause Dimensions
1. **Model Capacity (`13.82M` params, `6L × 6H × 384d`, `context_length=256`)** *(Primary structural ceiling across all `48` items)*: Pretrained `v0.2 best` itself achieved only `2/32` (`6.25%`) on the identical prompts (`0/8` QA, `0/8` arithmetic). The base model lacks factual world memory and multi-step compositional capacity; SFT updates (~`4.05%` total ΔW) cannot inject facts/arithmetic the pretrained weights do not encode.
2. **Training-Data Composition (`processed_v2\train.jsonl`)** *(Primary driver of QA hallucination & conversational drop in `te`/`ta`)*: `2,434` training rows (`11.27%`, rising to `28.70%` in Telugu `tydiqa_te`) are *extractive reading-comprehension QA* where the answer appears inside an explicit `Context:` passage. Closed-book QA prompts lack passages, causing the model to mimic declarative QA style without factual grounding. Additionally, `te` and `ta` have **`0` multi-turn training dialogues**, directly handicapping conversational follow-up resolution.
3. **Insufficient Arithmetic & Reasoning Supervision**: Only `458 / 21,600` training prompts (`2.12%` total; `117 en`, `134 hi`, `172 te`, `35 ta`) match numeric/arithmetic heuristics, many of which are reading-comprehension entity dates/quantities rather than arithmetic derivation (`0` structured math/step-by-step CoT curriculum).
4. **Response-Format Learning**: SFT predominantly adapted early attention/embedding alignment (`blocks.0.attn.out_proj.weight` `15.71%` ΔW, `'A'` `+7.62%`, `<|eos|>` `+4.10%`) — strongly teaching assistant turn style, short length, and opening headers rather than symbolic reasoning.
5. **Tokenization (`8K` Byte-Level BPE)**: Splits numeric operands/Indic inflections across multiple subwords (`35`/`54` chars per token -> higher context pressure under `256` tokens), particularly reducing Telugu (`mean prompt=84.79` vs `en=60.1`) and Tamil (`52.76` mean response) effective span, though UTF-8 fidelity is `100%`.
6. **Training-Data Quality & Templates**: Hindi `IndicTrans2` translation artifacts (`40` standalone `"द ..."` titles), Tamil quiz templates (`52.0%` `"விடை:"`/`"பதில்:"`), and English Wikipedia/trivia clusters (`58` `"The capital of..."`) condition strong syntactic opening habits over semantic execution.
7. **Generation Behaviour (`seed=42`, `rep_pen=1.15`, `ngram=3`)**: Deterministic `seed=42` collision amplifies specific low-ID starter tokens (causing `8/12` `"दिल्ली"` openings in HI; details below), while `ngram=3` prevents loops without improving factual accuracy (`exact hits`: `3/32` controlled vs `1/32` unpenalized).

---

## 2. Investigation B — Hindi Response Bias (`"दिल्ली"` in `8/12` Phase 27 Outputs)

Source artifact: [phase31_hindi_bias_analysis.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_hindi_bias_analysis.json).

### Empirical Refutation of Naive Corpus-Frequency Hypothesis
- Out of all **`5,400`** Hindi training records in `processed_v2\train.jsonl`, only **`1`** assistant turn starts with `"दिल्ली"` (`aya_dataset_hi`), and only **`18`** mention `"दिल्ली"` anywhere (`12 aya_hi`, `5 dolly_hi`, `1 oasst1_hi`). In `val.jsonl` (`300` HI), **`0`** start with `"दिल्ली"` and **`1`** mentions it.
- In Phase 26 (`20` open-ended HI prompts), SFT emitted **`0 / 20`** `"दिल्ली"` openings (`mean P(453="द") = 0.00018`, outside `top_k=40`), and Pretrained v0.2 emitted **`0 / 12`** `"दिल्ली"` openings on Phase 27 (`12/12` opened with `44:"("`, `mean P(453) = 0.00001`).

### Proven Dual Root Cause (Model Prior Shift × `seed=42` Multinomial Quantile Collision)
1. **IndicTrans2 `"द"` (`token 453`) SFT Boost (`1,974x`)**: In `indic_instruct_dolly_hi` (`3,237` translated rows = `59.94%` of HI train), English `"The ..."` proper nouns were transliterated directly into standalone `"द "` (`40` records starting with standalone `"द"`, e.g. `"द डिसिप्लिन ऑफ एसेंट"`, `"द स्मिथ्स"`, `"द गॉडफादर"`, plus `95` total starting with `'द'`, and `141` across all HI sources). After `"\nA: "`, SFT increased step-0 probability of token **`453 ("द")`** from `0.00001` (Pretrained) to **`0.01974`** (`rank 9..29`, placing `453` inside `top_k=40` on all `12` Phase 27 prompts!).
2. **Pretraining Collocation + Single-Seed (`seed=42`) CDF Sampling Collision**:
   - **Greedy (`argmax`) SFT decoding on the exact same `12` Hindi prompts**: **`0 / 12`** start with `"दिल्ली"` and **`0 / 12`** start with `"द"` (instead picking prompt-relevant words such as `"सौरमंडल में..."`, `"एक कलम का मूल्य..."`, `"पेड़ लगाने से..."`, `"गंगा और गोदावरी..."`).
   - **Multi-seed sweep (`seeds 1, 2, 3, 7`)**: **`0 / 12`** start with `"दिल्ली"` across every other seed (`seed=1: 0/12`, `seed=2: 0/12`, `seed=3: 0/12`, `seed=7: 0/12`; vs **`seed=42: 8/12`!**).
   - **Exact Mechanism**: `AutoregressiveGenerator` initializes `torch.Generator(device='cuda').manual_seed(42)` identically per prompt; `sample_next_token` scatters `top_k=40 / top_p=0.9` logits back into **vocabulary-ID order (`0..7999`)** and calls `torch.multinomial(probs, 1)`. Token `453 ("द")` sits early in the lower Devanagari subword range (`330..500`), repeatedly catching `seed=42`'s fixed step-0 quantile, after which step-1 `seed=42` catches `679 ("िल") -> 3707 ("्ली")` -> `"दिल्ली"`!

---

## 3. Investigation C — Tamil and Telugu Premature EOS

Source artifact: [phase31_eos_analysis.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_eos_analysis.json).

### Teacher-Forced `P(<|eos|>)` Audit (Pretrained vs SFT)
- **Pretrained v0.2** suppressed EOS near zero everywhere (`mean <= 0.00025`, `max = 0.01676`, `0.0%` steps `> 0.05`), explaining `0/128` natural stops.
- **SFT v0.2** strongly learned EOS stopping: at actual stop steps (`42` Phase 27, `60` Phase 26), mean `P(EOS)` reached **`0.23871`** (Phase 27) and **`0.23269`** (Phase 26), vs `0.00408`/`0.00466` at non-stop steps.
- At **position `0`** (`step0`), SFT `P(EOS)` remained very low (`en 0.00007`, `hi 0.00009`, `ta 0.00006–0.00061`, `te 0.00010–0.00021`), confirming EOS is NOT immediately triggered at token 0.
- However, at **early positions `5–11` (`pos_05_11`)**, Phase 27 SFT mean `P(EOS)` surged **`32.6x`** over Pretrained (`0.00040 -> 0.01304`; Phase 26 `0.00005 -> 0.01162`), with **Tamil (`0.01112` P27 / `0.01153` P26)** and **Telugu (`0.00849` P27)** showing higher mean `P(EOS)` than **English (`0.00594`)** and **Hindi (`0.00687`)**.

### Training Response-Length Skew (`r = -0.9620`)
| Language | Train Median (Toks) | Train `<=12` Toks (%) | Val Median (Toks) | P27 SFT Mean Gen (Toks) | P27 `<12` Toks (%) | P26 `<12` Toks (%) |
|---|---:|---:|---:|---:|---:|---:|
| **English (`en`)** | 54.0 | 20.09% | 54.0 | 64.33 | 0.00% | 5.00% |
| **Hindi (`hi`)** | 70.0 | 8.83% | 70.0 | 65.92 | 0.00% | 0.00% |
| **Telugu (`te`)** | **20.0** | **41.43%** | 23.0 | **40.00** | **25.00%** | 10.00% |
| **Tamil (`ta`)** | **23.0** | **32.57%** | 19.0 | **48.33** | **16.67%** | **40.00%** |

- **Cross-Language Correlations (`n=4`)**:
  - `corr(train_pct_le_12, p27_mean_gen_len) = -0.9620`
  - `corr(train_median_len, p27_mean_gen_len) = +0.9522`
  - `corr(train_pct_le_12, p27_pct_lt_12) = +0.9467`
- **Root Cause**: `tydiqa_te` (`1,550` rows = `28.7%` of `te` train, **`median = 6.0` tokens**, `p75 = 7.0`) and `aya_dataset_ta` (`4,871` rows = `90.2%` of `ta` train, **`median = 17.0` tokens**, `52%` short quiz `'விடை:'`/`'பதில்:'` answers) supervise dense `<|eos|>` targets within the first 5–20 tokens. In Phase 26 (`40%` Tamil `<12` toks), SFT generalized short clause-boundary EOS termination onto incomplete passage prompts (e.g., `"உயிரிழந்தான்."`, `"தாகும்."`).

---

## 4. Investigation D — Repetition & Generation Quality (Model vs Decoding)

Source artifact: [phase31_repetition_analysis.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_repetition_analysis.json).

- **Unpenalized (`balanced_unpenalized`, `rep_pen=1.0, ngram=0`)**:
  - Phase 27 (`48`): Pretrained looped in **`100.0%` (`48/48`)** (`max_rep=22.06`, `Distinct-1=0.2914`) vs SFT **`70.83%` (`34/48`)** (`max_rep=11.88`, `Distinct-1=0.5436`).
  - Phase 26 (`80`): Pretrained looped in **`80.0%` (`64/80`)** vs SFT **`58.75%` (`47/80`)**, though SFT `mean_max_repeated_seq_len` slightly rose (`9.54 -> 11.31`) when continuations did not hit `<|eos|>` (trapping on single Indic subword attractors like `' हमें हमें'`, `'एलए'`, `' కతిర్'`, `' సత్కర్త'`).
- **Controlled (`controlled_preferred`, `rep_pen=1.15, ngram=3`)**:
  - Both models drop to **`0.0%` repetitive loops** and `Distinct-3 = 1.0000`, while SFT cuts mean length (`96 -> 54.65 / 52.60`) via `<|eos|>`, eliminating Pretrained's UI boilerplate/language mixing (`14/48 -> 0/48`).
- **Diagnosis (Model vs Decoding)**: **Repetition is primarily a model-capacity / logit-attractor issue (`13.82M` params), NOT a decoding bug.** SFT substantially improves EOS escape (`0% -> 75%–87.5%`) and slashes unpenalized looping by `21–29` percentage points, yet cannot sustain coherent 96-token open text without `repetition_penalty=1.15 + no_repeat_ngram_size=3`.

---

## 5. Investigation E — Dataset Composition (`21,600` Train Examples)

Source artifact: [phase31_dataset_composition.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_dataset_composition.json) (`processed_v2\train.jsonl` strictly; `test.jsonl` not read).

| Language | Count | Sources (`count`) | Native vs Translated | Multi-Turn (`num_turns > 1`) | Extractive QA Sources | Mean Sup Toks (`Median`) | `<=12` Toks |
|---|---:|---|---|---:|---:|---:|---:|
| **EN** | 5,400 | `aya_en` (2,452), `oasst1` (1,252), `dolly` (964), `tydiqa_en` (440), `xquad_en` (292) | 5,400 native (100%) | 199 (3.69%) | 732 (13.56%) + context QA | 74.19 (54) | 20.09% |
| **HI** | 5,400 | `indic_dolly_hi` (3,237), `indic_oasst1_hi` (1,341), `aya_hi` (670), `xquad_hi` (152) | **822 native (15.2%) / 4,578 translated (84.8%)** | 183 (3.39%) | 152 (2.81%) + 759 ctx | 83.63 (70) | 8.83% |
| **TE** | 5,400 | `aya_te` (3,850), `tydiqa_te` (1,550) | 5,400 native (100%) | **0 (0.00%)** | **1,550 (28.70%)** | 56.14 (**20**) | **41.43%** |
| **TA** | 5,400 | `aya_ta` (4,871), `thirukkural_ta` (529) | 5,400 native (100%) | **0 (0.00%)** | 0 explicit (151 ctx) | 52.76 (**23**) | **32.57%** |

### Key Structural Imbalances Identified
1. **Hindi Translation Dominance (`84.78%`)**: Only `15.22%` native Hindi (`aya_hi + xquad_hi`); `indic_instruct_dolly_hi` (`59.9%`) introduces translated English titles (`40` standalone `"द ..."` openings, Western Wikipedia trivia).
2. **Zero Multi-Turn Dialogues in Telugu & Tamil (`0 / 10,800`)**: Only `en` (`199`) and `hi` (`183`) include multi-turn training supervision (`eos_tokens > 1`), leaving `te`/`ta` conversational turns untrained.
3. **Heavy Template Concentration in `ta`, `te`, `en`**:
   - **Tamil**: **`52.02%` (`2,809 / 5,400`)** start with `"விடை"`/`"பதில்"` (`2,753` quiz answers, e.g., `'விடை: அ)'`, `'பதில் : ஆ.'`), and **`535` (`9.91%`)** start with `'...'` from `thirukkural_instruct_ta` (`529` records, `template_id` `'2'`=250, `'3'`=279).
   - **Telugu**: **`346+`** responses begin with MCQ labels `A)`/`B)`/`C)`/`D)`/`అ)`, plus `1,550` ultra-short `tydiqa_te` spans (`median=6.0`), poetry paraphrases (`"భావం :"`, `"కవి పేరు :"`), and longest prompts (`mean 84.79` tokens, squeezing `256`-ctx assistant room).
   - **English**: `aya_dataset_en` contains repeated Sri Lanka trivia templates (`58` `"The capital of..."`, `29` `"Sri Lanka's traditional..."`), and `15.94%` (`861`) start with `"The"`.
4. **Scarcity of Arithmetic & Stepwise Reasoning**: Heuristic numeric/arithmetic prompts comprise only `458 / 21,600` (`2.12%`, lowest in Tamil: `35` rows = `0.65%`), with zero structured arithmetic-chain training set.

---

## 6. Investigation F — Checkpoint Weight Delta Comparison

Source artifact: [phase31_checkpoint_comparison.json](file:///C:/orbit_runs/sft_v1/phase31_analysis/phase31_checkpoint_comparison.json).

- **Global Unique Parameter Change**: `13,817,856` parameters (`tie_word_embeddings=true` verified exact), `pre_l2 = 149.0578`, `delta_l2 = 6.0387` (**`4.0512%` relative ΔW**) — conservative, well-regularized fine-tuning without weight explosion.
- **Component & Layer Hierarchy**:
  - **Highest Relative ΔW by Component**: `attn_out_proj` (`6.6602%`), `positional_encoding` (`6.3195%`), `token_embedding_tied_head` (`6.0786%`, `delta_l2=4.5325`), `ffn_w2` (`5.3422%`), `attn_v_proj` (`4.4225%`), `ffn_w1` (`3.7293%`), `attn_k_proj` (`3.6147%`), `attn_q_proj` (`3.4668%`), `layer_norm` (`0.2872%`).
  - **Most Changed Individual Layer**: `blocks.0.attn.out_proj.weight` (**`15.7113%`**, `cos=0.9877`) and `.bias` (`11.2471%`) — layer 0 disproportionately adapted to detect the `U:`/`\nA:` chat boundary (`'A'` embedding `+7.6151%`, `'\n'` `+6.0654%`, `'U'` `+5.5367%`, `':'` `+4.6568%`), while middle/upper blocks shifted uniformly (`blocks.1..5`: `3.06%–3.62%`).
  - **Weight Decay Baseline vs Active Gradients**: Unused special tokens `<|pad|>` (`2.748%`), `<|bos|>` (`2.723%`), `<|unk|>` (`2.759%`) decayed via AdamW (`wd=0.01`) alone; `<|eos|>` (`4.101%`) and Devanagari/English content subwords (`' अन्त' 44.88%`, `' तथा' 41.78%`) shifted actively.
  - **Cross-Script Embedding Update Asymmetry (`mean_delta_l2`)**: `latin` (`0.04598`) > `devanagari` (`0.04056`) > `telugu` (`0.03641`) > `tamil` (`0.03196`). Shorter `ta`/`te` responses yielded `~30%–21%` smaller embedding gradient updates than Latin.
