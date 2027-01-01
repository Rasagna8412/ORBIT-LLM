# PHASE 40 — INVESTIGATION D: MULTILINGUAL DATASET ANALYSIS

**Primary Audited Corpus (`SFT v2.2`):** `C:\orbit_runs\sft_v2_2\processed\` (`14,400 train / 800 val / 800 test`)  
**Historical SFT Comparison:** `sft_v1/processed_v2/train.jsonl` (`21,600`), `sft_v2_1/processed/train.jsonl` (`15,564`)  
**Pretraining Reference:** `data/manifests/{split_metadata.json, tokenized_dataset_report.json, phase21_training_strategy.json}`  
**Diagnostics Artifact:** [phase40_dataset_diagnostics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/dataset_analysis/phase40_dataset_diagnostics.json)  

---

## 1. Pretraining Corpus Baseline & Language Exposure Asymmetry

Verified from [tokenized_dataset_report.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/data/manifests/tokenized_dataset_report.json) and [phase21_training_strategy.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/data/manifests/phase21_training_strategy.json) (`64,966` training / `3,419` validation documents, `0` cross-split overlap):

| Pretraining Language | Train Docs | Doc Share | Raw Tokens (1 ep) | Valid Pred Token Share | Median / Mean Doc Tok | Sources |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **English (`en`)** | `33,580` det. / `33,616` decl. | `51.74%` | `47,497,702` | **`57.17%`** | `701` / `1,414` | `FineWeb-Edu` (`16,895`), `Sangraha` (`14,904`), `Wiki` (`1,817`) |
| **Hindi (`hi`)** | `13,481` det. / `13,688` decl. | `21.07%` | `15,101,057` | **`18.30%`** | `594` / `1,120` | `Sangraha` (`9,077`), `Wiki` (`4,611`) |
| **Telugu (`te`)** | `9,649` det. / `9,728` decl. | `14.97%` | `~10.9M` | **`13.07%`** | ~`580+` | `Sangraha` (`6,487`), `Wiki` (`3,241`) |
| **Tamil (`ta`)** | `7,814` det. / `7,934` decl. | `12.21%` | `9,421,831` | **`11.46%`** | `580` / `1,206` | `Sangraha` (`5,123`), `Wiki` (`2,811`) |
| **Total Corpus** | **`64,966`** *(incl. 442 mixed)* | `100.0%` | **`83,172,859`** | `100.0%` (`90.68M` memmap) | `659` / `1,280` | `64,966` `<\|eos\|>` targets (`0.0716%` of targets) |

Two upstream data imbalances carry directly into downstream behavior:
1. **Indic Under-Exposure (`3.1x–5.0x`):** Tamil receives only `11.46%` and Telugu `13.07%` of pretraining tokens vs `57.17%` for English.
2. **Boilerplate & Long-Document EOS Sparsity:** `15.09%` (`9,804`) of pretraining docs contain Wikipedia section/footer headers, and `96.73%` exceed `128` tokens (`median = 659`), giving EOS just `1` target per `1,395.8` training predictions during pretraining.

---

## 2. Tokenizer Fertility Asymmetry & `ctx=256` Attrition (`SFT v2.2`)

Measured across all `14,400` `SFT v2.2 train.jsonl` assistant responses using `tokenizer_production_v1` (`vocab=8,000`):

| Language | Chars / Token | UTF-8 Bytes / Token | Tokens / Word | Byte Fallback `[4..259]` % | Effective `ctx=256` Budget (Words) | Mean / P95 Seq Len (Tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | `3.417` | `3.420` | **`1.747`** | `19.16%` *(ASCII digits/punct/caps)* | `~146.5` words | `126.6` / `240.0` |
| **Hindi (`hi`)** | `2.601` | `6.632` | `1.953` | `7.95%` | `~131.1` words | `138.6` / `246.0` |
| **Tamil (`ta`)** | `2.817` | `7.596` | **`3.047`** | `10.55%` | `~84.0` words | `128.0` / `241.0` |
| **Telugu (`te`)** | **`2.318`** | `6.151` | **`3.259`** | `11.95%` | **`~78.6` words** | `140.6` / `245.0` |

### Massive Context-Ceiling Data Attrition (`filter_audit.json`)
Auditing [filter_audit.json](file:///C:/orbit_runs/sft_v2_2/filtered/filter_audit.json) reveals that out of **`95,665` rejected candidate SFT records**, **`59,781` (`62.49%` of all rejections)** were dropped solely due to **`exceeds_canonical_ctx256`**:
- `indic_align_oasst_ta`: `10,021` rejected (`exceeds_canonical_ctx256`)
- `indic_align_oasst_hi`: `9,835` rejected (+ `9,728` from `indic_instruct_oasst1_hi`)
- `indic_align_oasst_te`: `9,592` rejected
- `indic_align_oasst_en`: `7,449` rejected (+ `2,235` `oasst1_en`, `1,147` `dolly_en`)
- `aya_dataset_te`: `2,826` rejected; `aya_dataset_ta`: `1,762` rejected; `aya_coll_tamil_stories_ta`: `1,185` rejected.

**Why this matters:** `ctx=256` combined with `~3.05–3.26 tokens/word` agglutinative Indic BPE segmentation systematically pruned almost every detailed human/multi-turn conversation (`oasst*`, stories, multi-step explanations), leaving a short-turn slice dominated by brief single-paragraph answers and synthetic micro-problems.

---

## 3. Cross-Version SFT Corpus Evolution (`v1 -> v2.1 -> v2.2`)

Measured across exact `train.jsonl` files of all three SFT generations:

| Metric (`Train`) | Lang | `SFT v1 (processed_v2)` (`21,600`) | `SFT v2.1` (`15,564`) | `SFT v2.2` (`14,400`) | Engineering Assessment |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Multi-Turn Dialogues (%)** | `EN / HI / TE / TA` | `3.7 / 3.4 / 0.0 / 0.0%` | `8.5 / 12.8 / 10.4 / 10.7%` | **`25.7 / 30.7 / 16.2 / 21.2%`** | Substantially improved multi-turn coverage across all 4 languages |
| **Translated Data (%)** | `EN / HI / TE / TA` | `0.0 / 84.8 / 0.0 / 0.0%` | `0.0 / 80.6 / 23.7 / 37.2%` | `0.0 / 71.9 / 21.5 / 39.2%` | **Hindi remains 71.9% translation-dependent** (exhausted `aya_hi` ceiling) |
| **Programmatic Synthetic (%)** | `EN / HI / TE / TA` | `0.0%` all | `3.7 / 3.7 / 3.9 / 4.1%` | **`12.5 / 12.5 / 12.4 / 12.5%`** | `~450/lang` synthetic split added in `v2.2` (`1,799` train, `100` val, `100` test) |
| **Short Stubs (`<7` asst tok) %** | `EN / HI / TE / TA` | `14.4 / 5.6 / 29.6 / 10.7%` | `2.5 / 5.4 / 3.4 / 1.0%` | **`0.0 / 0.0 / 0.0 / 0.0%`** | Stub-response bias eliminated (`min_resp_tok=10`) |
| **Mean / Median Sup. Tokens** | `EN / HI / TE / TA` | `74/84/56/53` (p50 `54/70/20/23`) | `85/83/90/83` (p50 `71/70/87/70`) | **`85/89/88/83`** (p50 `70/76/81/68`) | Balanced response lengths across scripts |
| **EOS Loss Share (%)** | `EN / HI / TE / TA` | `1.40 / 1.24 / 1.78 / 1.90%` | `1.28 / 1.36 / 1.22 / 1.34%` | `1.49 / 1.47 / 1.33 / 1.47%` | Multi-turn increases EOS density (`17,900` EOS targets / `1.243M` tok) |

---

## 4. Deep `SFT v2.2` Audit (`train` + `val` + `test`)

### 4.1 Per-Language Composition & Provenance (`SFT v2.2 train.jsonl`, `3,600`/lang)
- **English (`305,100` sup. tok):** `native_human_authored` `2,817` (`78.3%`), `native_human_edited` `334` (`9.3%`), `programmatic_synthetic` `449` (`12.5%`), **`0%` translated**; sources led by `aya_dataset_en` (`977`), `dolly` (`941`), `indic_align_oasst_en` (`697`), `oasst1_en` (`480`), `orbit_programmatic_v2_2_en` (`449`), `tydiqa_en` (`53`), `xquad_en` (`3`). Multi-turn: `925` (`25.69%`: `891` 4-turn + `34` 6-turn).
- **Hindi (`321,652` sup. tok):** `native_human_authored` `397` (`11.0%`), `native_human_edited` `162` (`4.5%`), **`machine_translated_human_origin` `2,590` (`71.94%`)**, `programmatic_synthetic` `451` (`12.5%`); led by `indic_instruct_dolly_hi` (`1,085`), `indic_instruct_oasst1_hi` (`830`), `indic_align_oasst_hi` (`675`), `aya_dataset_hi` (`557`), `orbit_programmatic_v2_2_hi` (`451`), `xquad_hi` (`2`). Multi-turn: `1,106` (`30.72%`).
- **Telugu (`317,531` sup. tok):** `native_human_authored` `1,917` (`53.3%`), `native_human_edited` `461` (`12.8%`), `machine_translated_human_origin` `774` (`21.50%`), `programmatic_synthetic` `448` (`12.4%`); dominated by `aya_dataset_te` (`2,135`), `indic_align_oasst_te` (`479`), `orbit_programmatic_v2_2_te` (`448`), `indic_align_dolly_te` (`295`), `aya_coll_telugu_poems_te` (`174`), `aya_coll_telugu_riddles_te` (`66`). Multi-turn: `584` (`16.22%`, lowest among the 4 languages).
- **Tamil (`298,474` sup. tok):** `native_human_authored` `966` (`26.8%`), `native_human_edited` `773` (`21.5%`), **`machine_translated_human_origin` `1,410` (`39.17%`)**, `programmatic_synthetic` `451` (`12.5%`); led by `aya_dataset_ta` (`1,730`), `indic_align_dolly_ta` (`748`), `indic_align_oasst_ta` (`662`), `orbit_programmatic_v2_2_ta` (`451`), `aya_coll_tamil_stories_ta` (`9`). Multi-turn: `763` (`21.19%`).

### 4.2 Synthetic Template Concentration & Phrasing Spikes (Direct Root Cause of Phase 39 Bleed)
Despite containing `0` exact duplicate assistant tuples and `0` `\ufffd`/`द ` hygiene failures, inspecting the top assistant-turn n-grams and marker counts reveals **extreme phrasing concentration inside the `12.5%` programmatic subset** (`448–451` rows/lang spanning just `19` narrow template families `arith_m0..m4`, `mt_m0..m3`, `ctx_m0..m3`, `cmp_m0..m2`, `inst_*`):
- **Dominant Top-1/Top-2 Sentence Openings Across Entire `3,600`-Row Datasets:**
  - **English:** `"The final count"` (`29`), `"The pens cost"` (`26`), `"Yes, a visitor"` (`41`), `"No, Maya will"` (`20`), `"One kilogram equals"` (`20`); plus **`111` `"Subtracting"`**, **`88` `"Adding"`** substrings (`85` Turn-2/response `"Subtracting "` starts, `117` `"Adding "` starts)!
  - **Tamil:** **`"பேனாக்களின் விலை"` (`30` = #1 MOST FREQUENT 2-word opening in the entire Tamil train set!)**, **`"இறுதி எண்ணிக்கை"` (`24` = #2!)**, `"ஒரு கிலோ என்பது"` (`24`), plus **`104` `"கழித்தால்"`** and **`95` `"கூட்டினால்"`** assistant strings!
  - **Telugu:** `"పూర్తిచేయబడ్డ పద్యం క్రింద"` (`84`, from `aya_coll_telugu_poems_te`), `"మీరు అడిగిన పొడుపు/రిడిల్"` (`66`), **`"పెన్నుల ధర"` (`28`)**, **`"చివరి సంఖ్య"` (`27`)**, **`110` `"తీసివేస్తే"`** occurrences!
  - **Hindi:** **`"क्षमा करें, लेकिन"` (`33` — translated refusal boilerplate!)**, **`"निश्चित रूप से!"` (`32`)**, **`"कलम की कीमत"` (`29`)**, **`"अंतिम संख्या"` (`28`)**, **`107` `"घटाने"`** and **`120` `"जोड़ने"`** occurrences!
- Because Tamil and Telugu have lower token density (`78–84` words/window) and high morphological variety across natural text, `~100` verbatim copies of a single rigid synthetic wording (`"பேனாக்களின் விலை"`, `"Subtracting"`, `"తీసివేస్తే"`) become high-probability surface attractors at step 0–5 during generation (verified empirically in Investigation E).

### 4.3 Residual Data Artifacts & Non-EOS Support Audit
- **EOS Supervision Skew Eliminated Within Chat Format, Over-Applied Globally:** Every `train` (`14,400/14,400`), `val` (`800/800`), and `test` (`800/800`) row ends with `append_final_eos=True` (`0` non-EOS continuation examples were actually added to `SFT v2.2` despite Phase 37 implementing `append_final_eos=False` support in `SFTDataset`).
- **Task Mix Deficit:** True natural `task_category` breakdown in `train` contains `8,400–9,500` open/general instructions and `2,955` general `multi_turn_dialogue`, while **all factual/closed-book QA is weak or unverified**, **all arithmetic/comparison/unit-conversion/multi-turn-followup reasoning comes almost exclusively from synthetic templates** (`~450/lang`), and `1` Telugu record (`aya_train_tel_186321`) still carries `1` foreign Indic glyph (`other_indic_chars=1`; `0` in HI/TA/val/test).
- **Translation-Artifact Residual in Hindi (`71.9%` MT):** Even after removing `"द "` fragment leaks (`0`), translated `indic_instruct_*` / `indic_align_*` preserves elevated English conversational clichés (`"क्षमा करें, लेकिन"`, `"निश्चित रूप से!"`, `"एक ए. आई."`) that contributed to `p35_hi_inst_2`'s refusal-style drift in Phase 39.
