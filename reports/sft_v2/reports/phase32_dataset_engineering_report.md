# Phase 32 — Multilingual SFT v2 Dataset Engineering Report

## FINAL VERDICT: **PASS — V2 dataset meets all quality, balance, provenance, and split-integrity requirements**

**Execution Scope**: Dataset engineering and independent validation only (`NO` model training, `NO` optimizer steps, `NO` checkpoint/tokenizer/architecture changes, `NO` modification to `C:\orbit_runs\sft_v1\`).  
**Output Location**: [C:\orbit_runs\sft_v2\](file:///C:/orbit_runs/sft_v2) (`raw/`, `filtered/`, `processed/`, `manifests/`, `reports/`)

---

## 1. Protected Assets & Isolation Verification

- Before and after all dataset downloads, filtering, curation, and reporting, an independent SHA-256 audit verified **132 / 132** protected assets (`0` mismatches) in [phase32_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v2/reports/phase32_protected_asset_hashes.json):
  - Pretrained `v0.1` (`496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b`), `v0.2 best` (`2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`), `v0.2 latest` (`d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07`).
  - Phase 29 SFT checkpoints, Phase 23–31 reports, configs (`model_config.json`, `generation_config.json`, `sft_config.json`), `checkpoints/tokenizer_production_v1/`, and the entire `C:\orbit_runs\sft_v1\` (`raw`, `filtered`, `processed`, `processed_v2`) directory tree.
- **Test & Benchmark Isolation**: Blind exact + 5-band SimHash/Jaccard LSH (`hamming <= 4, Jaccard >= 0.65/0.72`) exclusion prevented any leakage from:
  - Phase 27 locked 48-prompt benchmark ([sft_eval_benchmark.json](file:///C:/orbit_runs/pretraining_v2/reports/phase27/sft_eval_benchmark.json))
  - Phase 26 80-prompt multilingual benchmark ([evaluation_config.json](file:///C:/orbit_runs/pretraining_v2/reports/phase26/evaluation_config.json))
  - Phase 30 historical test set (`sft_v1/processed_v2/test.jsonl` & `sft_v1/processed/test.jsonl` — used strictly as an in-memory blind hash blocklist, never inspected to tune filters or design examples).

---

## 2. Corpus Engineering Summary (`sft_v1` vs `sft_v2`)

Rather than padding to `24,000` records, **SFT v2** selects **`19,170` deduplicated, artifact-cleaned, length- and template-balanced examples** across `train` (`17,252`), `val` (`959`), and `test` (`959`):

| Metric | `sft_v1` (`processed_v2` Train Audit) | `sft_v2` (`train+val+test` = `19,170`) | Target / Outcome |
|---|---:|---:|---|
| **Hindi Native Human Share** | `15.22%` (`822 / 5,400`) | **`37.55%`** strict native human (`40.05%` w/ human-translated XQuAD) | `>= 35%` **PASS** |
| **Hindi `"द <Word>"` / IndicTrans2 Refusal Noise** | `40+` `"द "` starts, `100+` `"क्षमा करें"`/`"ए. आई."` | **`0`** `"द "` starts, **`0`** AI boilerplate hits | Eliminated **PASS** |
| **Telugu `<= 12` Tokens Share (`Median`)** | `41.43%` (`20.0` toks) | **`6.30%`** (`59.0` toks) | `<= 10–12%` **PASS** |
| **Tamil `<= 12` Tokens Share (`Median`)** | `32.57%` (`23.0` toks) | **`7.76%`** (`62.0` toks) | `<= 10–12%` **PASS** |
| **English / Hindi `<= 12` Tokens (`Median`)** | EN `20.09%` (`54`), HI `8.83%` (`70`) | EN **`7.34%`** (`60.0`), HI **`5.78%`** (`48.0`) | Concise slice kept **PASS** |
| **Tamil `"விடை:"`/`"பதில்:"` Quiz Concentration** | `52.02%` (`2,809 / 5,400`) | **`2.88%`** (`141 / 4,897`) | Slashed `-94%` **PASS** |
| **Multi-Turn (`>= 2` Exchanges) in `te` / `ta`** | `te: 0`, `ta: 0` | **`te: 420`**, **`ta: 420`** (plus `en: 403`, `hi: 381`) | `300–500` **PASS** |
| **Reasoning & Arithmetic Share** | `2.12%` heuristic (`0` structured math) | **`8.24%`** (`1,580 / 19,170`) | `< 10%` **PASS** |
| **Supervised Token Exposure (`Max / Min` Ratio)** | `1.58x` (`hi=451K` vs `ta=285K`) | **`1.20x`** (`en=381.9K, ta=376.6K, te=371.1K, hi=317.7K`) | Dual-balanced **PASS** |

---

## 3. Source Provenance, Licensing & Exclusions

All source details and revision SHAs are logged in [phase32_source_provenance.json](file:///C:/orbit_runs/sft_v2/reports/phase32_source_provenance.json) and [source_manifest.json](file:///C:/orbit_runs/sft_v2/manifests/source_manifest.json).

### Overall Provenance Breakdown (`19,170` Records)
- **`native_human`**: **`13,075`** (`68.21%`) — `aya_dataset` (`en, hi, ta, te`), `databricks-dolly-15k` (`en`), `OpenAssistant/oasst1` (`en`), `indic-align` English OASST subset (`en`), `templated_indic_paraphrase` (`hi, te`), `templated_telugu_{jokes,poems,riddles}` (`te`), `templated_tamil_stories` (`ta`), `thirukkural_instruct` (`ta`), `tydiqa` (`en, te`), `openai/gsm8k` (`en`).
- **`machine_translated_human_origin`**: **`4,780`** (`24.93%`) — `ai4bharat/indic-instruct-data-v0.1` (`dolly/hi`, `oasst1/hi` filtered `chrF++` & artifact-clean), `ai4bharat/indic-align` (`OpenAssistant_T` `hi, ta, te`; `Dolly_T` `ta, te`), `CohereLabs/aya_collection_language_split` (`NQ-Open (T)` & `HotpotQA (T)` filtered clean).
- **`human_translated`**: **`175`** (`0.91%`) — `google/xquad` (`en, hi`). *(Truthfully separated from `native_human`).*
- **`programmatic_synthetic`**: **`1,140`** (`5.95%`) — Deterministic Python-verified elementary arithmetic/comparisons/unit conversions/everyday logic (`840` across 4 languages) and context-retention follow-up dialogues (`300`: `60 en, 60 hi, 90 te, 90 ta`). Zero external LLM APIs used; explicitly labelled `is_synthetic=true`.

### Explicitly Evaluated & Rejected Candidates
- `ai4bharat/indic-align` (`IndicShareLlama`, `Anudesh`, `Wiki_Conv`, `Wiki_Chat`, `HHRLHF_T`, `Toxic_Matrix`): Excluded due to Llama-2-70B / Mistral-7B / ShareGPT distillation.
- `ai4bharat/indic-align` (`IndoWordNet`): Tested and rejected after inspecting sampled Tamil/Telugu outputs containing corrupted `"roasted and ground beans"` distractor templates, visarga-colon glitches (`ः`/`ஃ`/`ః`), and arithmetic/POS translationese (`"20/4=4"`).
- `LingoIITGN/IndicTalk`: Excluded due to heavy Hinglish/Tanglish/Tenglish code-mixing and LLM self-play origin.
- `smangrul/hindi_instruct_v1`: Excluded because underlying `HuggingFaceH4/no_robots` carries `CC-BY-NC-4.0`.
- `tmtanu/write-chat-telugu`: Excluded (`GPTeacher` distilled + Romanized Telugu).
- `ai4bharat/MILU` & `InfoBayAI/Hindi-STEM-QA-MCQ-Dataset`: Gated repositories skipped.
- `CohereForAI/aya_collection` (`templated_mintaka`, `templated_xcsqa`): Excluded because Hindi prompts yielded English template answers (`"The right answer is B"`).
- `CohereForAI/aya_collection` (`templated_hindi_news`, `templated_hindi_headline`): Excluded (`0` test rows fitted `<= 256` tokens in 8K BPE due to long articles).

---

## 4. Per-Language Distribution, Provenance & Token Exposure

Source: [phase32_language_distribution.json](file:///C:/orbit_runs/sft_v2/reports/phase32_language_distribution.json)

| Language | Total (`Train` / `Val` / `Test`) | Supervised Tokens (`Train`) | Native Human | Human Translated | Machine-Trans. Human Origin | Programmatic Synthetic |
|---|---|---:|---:|---:|---:|---:|
| **English (`en`)** | `4,876` (`4,388` / `244` / `244`) | `381,874` (`345,230`) | `4,541` (`93.13%`) | `65` (`1.33%`) | `0` (`0.00%`) | `270` (`5.54%`) |
| **Hindi (`hi`)** | `4,397` (`3,957` / `220` / `220`) | `317,686` (`287,295`) | `1,651` (**`37.55%`**) | `110` (`2.50%`) | `2,366` (`53.81%`) | `270` (`6.14%`) |
| **Telugu (`te`)** | `5,000` (`4,500` / `250` / `250`) | `371,127` (`334,379`) | `4,065` (`81.30%`) | `0` (`0.00%`) | `635` (`12.70%`) | `300` (`6.00%`) |
| **Tamil (`ta`)** | `4,897` (`4,407` / `245` / `245`) | `376,626` (`340,857`) | `2,818` (`57.55%`) | `0` (`0.00%`) | `1,779` (`36.33%`) | `300` (`6.13%`) |
| **Total** | **`19,170`** (`17,252` / `959` / `959`) | **`1,447,313`** (`1,307,761`) | **`13,075` (`68.21%`)** | **`175` (`0.91%`)** | **`4,780` (`24.93%`)** | **`1,140` (`5.95%`)** |

---

## 5. Response-Length & Template Analysis (`256`-Token Constraint)

Sources: [phase32_response_length_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_response_length_analysis.json), [phase32_template_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_template_analysis.json)

| Language | P10 | P25 | Median | Mean | P75 | P90 | `<= 12` Tokens (%) | `> 200` Tokens (%) | Max 2-Word Prefix (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`en`** | `15.0` | `33.0` | `60.0` | `78.32` | `117.0` | `169.0` | **`7.34%`** | `3.55%` | `1.23%` (`"there are"`) |
| **`hi`** | `19.0` | `31.0` | `48.0` | `72.25` | `107.0` | `164.0` | **`5.78%`** | `3.02%` | `0.66%` (`"अब बस"`) |
| **`te`** | `15.0` | `27.0` | `59.0` | `74.23` | `113.0` | `158.0` | **`6.30%`** | `2.10%` | `1.00%` (`"మీరు అడిగిన"`) |
| **`ta`** | `14.0` | `28.0` | `62.0` | `76.91` | `113.0` | `167.0` | **`7.76%`** | `3.94%` | `0.90%` (`"இப்போது பேருந்தில்"`) |

- **Tamil Quiz & Cultural Capping**: `"விடை:"`/`"பதில்:"` quiz openings reduced from `2,809` (`52.02%`) to `141` (`2.88%`); `thirukkural_instruct_ta` capped at `120` (`2.45%`).
- **Telugu MCQ & Short-Span Capping**: `tydiqa_te` capped at `180` (`3.60%` vs `28.7%` in v1); Telugu `A)/B)/అ)` MCQ answers capped at `46` (`0.92%`).
- **Hindi Cleaning**: Filtered `293 + 71 + 4 = 368` standalone `"द ..."` / transliterated title hits from `dolly_hi`, `84` from `oasst1_hi`, `27` from `indic_align_oasst_hi`, `1,682` AI refusal/boilerplate hits, `179` dotted-acronym noise hits (`"ए. आई."`, `"आर. सी. एस."`), and all visarga-colon glitches (`RE_VISARGA_COLON`), preserving valid in-quote occurrences like native `aya_dataset_hi`'s title reference.

---

## 6. Multi-Turn Conversations & Reasoning Subset

Sources: [phase32_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_multiturn_analysis.json), [phase32_reasoning_distribution.json](file:///C:/orbit_runs/sft_v2/reports/phase32_reasoning_distribution.json)

### Multi-Turn Conversations (`>= 2` User-Assistant Exchanges, `1,624` Total)
| Language | Total `>= 2`-Ex | Train / Val / Test | Native Human | Translated Human Origin | Programmatic Synthetic |
|---|---:|---|---:|---:|---:|
| **`en`** | `403` | `373` / `10` / `20` | `343` | `0` | `60` |
| **`hi`** | `381` | `347` / `20` / `14` | `0` | `321` | `60` |
| **`te`** | **`420`** | `367` / `29` / `24` | `0` | `330` (`indic_align_oasst_te`) | `90` |
| **`ta`** | **`420`** | `368` / `28` / `24` | `0` | `330` (`indic_align_oasst_ta`) | `90` |

### Reasoning & Arithmetic Subset (`1,580 / 19,170 = 8.24% < 10%` Limit)
- `multiturn_followup_reasoning`: `288` (`87 te, 87 ta, 57 en, 57 hi`)
- `simple_numerical_reasoning`: `256` (`64` per language)
- `everyday_logic`: `242` (`48 en, 48 hi, 48 ta, 98 te` including `50` Telugu riddles)
- `basic_arithmetic`: `196` (`49` per language)
- `arithmetic_word_problem`: `180` (`openai/gsm8k`, EN human)
- `multihop_reasoning_qa`: `158` (`HotpotQA (T)`: `51 hi, 60 ta, 47 te`)
- `comparison_reasoning`: `112` (`28` per language)
- `unit_conversion`: `84` (`21` per language)
- `closed_book_factual_qa`: `52` (`NQ-Open (T)`: `19 hi, 10 ta, 23 te`)
- `multiturn_explanation`: `12` (`3` per language)
- *Honest Expectation Note*: While this balanced subset corrects the Phase 31 arithmetic scarcity without chain-of-thought bloat, adding concise arithmetic examples does **not** guarantee generalized mathematical reasoning at `13.82M` parameters and byte-level 8K tokenization.

---

## 7. Independent Split Integrity, Tokenizer Compatibility & File Checksums

Sources: [phase32_split_integrity.json](file:///C:/orbit_runs/sft_v2/reports/phase32_split_integrity.json), [phase32_processed_dataset_hashes.json](file:///C:/orbit_runs/sft_v2/reports/phase32_processed_dataset_hashes.json)

- **Multi-Layer Clustering (`seed=42`)**: `19,170` records partitioned into `18,395` unified clusters (`586` multi-language parallel clusters kept intact in `train`, max cluster size `6`).
- **Zero Errors & Zero Leakage Verified Independently**:
  - `json_errors = 0`, `schema_errors = 0`, `unicode_errors = 0`, `script_mismatches = {}`
  - `within_corpus_exact_duplicates = 0`
  - `cross_split_id_overlap = 0`, `cross_split_group_id_overlap = 0`, `cross_split_unified_cluster_overlap = 0`
  - `cross_split_context_passage_overlap = 0`, `cross_split_exact_text_overlap = 0`, `cross_split_near_duplicate_pairs = 0`
  - `external_benchmark_or_phase30_test_contamination = 0`
- **Production Tokenizer & `SFTDataset` Verification (`checkpoints/tokenizer_production_v1`, `context_length=256`)**:
  - `train.jsonl`: `17,252` records (`0` skipped, `1,307,761` supervised tokens, `18,718` supervised `<|eos|>` targets) — SHA-256: `695f3551f8c22b6d648a319c891d9294f2d7f186e751700ffd03530b235382e7`
  - `val.jsonl`: `959` records (`0` skipped, `69,647` supervised tokens, `1,046` supervised `<|eos|>` targets) — SHA-256: `351cd552c4155ef98a4f7c3c2cff3c85d3ba714215c8045b15eae239674f93b7`
  - `test.jsonl`: `959` records (`0` skipped, `69,905` supervised tokens, `1,041` supervised `<|eos|>` targets) — SHA-256: `fa2a8092f2d3381dfd5da05ef322bc889d327100d77e2dc41a31d23cb6a30fc6`
  - Verified `prompt_masked_neg100 = true`, `padding_masked_neg100 = true`, `eos_supervised = true`, `vocab_range_valid_8k = true`.

---

## 8. Documented Limitations

1. **Multi-Turn Indic Translation Origin**: Because open-licensed, natively authored monolingual Telugu/Tamil multi-turn chat datasets were not available, `te` (`330/420`) and `ta` (`330/420`) multi-turn dialogues rely predominantly on IndicTrans2-translated `OpenAssistant/oasst1` (`ai4bharat/indic-align`) paired with `90` explicitly labelled programmatic dialogues per language.
2. **Hindi Paraphrase Weight**: `1,000` of the `1,651` native human Hindi items derive from `templated_indic_paraphrase` (`paraphrase` task), reflecting authentic native Hindi syntax and semantics (`0` translationese), though less instructionally varied than open dialogue.
3. **256-Token Context Ceiling & 13.82M Model Scale**: Dataset engineering removes v1's premature-EOS bias, quiz overfitting, and `"द "` artifact concentration, while `context_length=256` and `13.82M` parameters remain structural capacity bounds to be empirically measured when Phase 33 SFT training is separately authorized.

---

## 9. Complete Deliverable Index (`C:\orbit_runs\sft_v2\reports\`)

- [phase32_dataset_engineering_report.md](file:///C:/orbit_runs/sft_v2/reports/phase32_dataset_engineering_report.md)
- [phase32_source_provenance.json](file:///C:/orbit_runs/sft_v2/reports/phase32_source_provenance.json)
- [phase32_language_distribution.json](file:///C:/orbit_runs/sft_v2/reports/phase32_language_distribution.json)
- [phase32_response_length_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_response_length_analysis.json)
- [phase32_template_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_template_analysis.json)
- [phase32_reasoning_distribution.json](file:///C:/orbit_runs/sft_v2/reports/phase32_reasoning_distribution.json)
- [phase32_multiturn_analysis.json](file:///C:/orbit_runs/sft_v2/reports/phase32_multiturn_analysis.json)
- [phase32_split_integrity.json](file:///C:/orbit_runs/sft_v2/reports/phase32_split_integrity.json)
- [phase32_processed_dataset_hashes.json](file:///C:/orbit_runs/sft_v2/reports/phase32_processed_dataset_hashes.json)
- [phase32_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v2/reports/phase32_protected_asset_hashes.json)
