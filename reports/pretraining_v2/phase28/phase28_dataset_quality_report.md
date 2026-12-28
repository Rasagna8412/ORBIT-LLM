# Phase 28 — Step 3 & Step 6: SFT Dataset Quality, Filtering & Leakage Report

**Processed SFT Directory**: `C:\orbit_runs\sft_v1\processed\`  
**Manifests**: [dataset_source_manifest.json](file:///C:/orbit_runs/sft_v1/raw/dataset_source_manifest.json) | [filter_audit.json](file:///C:/orbit_runs/sft_v1/filtered/filter_audit.json) | [sft_dataset_manifest.json](file:///C:/orbit_runs/sft_v1/processed/sft_dataset_manifest.json)

---

## 1. Raw Acquisition & Provenance Summary

- **Total Downloaded Bytes**: `312,531,082` bytes (`298.05 MB` across `8` verified open repositories, isolated cache cleaned after extraction).
- **Total Raw Extracted Records**: **`96,163`** (`en: 28,441`, `hi: 32,003`, `ta: 19,400`, `te: 16,319`).
- **Pretraining & Checkpoint Preservation**: All `68,385` pretraining/validation documents, `8K` tokenizer, `configs/*`, and Phase 17/22 checkpoints remain untouched (`0` SHA-256 mismatches).

| Source ID | Dataset & License | Language | Raw Records | Retained After Filtering |
| :--- | :--- | :---: | :---: | :---: |
| `aya_dataset_en` | `CohereForAI/aya_dataset` (`apache-2.0`) | `en` | `4,194` | `2,694` |
| `databricks_dolly_15k_en` | `databricks/databricks-dolly-15k` (`cc-by-sa-3.0`) | `en` | `15,011` | `10,237` |
| `oasst1_en` | `OpenAssistant/oasst1` (`apache-2.0`, `synthetic=False`) | `en` | `3,910` | `1,383` (`217` multi-turn) |
| `tydiqa_en` | `google-research-datasets/tydiqa` (`apache-2.0`) | `en` | `4,136` | `2,703` |
| `xquad_en` | `google/xquad` (`cc-by-sa-4.0`) | `en` | `1,190` | `327` |
| `aya_dataset_hi` | `CohereForAI/aya_dataset` (`apache-2.0`) | `hi` | `1,153` | `754` |
| `indicqa_hi` | `ai4bharat/IndicQA` (`cc-by-4.0`) | `hi` | `1,052` | `0` (`exceeds_context_256`: `1,051`, `english_leak`: `1`) |
| `xquad_hi` | `google/xquad` (`cc-by-sa-4.0`) | `hi` | `1,190` | `168` |
| `indic_instruct_dolly_hi` | `ai4bharat/indic-instruct-data-v0.1` (`dolly/hi`, `cc-by-sa-3.0`, translated) | `hi` | `15,011` | `8,719` |
| `indic_instruct_oasst1_hi` | `ai4bharat/indic-instruct-data-v0.1` (`oasst1/hi`, `apache-2.0`, translated) | `hi` | `13,597` | `1,487` (`207` multi-turn) |
| `aya_dataset_te` | `CohereForAI/aya_dataset` (`apache-2.0`) | `te` | `8,689` | `4,284` |
| `tydiqa_te` | `google-research-datasets/tydiqa` (`apache-2.0`) | `te` | `6,232` | `3,405` |
| `indicqa_te` | `ai4bharat/IndicQA` (`cc-by-4.0`) | `te` | `1,398` | `0` (`exceeds_context_256`: `1,393`, `english_leak`: `5`) |
| `aya_dataset_ta` | `CohereForAI/aya_dataset` (`apache-2.0`) | `ta` | `14,133` | `7,084` |
| `indicqa_ta` | `ai4bharat/IndicQA` (`cc-by-4.0`) | `ta` | `1,277` | `0` (`exceeds_context_256`: `1,270`, `english_leak`: `7`) |
| `thirukkural_instruct_ta` | `aitamilnadu/thirukkural_instruct` (`apache-2.0`) | `ta` | `3,990` | `2,407` |
| **Total** | | **All 4** | **`96,163`** | **`45,652`** |

---

## 2. Quality Filtering & Deduplication Audit (`96,163 -> 45,652`)

All records were encoded using `checkpoints/tokenizer_production_v1` under selected format `B_compact_role` (`<|bos|>U: {u}\nA: {a}<|eos|>`), trimming trailing turns on multi-turn OASST1 dialogues rather than truncating mid-response, and preserving legitimate Indic Unicode combining marks, dandas, ZWNJ/ZWJ, and valid code-switching.

| Filtering Stage & Rejection Reason | Records Rejected | Primary Sources Affected & Explanation |
| :--- | :---: | :--- |
| **Exceeds `256` Input Tokens (`exceeds_context_256`)** | `37,673` | Long Wikipedia/OASST passages exceeding `context_length = 256` (`indicqa_*`: 100% dropped; `aya_ta`: `4,283`; `dolly_en`: `4,482`; `dolly_hi`: `5,805`; `oasst1_hi`: `6,308`). |
| **Duplicate First-Turn Prompt (`duplicate_instruction_prompt`)** | `4,453` | Multiple human re-annotations / templates answering identical prompts (`aya_ta`: `1,977`, `oasst1_hi`: `1,348`, `aya_en`: `495`). |
| **Low Translation Quality (`chrF++ < 55.0`)** | `3,443` | Weak back-translations filtered from `indic_instruct_oasst1_hi` (`3,173`) and `indic_instruct_dolly_hi` (`270`). |
| **Near-Duplicate Fingerprints (`near_duplicate`)** | `2,253` | Shared passage/template fingerprints (`tydiqa_te`: `780`, `xquad_en`: `335`, `aya_ta`: `290`, `thirukkural`: `244`, `dolly_en`: `121`). |
| **Exact Normalized Duplicates (`exact_duplicate`)** | `1,966` | Exact duplicate conversations (`oasst1_hi`: `1,250`, `aya_ta`: `476`, `aya_en`: `76`, `oasst1_en`: `73`). |
| **English Script Leak in Indic Records (`english_leak_in_indic`)** | `491` | Untranslated Latin-dominant replies inside Indic subsets (`aya_te`: `323`, `tydiqa_te`: `102`, `xquad_hi`: `27`, `aya_ta`: `13`). |
| **Low-Quality / Empty / Echo Responses** | `176` | Boilerplate `"n/a"`/symbols (`142`), prompt-response echoes (`25`), low-quality prompt (`6`), empty turn (`3`). |
| **Language / Script Mismatch (`non_en`, `cross_indic`, `no_alpha`)** | `32` | Non-EN text in EN split (`23`), symbol-only (`8`), cross-Indic (`1`). |
| **Corrupted Unicode (`\ufffd`, control, surrogate, PUA)** | `16` | Source corruption (`aya_en`: `7`, `aya_ta`: `4`, `dolly_en`: `4`, `oasst1_en`: `1`). |
| **Evaluation Benchmark Overlap (`eval_benchmark_leakage`)** | `8` | Pre-split exclusion matching Phase 24–27 evaluation prompts (`oasst1_hi`: `6`, `dolly_en`: `1`, `dolly_hi`: `1`). |
| **Total Rejected / Filtered** | **`50,511`** | Preserved `0` special-token artifacts; **Retained clean unique pool: `45,652`**. |

---

## 3. Group-Aware Splitting & Leakage Verification (`24,000` Balanced Corpus)

Balanced pool (`6,000` per language = `24,000`, `seed = 42`) was split by `conversation_group_id` (keeping multi-turn OASST1 trees, shared TyDiQA passages, parallel XQuAD context IDs, and unique Thirukkural couplet IDs strictly in the same split) into:
- **`train.jsonl`**: **`21,600`** records (`5,400` per language), `28,328,983` bytes, `sha256 = deda7fbfebdd599fafa67d2b1d34914fa452188ae7c4aa54000f189bcea42c01`
- **`val.jsonl`**: **`1,200`** records (`300` per language), `1,571,281` bytes, `sha256 = 6a3699764e87a484de61bb12847932d8d288857418f71f80e005048a177e0e71`
- **`test.jsonl`**: **`1,200`** records (`300` per language), `1,602,361` bytes, `sha256 = ecbe0f1941ca41707f4cb5b4621ee04d57ce9a8a9808b1aa806d50e7afa24735`

### Verified Leakage Audit Results (`0` Violations Across All Checks)
| Leakage Check | Result |
| :--- | :---: |
| `train` vs `val` exact conversation overlap | **`0`** |
| `train` vs `test` exact conversation overlap | **`0`** |
| `val` vs `test` exact conversation overlap | **`0`** |
| `train` vs `val` / `test` `conversation_group_id` overlap | **`0`** |
| `val` vs `test` `conversation_group_id` overlap | **`0`** |
| `train` vs `val` near-duplicate fingerprint overlap | **`0`** |
| Phase 24–27 evaluation benchmarks (`48` SFT + `80` Phase 26) matches | **`0`** |
| Pretraining corpus (`68,385` train+val docs) exact match | **`0`** |
