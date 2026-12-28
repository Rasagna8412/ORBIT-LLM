# PHASE 33.1 — TARGETED SFT v2.1 DATASET REMEDIATION REPORT

**Date:** 2026-12-28  
**Project:** ORBIT-LLM v0.2 (Pretrained Base Checkpoint Preserved; No Training Executed)  
**Isolated Remediation Root:** `C:\orbit_runs\sft_v2_1\`  
**Phase Status:** **COMPLETE & INDEPENDENTLY AUDITED (PASS)**

---

## 1. Executive Summary

Phase 33.1 executed targeted, data-only remediation of every verified defect identified during the Phase 33 independent audit of SFT v2 (`C:\orbit_runs\sft_v2\`), producing an independently verified, contamination-free **SFT v2.1** corpus at `C:\orbit_runs\sft_v2_1\processed\`:

- **Dataset size:** **17,292** unique conversations (**15,564 train / 864 val / 864 test**) totaling **1,475,996** assistant-supervised tokens across **English (4,362)**, **Hindi (4,383)**, **Telugu (4,267)**, and **Tamil (4,280)**.
- **Zero cross-split & external leakage:**
  - XQuAD leaked passages across splits: **11 -> 0** (all 175 retained/reviewed XQuAD items clustered by unified raw passage hash + QID into `uc_v21_*`, with 48 split reassignments/removals logged).
  - Cross-split strict LSH (`hamming <= 4, jaccard >= 0.65`): **28 -> 0**.
  - Cross-split wide LSH (`hamming <= 6, jaccard >= 0.55`): **0** (down from 80 full-conversation pairs).
  - Cross-split assistant LSH (`hamming <= 5, jaccard >= 0.62`): **0** (down from 57 pairs).
  - External contamination (`phase27_48`, `phase26_80`, `phase30_v2_test`, `phase30_v1_test`): **0** ID, exact full, exact first-prompt, and LSH (`>= 0.72`) overlaps across all 4 suites (down from 17 exact / 141 LSH against `phase30_v2_test` and 16 exact / 185 LSH against `phase30_v1_test`).
- **Truthful Hindi provenance:** Excluded all **1,000** `aya_coll_indic_paraphrase_hi` records (plus `aya_coll_indic_paraphrase_te` for cross-lingual consistency) rather than misclassifying Samanantar pivot-mined templates as `native_human`. Hindi (`4,383` total) now explicitly reports **462 `native_human_authored` (10.54%)**, **232 `native_human_edited` (5.29%)**, **202 `human_translated` (4.61%)**, **3,320 `machine_translated_human_origin` (75.75%)**, and **167 `programmatic_synthetic` (3.81%)**.
- **Malformation & translation artifact removal:** Eliminated all **24** literal `"None"` turns (`22` records), IndicTrans2 trailing visarga-colon corruptions, AI-assistant/OpenAssistant persona refusals across EN/HI/TE/TA, echo turns, HTML tag corruptions, and within-corpus duplicates (**0** within-corpus exact/norm duplicates; **0** `<=256` token truncation skips).
- **Diverse synthetic reasoning (`< 10%`):** Replaced the 2-template `87/90` multi-turn synthetic blocks with **23 diverse task families** per language (**668 total = 3.86%**, max **10** records per family per language).
- **Cross-lingual balance:** Supervised token exposure max/min ratio improved from **1.202x** in v2 to **1.0877x** overall (**1.0895x** in train).
- **Immutable asset integrity:** All **318 / 318** protected baseline files (v1/v2 SFT corpora, checkpoints, production 8K tokenizer, configs, Phase 26–33 reports, and `ORBIT-LLM` codebase) matched SHA-256 checksums identically before and after remediation (**0** missing, **0** mismatches, clean `git status`).

---

## 2. Strict Asset Protection & Directory Isolation

No files outside `C:\orbit_runs\sft_v2_1\` were modified or created, and no model training, optimizer step, checkpoint creation, or tokenizer training occurred.

| Verification Check | Scope | Before Count | After Count | Missing | Mismatches |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Protected SHA-256 Manifest (`manifests/protected_hashes_before.json` vs `reports/protected_hashes_after.json`) | `sft_v1`, `sft_v2` (incl. `phase33_audit`), `pretraining_v1/v2`, `tokenizer_production_v1`, `configs/`, `orbit/`, `scripts/`, Phase 26–31 benchmarks & reports | 318 | 318 | **0** | **0** |
| `ORBIT-LLM` Repository Working Tree (`git status --short`) | Source repository at `C:\Users\LOQ\OneDrive\Desktop\LLM_anti\ORBIT-LLM` | Clean | Clean | — | **0 modified** |

### Isolated Directory Layout (`C:\orbit_runs\sft_v2_1\`)

| Subdirectory | Files | Total Bytes | Key Contents |
| :--- | :---: | :---: | :--- |
| `raw/` | 35 | 743,162,612 | Staged JSONL snapshots from upstream HF revisions + 8 v2.1 programmatic JSONLs |
| `filtered/` | 2 | 27,969,565 | `sft_v2_1_curated_pool.jsonl`, `filter_audit.json` |
| `processed/` | 3 | 28,614,655 | `train.jsonl`, `val.jsonl`, `test.jsonl` |
| `manifests/` | 3 | 96,232 | `protected_hashes_before.json`, `source_manifest.json`, `sft_v2_1_dataset_manifest.json` |
| `reports/` | 4 | — | `cross_split_case_classification.json`, `remediation_reassignment_log.json`, `protected_hashes_after.json`, `phase33_1_remediation_report.md` |
| `audit/` | 5 | 43,680 | `audit_structure_and_quality.json`, `audit_leakage_and_contamination.json`, `audit_provenance_and_tokens.json`, `audit_sft_dataset_compat.json`, `v2_1_samples_for_review.md` |

### Processed Split Checksums & File Inventory

| Split | Records | Bytes | SHA-256 | UTF-8 / JSON Errors |
| :--- | :---: | :---: | :--- | :---: |
| `train.jsonl` | 15,564 | 25,755,172 | `ef1c5e7b8c56b81f66ee90dc66babb8a84e672bcec9c5cc536331bced5df9331` | 0 / 0 |
| `val.jsonl` | 864 | 1,431,786 | `14fdcda62b8c34e0d9b1d9a12118d0f07c79281aac0b63948c2faddc5e19b0a7` | 0 / 0 |
| `test.jsonl` | 864 | 1,427,697 | `43bdaaf938bcfb7704628c09f732f2e98eddd75bc56e928fc48df485c07e6033` | 0 / 0 |
| **Total** | **17,292** | **28,614,655** | — | **0 / 0** |

---

## 3. Hindi Provenance Correction (`aya_coll_indic_paraphrase` Exclusion)

Phase 33 revealed that SFT v2's claimed `37.55%` Hindi `native_human` share (`1,651 / 4,397`) conflated:
1. **1,000** `aya_coll_indic_paraphrase_hi` records (`22.74%` of Hindi), which derive from automatically pivot-mined Samanantar paraphrases (`ai4bharat/IndicParaphrase`) wrapped in 3 rigid Aya templates (`"दुसरे"` spelling error, 100% quote-wrapped strings).
2. **210** post-edited `aya_dataset_hi` `re-annotations` combined uncritically with **441** scratch-written `original-annotations`.

### Forensic Inspection of `aya_coll_indic_paraphrase`

Direct inspection of `aya_coll_indic_paraphrase_hi` (`1,000` records in v2) confirmed:
- **797 / 1,000 (79.7%)** were pure word-bag permutations differing only in word order/quotes.
- Among the remaining **203** non-permutation pairs, **98.3%** still had normalized Jaccard similarity `> 0.85` (only **17** pairs `<= 0.85` and only **6** pairs `<= 0.75`).
- **Decision:** Excluded **100%** of `aya_coll_indic_paraphrase_hi` (0 retained in v2.1) and likewise excluded `aya_coll_indic_paraphrase_te` for cross-lingual provenance hygiene rather than allowing templated permutation pairs to distort Hindi SFT supervision or falsely inflate native-human statistics.

### Truthful 7-Category Provenance Breakdown (SFT v2.1 vs SFT v2)

All records in SFT v2.1 carry explicit provenance metadata (`provenance_category`, `annotation_type`, `original_language`, `is_human_written`, `is_human_origin`, `is_translated`, `is_synthetic`, `provenance_note`) strictly using the 7 standardized provenance labels: `native_human_authored`, `native_human_edited`, `human_translated`, `machine_translated_human_origin`, `machine_generated`, `programmatic_synthetic`, `uncertain`.

In `CohereForAI/aya_dataset`, raw `annotation_type == "original-annotations"` maps strictly to `native_human_authored`, whereas `annotation_type == "re-annotations"` (human edits/rewrites of existing prompts/responses) maps strictly to `native_human_edited`.

| Provenance Category | EN (4,362) | HI (4,383) | TE (4,267) | TA (4,280) | Total (17,292) | Overall Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `native_human_authored` | 4,004 (91.79%) | **462 (10.54%)** | 2,500 (58.59%) | 1,906 (44.53%) | 8,872 | 51.31% |
| `native_human_edited` | 191 (4.38%) | **232 (5.29%)** | 620 (14.53%) | 627 (14.65%) | 1,670 | 9.66% |
| `human_translated` | 0 (0.00%) | **202 (4.61%)** | 0 (0.00%) | 0 (0.00%) | 202 | 1.17% |
| `machine_translated_human_origin` | 0 (0.00%) | **3,320 (75.75%)** | 980 (22.97%) | 1,580 (36.92%) | 5,880 | 34.00% |
| `machine_generated` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 | 0.00% |
| `programmatic_synthetic` | 167 (3.83%) | **167 (3.81%)** | 167 (3.91%) | 167 (3.90%) | 668 | 3.86% |
| `uncertain` | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 | 0.00% |

**Hindi honesty note:** True human-authored/post-edited native Hindi accounts for **694 / 4,383 (15.83%)** (**462** from-scratch + **232** human re-annotations) because open permissive human Hindi instruction data (`aya_dataset_hi`, `1,153` raw rows) is genuinely scarce after context-256 and quality filtering (`750` cleaned, `694` deduplicated & retained). We did not artificially manufacture or mislabel machine-translated/paraphrased Hindi to meet a quota.

---

## 4. Cross-Split & XQuAD Leakage Remediation

### Phase 33 Cross-Split Pair Classification (`reports/cross_split_case_classification.json`)

Every flagged cross-split finding from Phase 33 was independently inspected and classified prior to remediation:

| Phase 33 Finding Set | Pairs / Groups | A (Genuine Dup) | B (Near-Dup) | C (Shared Passage) | D (Short Template) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XQuAD Shared Passages (`xquad_11`) | 11 | 0 | 0 | **11** | 0 |
| Strict Full-Conv LSH (`lsh_28`) | 28 | **6** | **12** | **2** | **8** |
| Assistant-Only Overlap (`asst_shared_57`) | 57 | **49** | **6** | **2** | 0 |
| Shared First-Prompt Overlap (`shared_prompt_30`) | 30 | 0 | **21** | 0 | **9** |

### Multi-Layer Union-Find Clustering & Blind Contamination Blocking

1. **XQuAD Raw Passage & Cross-Lingual QID Clustering:** Parsing raw `xquad_en.jsonl` (`1,190` rows) and `xquad_hi.jsonl` (`1,190` rows) assigns a deterministic SHA-256 `passage_cluster_hash` (`xquad_p_*`) to every context paragraph and links parallel EN/HI items via both exact raw paragraph hash AND shared SQuAD/XQuAD `qid`. Of **175** XQuAD items processed across candidate/retained pools, **48** were reassigned or deduplicated (`19` moved to `train`, `4` to `val`, `3` to `test`, `22` removed during dedup/filtering; `126` remained in `train`, `1` remained in `val`), guaranteeing every shared passage resides strictly in a single split (`reports/remediation_reassignment_log.json`).
2. **Global Provenance-Priority Deduplication + 3-View Union-Find:** Before splitting, exact normalized conversation hashes, `IndicAlign` vs `OASST1` turn-1 prompt overlap (`dup_oasst_t1_prompt` preferentially kept native/human-source over translated duplicates), and long assistant response hashes (`>= 18` chars) were deduplicated. Remaining candidates formed **15,773** unified clusters (max cluster size **48**, **446** cross-lingual clusters) merging exact prompt matches, XQuAD/TyDiQA shared passage hashes/QIDs, 64-bit SimHash + Jaccard LSH across three independent views (**full conversation** `ham <= 6, j >= 0.55`, **assistant response** `ham <= 5, j >= 0.62`, **first user prompt** `ham <= 4, j >= 0.65`), and cross-lingual `mt_science_followup` topic IDs.
3. **Blind Benchmark Exclusion:** Exact normalized conversation/prompt strings, LSH (`hamming <= 6, jaccard >= 0.70`), and record IDs from `phase27_48`, `phase26_80`, `sft_v1/processed_v2/test.jsonl` (`phase30_v2_test`), and `sft_v1/processed/test.jsonl` (`phase30_v1_test`) were excluded from all candidate pools using 6-gram span blocking on actual content blocks (not template headers).

### Independent Leakage Verification (`audit/audit_leakage_and_contamination.json`)

| Leakage / Contamination Check | Phase 33 (v2) | Phase 33.1 (v2.1) | Status |
| :--- | :---: | :---: | :---: |
| XQuAD cross-split passage leaks | 11 | **0** | PASS |
| Cross-split `xquad_qid` / raw passage / cluster / group / ID overlap | Detected | **0** | PASS |
| Within-corpus duplicate IDs / exact / norm conversations | 0 exact (`307` train dup asst) | **0** | PASS |
| Cross-split strict LSH (`ham <= 4, jaccard >= 0.65`) | 28 | **0** | PASS |
| Cross-split wide LSH (`ham <= 6, jaccard >= 0.55`) | 80 (full LSH sweep) | **0** | PASS |
| Cross-split assistant LSH (`ham <= 5, jaccard >= 0.62`) | 57 | **0** | PASS |
| Cross-split exact first-prompt / exact long-assistant (`>= 18ch`) | Present | **0** | PASS |
| External `phase27_48` / `phase26_80` overlap | 0 / 0 | **0 / 0** | PASS |
| External `phase30_v2_test` (`1,200`) exact / LSH `>= 0.72` | 17 exact / 141 LSH | **0 exact / 0 LSH** | PASS |
| External `phase30_v1_test` (`1,200`) exact / LSH `>= 0.72` | 16 exact / 185 LSH | **0 exact / 0 LSH** | PASS |

---

## 5. Malformation Removal & Telugu / Tamil Multi-Turn Quality Remediation

### Raw Verification of Literal `"None"` Turns & Regex Tightening

- Raw JSONL inspection verified all **24** literal `"None"` turns (`22` unique records across `indic_align_oasst_*` and `aya_dataset_te`) existed verbatim in the upstream Hugging Face data and were not pipeline artifacts.
- Rather than inventing fallback assistant text, Phase 33.1 rejected every record containing empty or literal placeholder turns (`none`, `null`, `nan`, `n/a`, `tbd`) prior to deduplication and cluster construction.
- Filtering also eliminated:
  - IndicTrans2 visarga-colon corruptions (regex tightened to catch trailing `ஃ` / `ః` followed by whitespace, punctuation, or Latin characters—e.g. `'అనుకుంటున్నానుః\n'`, `'விஷயங்கள் உள்ளனஃ'`—while preserving legitimate Tamil ஃ (`அஃது`, `ஃப`) and Telugu Sanskritic visarga words (`దుఃఖం`, `పునః`)); this filtered **6,761** corrupted `indic_align_oasst_te` rows, **6,753** `indic_align_oasst_ta` rows, **1,038** `indic_align_dolly_ta`, and **770** `indic_align_dolly_te`.
  - Multilingual AI/OpenAssistant persona & boilerplate refusals across EN/HI/TE/TA (`'भाषा मॉडल'`, `'లాంగ్వేజ్ మోడల్'`, `'மொழி மாதிரி'`, `'திறந்த உதவியாளர்'`, etc.), rejecting **927** `indic_align_oasst_te`, **883** `indic_align_oasst_ta`, **812** `indic_instruct_oasst1_hi`, **738** `indic_align_oasst_hi`, and **246** `indic_align_oasst_en` records.
  - Echo turns (`user == assistant` or near-verbatim echoes), HTML tag corruptions (`html_tag_corruption`), and URLs/codeblocks (`url_or_codeblock`).

### Quality Audit of `v2.1` Multi-Turn TE / TA & Structural Scan (`audit_structure_and_quality.json`)

| Structural / Quality Check | v2 (Phase 33) | v2.1 (Phase 33.1) | Verification Notes |
| :--- | :---: | :---: | :--- |
| Literal `"None"` / empty turns | 24 turns (22 recs) | **0** | Rejected at ingestion |
| Echo turns (within conversation) | 5 in TE/TA OASST | **0** | Rejected before selection |
| Visarga-colon artifacts (`hi`/`te`/`ta`) | Present | **0** | Independently verified via strict regex |
| AI / OpenAssistant persona mentions | Present | **0** | Independently verified across EN/HI/TE/TA |
| Hindi standalone `"द <Title>"` response starts | 0 (1 `hi_da_anywhere`) | **0** | Filtered cleanly (`hi_da_artifact`) |
| HTML tags / U+FFFD replacement / control chars | 0 (`utf8` valid) | **0** | Valid UTF-8 across all splits |
| Telugu multi-turn provenance breakdown | 0 native / 330 MT OASST / 90 synth | **0 native / 360 clean MT OASST / 71 diverse synth (431 total, 10.10%)** | Drawn from 1,089 clean `indic_align_oasst_te` candidates |
| Tamil multi-turn provenance breakdown | 0 native / 330 MT OASST / 90 synth | **0 native / 360 clean MT OASST / 71 diverse synth (431 total, 10.07%)** | Drawn from 1,160 clean `indic_align_oasst_ta` candidates |
| Tamil `ta_quiz_prefix` matches | 133 | **100 (verified clean)** | Inspected manually: genuine native Tamil human Q/A headers (`கேள்வி:/பதில்:`, `வினா:/விடை:`) in `aya_dataset_ta` |

*Transparency note:* Neither `te` nor `ta` has human-authored multi-turn open dialogues available under the vetted permissive licenses, so both still rely on filtered machine-translated `indic_align_oasst_*` (`360` each, `machine_translated_human_origin`) plus **71** diverse programmatic multi-turn dialogues (`programmatic_synthetic`). No synthetic or translated turn is labeled `native_human_authored`.

---

## 6. Diverse Synthetic Reasoning (`< 10%` of Corpus)

Phase 33 flagged v2's **1,140** synthetic records (`5.95%`), especially **87/90** near-identical bus/shop multi-turn dialogues per language. Phase 33.1 replaced them completely with a **23-family programmatic suite** generating **668 total records (3.86% overall; 167 per language)**:

- **11 Multi-Turn Families (`71` per language = `284` total):** `mt_shopping`, `mt_travel`, `mt_bus_route`, `mt_fraction_work`, `mt_work_rate`, `mt_bill_change`, `mt_clock_time`, `mt_stock`, `mt_geometry`, `mt_units`, `mt_science_followup`.
- **12 Single-Turn Families (`96` per language = `384` total):** `st_percent`, `st_age`, `st_ratio`, `st_fraction`, `st_missing`, `st_sequence`, `st_geom_single`, `st_comp_three`, `st_avg_parity`, `st_two_step`, `st_unit_single`, `st_everyday_logic`.
- **Anti-template guarantees:** Maximum **10** examples in any single template family per language (`mt_science_followup`, topic-clustered cross-lingually via `prog_mt_sci_topic_*`), parameterized distinct numbers/entities (`0` duplicate conversations; `1` benign numeric-only overlap `'7'` in Tamil calendar variants *Friday + 7 days* vs *Sunday + 7 days*), explicit equation formatting (`n1 + n2 + n3 = tot`), and verified strict `<= 256`-token fit.
- **Total strict reasoning task coverage (natural + synthetic):** **1,108 records (6.41%)** across 9 reasoning task tags (`347 EN`, `237 HI`, `287 TE`, `237 TA`) plus **118 `closed_qa`** (`63 EN`, `55 HI`).

---

## 7. Split Reconstruction, Length Distribution & Token Exposure Balance

Reconstructing splits at the **15,773** unified cluster boundary (`seed=42`, target `90% train / 5% val / 5% test`) with language-stratified optimization produced:

### Split Sizes & Supervised Tokens (`audit/audit_provenance_and_tokens.json`, `audit/audit_sft_dataset_compat.json`)

| Language | Train Recs | Val Recs | Test Recs | Total Recs | Train Sup Tokens | Val Sup Tokens | Test Sup Tokens | Total Sup Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN** | 3,926 | 218 | 218 | **4,362** | 333,243 | 17,616 | 17,458 | **368,317** |
| **HI** | 3,945 | 219 | 219 | **4,383** | 328,616 | 18,254 | 19,470 | **366,340** |
| **TE** | 3,841 | 213 | 213 | **4,267** | 347,317 | 19,937 | 18,984 | **386,238** |
| **TA** | 3,852 | 214 | 214 | **4,280** | 318,777 | 18,787 | 17,537 | **355,101** |
| **Total** | **15,564** | **864** | **864** | **17,292** | **1,327,953** | **74,594** | **73,449** | **1,475,996** |

### Response Token Distributions & Balance Improvement (v2 -> v2.1)

| Language | Median Resp Toks (v2 -> v2.1) | Mean Resp Toks (v2 -> v2.1) | Short `<=12` Toks Share (v2 -> v2.1) | Supervised Token Share (v2.1) |
| :--- | :---: | :---: | :---: | :---: |
| **EN** | 59.0 -> **69.0** | 77.23 -> **83.35** | 8.45% -> **3.69%** | 24.95% |
| **HI** | 47.0 -> **70.0** | 71.16 -> **82.45** | 6.46% -> **7.12%** | 24.82% |
| **TE** | 58.0 -> **86.0** | 73.14 -> **89.42** | 8.04% -> **4.80%** | 26.17% |
| **TA** | 61.0 -> **69.0** | 75.82 -> **81.87** | 9.31% -> **1.52%** | 24.06% |

- **Supervised token exposure max/min ratio:** **1.0877x** overall (**1.0895x** in train), significantly tighter than v2's **1.202x** (`TE: 386,238` max vs `TA: 355,101` min).
- **Selected Active Sources (35 total raw sources; counts in final `17,292` corpus):**
  - **EN (9 sources):** `aya_dataset_en` (1,800), `databricks_dolly_15k_en` (1,450), `oasst1_en` (450), `gsm8k_en` (180), `indic_align_oasst_en` (150), `tydiqa_en` (100), `orbit_programmatic_reasoning_v2_1_en` (96), `orbit_programmatic_multiturn_v2_1_en` (71), `xquad_en` (65).
  - **HI (8 sources):** `indic_instruct_dolly_hi` (2,300), `aya_dataset_hi` (694), `indic_instruct_oasst1_hi` (650), `indic_align_oasst_hi` (300), `xquad_hi` (202), `orbit_programmatic_reasoning_v2_1_hi` (96), `orbit_programmatic_multiturn_v2_1_hi` (71), `aya_coll_closedbook_qa_hi` (70).
  - **TE (10 sources):** `aya_dataset_te` (2,350), `indic_align_dolly_te` (550), `indic_align_oasst_te` (360), `aya_coll_telugu_jokes_te` (330), `aya_coll_telugu_poems_te` (240), `tydiqa_te` (150), `orbit_programmatic_reasoning_v2_1_te` (96), `orbit_programmatic_multiturn_v2_1_te` (71), `aya_coll_closedbook_qa_te` (70), `aya_coll_telugu_riddles_te` (50).
  - **TA (8 sources):** `aya_dataset_ta` (2,400), `indic_align_dolly_ta` (1,150), `indic_align_oasst_ta` (360), `thirukkural_instruct_ta` (120), `orbit_programmatic_reasoning_v2_1_ta` (96), `orbit_programmatic_multiturn_v2_1_ta` (71), `aya_coll_closedbook_qa_ta` (70), `aya_coll_tamil_stories_ta` (13).

### Disposition of Phase 32 v2 Records (`reports/remediation_reassignment_log.json`)

Of v2's **19,170** records: **8,303** remained in the same split, **1,932** moved across splits to preserve unified clusters, **5,795** were dropped via quality/dedup/rebalance filters, **2,000** were excluded via `aya_coll_indic_paraphrase` removal (`hi` + `te`), and **1,140** legacy synthetics were replaced by **668** v2.1 synthetics; **7,057** newly cleaned records were promoted from staged raw sources.

---

## 8. `SFTDataset` & Pipeline Compatibility Verification

Independent validation through the unmodified `ORBITTokenizer` (`checkpoints/tokenizer_production_v1`, 8K vocab) and `SFTDataset` / `create_sft_dataloader` (`orbit/training/sft_dataset.py`) with `max_length=256`, `COMPACT_ROLE_FORMAT`, and `ignore_index=-100`:

| Split | Records Loaded | Skipped | Supervised Tokens | EOS Targets | DataLoader EOS Sum | Vocab ID Range | Batch Checks | Max Sequence Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train.jsonl` | 15,564 | **0** | 1,327,953 | 17,220 | **17,220** | `[0, 7999]` (`valid_8k=true`) | **PASS** | `<= 255` (`<= 256`) |
| `val.jsonl` | 864 | **0** | 74,594 | 938 | **938** | `[0, 7999]` (`valid_8k=true`) | **PASS** | `<= 255` (`<= 256`) |
| `test.jsonl` | 864 | **0** | 73,449 | 932 | **932** | `[0, 7999]` (`valid_8k=true`) | **PASS** | `<= 255` (`<= 256`) |

---

## 9. Remaining Honest Limitations & Phase 34 Training Readiness

### Residual Limitations (Observed, Not Concealed)
1. **Hindi native human scarcity:** Only **15.83%** of Hindi (`462` authored + `232` human-edited) is native Hindi human origin; **75.75%** (`3,320` rows) remains translated from human English sources (`indic_instruct_*`, `indic_align_oasst_hi`, `aya_coll_closedbook_qa_hi`), because large permissively licensed native Hindi instruction corpora do not yet exist in the vetted upstream sources.
2. **Telugu and Tamil lack native human multi-turn dialogues:** Native human multi-turn count is **0** for `te` and `ta`; all **360** natural multi-turn examples per language come from strictly filtered translated OpenAssistant (`indic_align_oasst_{te,ta}`) complemented by **71** diverse programmatic multi-turn dialogues each.
3. **Capacity ceiling (`~13.82M` params, `context_length=256`):** Context window caps long reasoning chains and forces natural exclusion of longer Telugu Jokes/Poems/Tamil Stories (`1,056` Tamil stories exceeded char bounds).
4. **Residual colloquial translation phrasing:** Removing visarga-colon corruptions, `"None"`, echoes, and AI refusals cleanly eliminated structural failures, though translated OpenAssistant/Dolly turns can still preserve translated idioms relative to pure native text.

### Phase 34 Execution Readiness

`C:\orbit_runs\sft_v2_1\processed\` is **READY** for controlled Phase 34 SFT training without touching any code in `ORBIT-LLM`:
- `scripts/sft.py` directly accepts `--train-jsonl`, `--val-jsonl`, `--checkpoint-dir`, `--log-dir`, `--init-from-weights`, `--epochs`, `--max-steps`, `--warmup-steps`, and `--preflight-only`.
- With `train = 15,564` records and effective batch size `32` (`batch_size=8`, `grad_accum=4`), 1 epoch corresponds to ~486 optimizer steps (e.g., ~1,458–1,948 steps for 3–4 epochs into a dedicated isolated output folder such as `C:\orbit_runs\sft_v2_1\phase34_training\`).
- `test.jsonl` (`864` records, **0** cross-split or benchmark leakage) remains strictly held out for post-training evaluation.

---

**Final Phase 33.1 Verdict:** **PASS — READY FOR CONTROLLED PHASE 34 MULTILINGUAL SFT TRAINING** (contingent upon preserving `sft_v1`, `sft_v2`, pretrained checkpoints, tokenizer, and `test.jsonl` untouched).
