# Phase 33 — Independent SFT v2 Dataset Audit & Training Readiness Verification Report

## EXECUTIVE VERDICT: **CONDITIONALLY READY (TECHNICAL PIPELINE PASS / REMEDIATION RECOMMENDED BEFORE PRODUCTION SFT)**

An independent, strictly read-only audit of [C:\orbit_runs\sft_v2\](file:///C:/orbit_runs/sft_v2) confirms that **SFT v2** achieves major structural improvements over `sft_v1` (zero UTF-8/JSON/schema errors, zero Phase 27/26 benchmark contamination, balanced `1.20x` cross-lingual token exposure, elimination of Hindi `"द <Word>"` and AI-refusal boilerplate, and 100% compatibility with `SFTDataset` and the 8K production tokenizer).

**However, this audit cannot endorse Phase 32's unqualified `PASS` claim.** Direct inspection of raw metadata, source papers, and all `19,170` processed records uncovered four material findings that require transparent correction or targeted cleanup (`sft_v2.1`) before an authoritative training run:

1. **Hindi Native-Human Overstatement (`37.55%` Claim Not Strictly Justified)**: Only **`431 / 4,397` (`9.80%`)** Hindi records are strict from-scratch Devanagari-prompt `original-annotations` in `aya_dataset_hi` (`441 = 10.03%` incl. `10` English-prompt original annotations; **`651 = 14.81%`** including `210` human post-edited `re-annotations`). The remaining `1,000` records counted toward `37.55%` come from `templated_indic_paraphrase_hi` (`22.74%`), which wraps automatically Samanantar-pivot-mined sentences (`IndicParaphrase`) in 3 fixed prompt templates—with `100%` quote-wrapped outputs and **`797 / 1,000` (`79.70%`) pure word-order permutations**.
2. **24 Literal `"None"` Placeholder Turns Across 22 Records**: Untranslated/null assistant and user turns survived cleanup as the literal string `"None"` (primarily `indic_align_oasst_{ta,te,hi}` code prompts plus `2` `aya_dataset_te` unanswerable QA records).
3. **Unremediated Cross-Split Leakage (`11` XQuAD Passages + `28` Strict LSH Pairs + `57` Assistant Overlaps)**: Contrary to Phase 32's `0`-leakage report, `11` XQuAD context passages are split across `train`/`val`/`test` (because `conversation_group_id` used per-question `xquad_ctx_<qid>`), `28` cross-split pairs exceed Phase 32's own `hamming <= 4, jaccard >= 0.65` threshold (including `5` with `hamming = 0, jaccard = 1.0`), and `57` cross-split pairs share near-identical assistant responses (`jaccard >= 0.70`).
4. **Telugu & Tamil Multi-Turn Limitations (`0` Native Human Dialogues)**: All `420` `te` and `420` `ta` multi-turn dialogues are either IndicTrans2-translated OpenAssistant (`330` each, containing `17` `"None"` turns, echo loops, `25`/`32` AI-refusal mentions, and literal mistranslations) or programmatic synthetic (`90` each, `96.67%` generated from just 2 arithmetic word-problem templates).

---

## 1. Strict Safety Rules & Protected Asset Verification

- **Execution Constraints**: Zero training steps, zero optimizer runs, zero modifications to checkpoints, tokenizer, `sft_v1`, `ORBIT-LLM` repo (`git status --short` clean), or Phase 32 raw/filtered/processed data. All Phase 33 outputs reside strictly under [phase33_audit](file:///C:/orbit_runs/sft_v2/phase33_audit).
- **Protected Asset Audit** ([phase33_protected_assets_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_protected_assets_audit.json)):
  - Verified **132 / 132** unique protected file paths against both [phase32_protected_asset_hashes.json](file:///C:/orbit_runs/sft_v2/reports/phase32_protected_asset_hashes.json) and [protected_hashes_before.json](file:///C:/orbit_runs/sft_v2/manifests/protected_hashes_before.json): **`0` mismatches, `0` missing files**.
  - Verified **29 / 29** Phase 32 raw JSONL files in `C:\orbit_runs\sft_v2\raw\` against [source_manifest.json](file:///C:/orbit_runs/sft_v2/manifests/source_manifest.json): **`0` SHA-256 or record-count mismatches**.
  - Verified live presence and integrity of `checkpoints/tokenizer_production_v1/`, `C:\orbit_runs\sft_v1\phase29_training\checkpoints\`, `C:\orbit_runs\pretraining_v1\`, `C:\orbit_runs\pretraining_v2\`, `sft_eval_benchmark.json`, `evaluation_config.json`, `filtered/` (`2` files), and `processed/` (`3` files).

---

## 2. Dataset Structure, Checksums & Split Integrity

Source: [phase33_structure_and_integrity.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_structure_and_integrity.json), [phase33_xquad_and_strict_lsh_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_xquad_and_strict_lsh_audit.json)

| Split | Records (Expected) | Bytes (Match P32) | Live SHA-256 (Match P32) | `en` / `hi` / `te` / `ta` |
|---|---:|---:|---|---|
| [train.jsonl](file:///C:/orbit_runs/sft_v2/processed/train.jsonl) | `17,252` (`17,252`) | `26,049,721` (**Yes**) | `695f3551f8c22b6d648a319c891d9294f2d7f186e751700ffd03530b235382e7` (**Yes**) | `4,388` / `3,957` / `4,500` / `4,407` |
| [val.jsonl](file:///C:/orbit_runs/sft_v2/processed/val.jsonl) | `959` (`959`) | `1,432,121` (**Yes**) | `351cd552c4155ef98a4f7c3c2cff3c85d3ba714215c8045b15eae239674f93b7` (**Yes**) | `244` / `220` / `250` / `245` |
| [test.jsonl](file:///C:/orbit_runs/sft_v2/processed/test.jsonl) | `959` (`959`) | `1,453,960` (**Yes**) | `fa2a8092f2d3381dfd5da05ef322bc889d327100d77e2dc41a31d23cb6a30fc6` (**Yes**) | `244` / `220` / `250` / `245` |
| **Total** | **`19,170`** (`19,170`) | `28,935,802` | — | **`4,876` / `4,397` / `5,000` / `4,897`** |

### Structural Checks (`PASS`)
- `0` UTF-8 decode errors, `0` JSON parse failures, `0` missing required schema fields, `0` disallowed language tags (`{en, hi, te, ta}`).
- `0` speaker-alternation errors, `0` empty turns, `0` `U+FFFD` replacement characters, `0` unexpected control characters.
- `0` within-split duplicate IDs, `0` global exact-duplicate conversations, `0` cross-split ID / `conversation_group_id` / `unified_cluster_id` overlaps.

### Integrity Defects Discovered Independently (`WARN / REMEDIATE`)
- **Broken `"None"` Placeholder Turns (`24` turns across `22` records)**: Exact case-insensitive `"None"` content appears in `10` Tamil (`indic_align_oasst_ta`: `9` train, `1` test), `9` Telugu (`7` `indic_align_oasst_te` train; `2` `aya_dataset_te` `train`/`test`), and `5` Hindi (`indic_align_oasst_hi`: `4` train, `1` val). Typically these are Python/C++/Terraform/Linux coding prompts whose assistant turn became `"None"` during upstream extraction/translation.
- **Cross-Split XQuAD Shared-Passage Leakage (`11` passages)**: `10` `xquad_hi` passages and `1` `xquad_en` passage appear in both `train` and `val`/`test` under distinct `xquad_ctx_<question_id>` group IDs and distinct `unified_cluster_id`s (e.g., Broncos–Steelers, Peyton Manning, Kenya child labor, `P ⊆ NP`). Two `xquad_hi` items (`train` vs `val`) share both the same Broncos passage and the identical answer `"न्यू इंग्लैंड पैट्रिओट्स"`.
- **Cross-Split Strict LSH Pairs (`28` pairs at `hamming <= 4, jaccard >= 0.65`; `80` at `ham <= 6, jac >= 0.55`)**: Includes **`5` pairs with `hamming = 0, jaccard = 1.0`** (`aya_dataset_{en,te,ta}` differing only in quotation marks or colon spacing: e.g., `aya_train_tel_797` vs `aya_train_tel_135987`; `aya_train_eng_52918` vs `56847`; `aya_test_tel_739` vs `aya_train_tel_166015`; `aya_train_tam_80969` vs `85148`; plus Malay-text pair `aya_train_eng_36033` vs `3451` inside `aya_dataset_en`).
- **Cross-Split Shared Prompts & Responses**: `30` exact normalized first-turn user prompts span `train` vs `val`/`test` (mostly repeated OpenAssistant prompts across sibling conversation trees), and `57` pairs (`asst_jaccard >= 0.70`, `len >= 6` shingles) share near-identical multi-sentence assistant answers across splits (e.g., identical `aya_coll_telugu_jokes_te` jokes under reworded titles and identical `aya_dataset_hi` Newton's third law answer in `3` train + `1` test).

---

## 3. Hindi Provenance Investigation (`4,397` Records)

Source: [phase33_hindi_provenance_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_hindi_provenance_audit.json)

Phase 32 classified **`1,651 / 4,397` (`37.55%`)** Hindi records as `native_human`, combining `aya_dataset_hi` (`651`) and `aya_coll_indic_paraphrase_hi` (`1,000`). Independent inspection of raw files and upstream documentation shows those two sources do not share the same provenance:

1. **`aya_dataset_hi` (`651` = `14.81%`, 34 distinct `user_id` contributors)**:
   - **`original-annotations`: `441` (`10.03%`)** — Brand-new from-scratch annotations on the Aya Annotation Platform. Of these, **`431` (`9.80%`)** have Devanagari Hindi prompts, while **`10` (`0.23%`)** contain pure English creative-writing prompts (e.g., `aya_train_hin_12038`, `54275`) paired with Hindi responses.
   - **`re-annotations`: `210` (`4.78%`)** — Human post-edits of pre-existing/xP3/templated seeds (including English prompts like `aya_train_hin_33083` `"Create a narrative..."` and explicit English-to-Hindi translation prompts `117307`, `82816`, `199341`, `174402`, `94623`, `87086`).
   - **Internal redundancy**: `24` exact duplicate assistant responses and `235` within-source pairs with prompt/response word Jaccard `>= 0.75` (including identical responses across `original-annotations` and `re-annotations`, e.g., `aya_train_hin_33951` vs `5232`, and 4 near-copies of the climate-change QA).
2. **`aya_coll_indic_paraphrase_hi` (`1,000` = `22.74%`) — `native_human` Claim Refuted**:
   - Originates from `CohereForAI/aya_collection (templated_indic_paraphrase)`, which wraps `ai4bharat/IndicParaphrase` (IndicNLG Suite, Kumar et al. 2022) in **3 programmatic Hindi instruction templates** (`template_id` `1: 338`, `2: 328`, `3: 334`; template 1 contains typo `"दुसरे"`).
   - Upstream `IndicParaphrase` was **automatically mined via English-pivot / back-translation matching over Samanantar parallel corpora**, not originally authored as native human instruction-response pairs.
   - Direct audit of all `1,000` records shows **`1,000 / 1,000` (`100%`)** wrap the assistant response in literal double quotes `"..."`, **`797 / 1,000` (`79.70%`)** are **pure word-bag permutations** (`Counter(in_words) == Counter(out_words)` with zero lexical novelty and occasional disfluent word order), **`966 / 1,000`** have input-output word Jaccard `>= 0.90` (`mean = 0.9892`), and **`68` pairs** are near-duplicate Samanantar news templates (`"सूचना मिलते ही पुलिस..."`, including `shingle3_jaccard = 0.759` across `train` and `test`).
   - *(Note: `aya_coll_indic_paraphrase_te` (`1,000`) has the same `IndicParaphrase` upstream origin, though its Telugu targets show `0` pure word-bag permutations and lack quote wrappers; without it, Telugu human-curated share is `61.30%` rather than `81.30%`.)*

### Reconciled Hindi Provenance Breakdown (`4,397` Total)

| Category | Records | Share (%) | Assessment & Evidence |
|---|---:|---:|---|
| **Measurement A (Strictest Native Human-Authored)** | **`431`** (`441` all orig) | **`9.80%`** (`10.03%`) | `aya_dataset_hi` `original-annotations` written from scratch (`431` Devanagari prompts; `10` EN prompts). |
| **`aya_dataset_hi` Human Post-Edited (`re-annotations`)** | `210` | `4.78%` | Human-edited Hindi over pre-existing/xP3/EN seeds (`aya_dataset_hi` max defensible total = **`651` / `14.81%`**). |
| **Measurement B (Broader Native-Language Human-Origin)** | **`651`** *(or `1,651`)* | **`14.81%`** *(or `37.55%`)* | **`14.81%`** cleanly human-curated native Hindi (`aya_dataset_hi`); reaches **`37.55%`** *only* by counting `1,000` templated Samanantar-pivot-mined sentences as transformed native-language text. |
| **Uncertain / Programmatically Templated & Mined** | `1,000` | `22.74%` | `aya_coll_indic_paraphrase_hi` (automated Samanantar pivot mining + 3 templates; `79.7%` pure word permutation). |
| **Human-Translated (`xquad_hi`)** | `110` | `2.50%` | Human-translated SQuAD QA. |
| **Machine-Translated Human-Origin (`IndicTrans2`)** | `2,366` | `53.81%` | `indic_instruct_dolly_hi` (`1,555`), `indic_instruct_oasst1_hi` (`580`), `indic_align_oasst_hi` (`161`), `aya_coll_closedbook_qa_hi` (`70`). |
| **Programmatic Synthetic** | `270` | `6.14%` | `orbit_programmatic_reasoning_v2_hi` (`210`), `orbit_programmatic_multiturn_v2_hi` (`60`). |

**Hindi Cleaning Verification**: Confirmed **`0` `"द <Word>"` start artifacts** (`1` benign mid-sentence transliteration `"सिंथेसिस ऑफ़ द एलिमेंट्स इन स्टार्स"` in `aya_dataset_hi`) and **`0` Hindi AI-refusal boilerplate hits**.

---

## 4. Telugu and Tamil Multi-Turn Quality (`420` `te`, `420` `ta`)

Sources: [phase33_multiturn_quality_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_multiturn_quality_audit.json), [phase33_multiturn_samples_for_review.md](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_multiturn_samples_for_review.md)

| Metric | `te` Native | `te` Translated OASST | `te` Prog. Synthetic | `ta` Native | `ta` Translated OASST | `ta` Prog. Synthetic |
|---|---:|---:|---:|---:|---:|---:|
| **Count (`train/val/test`)** | **`0`** | **`330`** (`292/23/15`) | **`90`** (`75/6/9`) | **`0`** | **`330`** (`292/21/17`) | **`90`** (`76/7/7`) |
| **Exchanges (`2` / `3`)** | — | `327` / `3` | `90` / `0` | — | `329` / `1` | `90` / `0` |
| **Valid Speaker Alternation** | — | `330 / 330` | `90 / 90` | — | `330 / 330` | `90 / 90` |
| **Dropped `< 2` Exch. at `ctx=256`** | — | `0` | `0` | — | `0` | `0` |
| **Avg Total Tokens (`Max`)** | — | `186.54` (`256`) | `109.16` (`127`) | — | `181.87` (`256`) | `113.82` (`118`) |
| **Placeholder `"None"` / `<=3`-tok Asst Turns** | — | `16` (`7` `"None"`) | `0` | — | `17` (`10` `"None"`) | `0` |
| **Repeated Turns Inside Conv** | — | `3` | `0` | — | `2` | `0` |
| **AI-Refusal / Persona Mentions** | — | `25` | `0` | — | `32` | `0` |
| **Visarga / Colon Glitches** | — | `16` | `0` | — | `70` | `0` |
| **Duplicate Turn-1 Prompts** | — | `47` (`283` unique) | `2` (`88` unique) | — | `44` (`286` unique) | `1` (`89` unique) |

### Qualitative Assessment
- **Native Human Multi-Turn**: **`0 / 420`** in Telugu and **`0 / 420`** in Tamil (confirmed across all sources).
- **Translated OpenAssistant (`indic_align_oasst_{te,ta}`)**: While many everyday Q&A dialogues (e.g., `indic_align_oasst_te_19555`, `ta_4156`, `ta_10490`) retain coherent 2-turn context, **serious quality defects remain**:
  - Broken `"None"` outputs on coding/roleplay prompts (`indic_align_oasst_te_2268`, `11725`, `15285`; `ta_662`, `8338`, `13986`, `16803` where both Turn-2 user and assistant are `"None"`).
  - Verbatim echo dialogue (`indic_align_oasst_te_7579` echoes user questions in both assistant turns).
  - High OpenAssistant/LLM self-reference (`25` `te`, `32` `ta`) and literal IndicTrans2 mistranslations (*Jaws* -> `"தாடை"`, `"a walking dead"` -> `"నడక చనిపోయిన"`, `"148 million km"` -> `"148 కిమీ"`, Elmer Fudd pun `"இரு சக்கரங்கள் செய்கிறேன்"`, plus untranslated English spam `"discover the secret..."` in `indic_align_oasst_te_9369`).
- **Programmatic Synthetic (`orbit_programmatic_multiturn_v2_{te,ta}`)**: Script purity is `100%`, arithmetic and context tracking across turns are exact (`0` `"None"`, `0` refusal noise, `0` visarga errors), and no length inflation occurs—but **`87 / 90` (`96.67%`)** in both languages rely on just **2 fixed arithmetic skeletons** (`bus passengers` `44`, `book+pen discount` `43`, plus `3` static science prompts), including one Tamil `(26, 12)` Turn-1 collision between `train` and `test`.

---

## 5. Contamination, Token Distribution, Reasoning & Training Readiness

Source: [phase33_comprehensive_checks.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_comprehensive_checks.json)

- **External Contamination (`PASS`)**:
  - **Phase 27 48-prompt benchmark**: `0` IDs, `0` exact full/prompt matches, `0` LSH (`jaccard >= 0.72`) hits.
  - **Phase 26 80-prompt benchmark**: `0` exact matches, `0` LSH (`jaccard >= 0.72`) hits.
  - **Phase 30 `sft_v1/processed_v2/test.jsonl` & `processed/test.jsonl`**: `0` ID overlaps, `0` exact full-conversation overlaps (`17` / `16` generic shared single-turn OASST/Dolly user prompts paired with different trees/responses).
- **Token Exposure, Length & Templates (`PASS`)**:
  - Supervised tokens (`train+val+test` = `1,447,313`): `en = 381,874`, `ta = 376,626`, `te = 371,127`, `hi = 317,686` (**`1.20x` max/min ratio**, vs `1.58x` in `sft_v1`).
  - Assistant content token medians & `<= 12`-token share (without EOS; add `+1` when counting `<|eos|>`):
    - `en`: median `59.0`, `<= 12` content tokens **`8.45%` (`412`)**
    - `hi`: median `47.0`, `<= 12` content tokens **`6.46%` (`284`)**
    - `te`: median `58.0`, `<= 12` content tokens **`8.04%` (`402`)**
    - `ta`: median `61.0`, `<= 12` content tokens **`9.31%` (`456`)**
  - Tamil `"விடை:"`/`"பதில்:"` prefix count dropped from `52.02%` (`v1`) to **`133 / 4,897` (`2.72%`)** (`181 = 3.70%` anywhere). Note that `90` programmatic multi-turn items represent only minor top openings (`"இப்போது பேருந்தில்"` `44`, `"மொத்தச் செலவு"` `43`).
- **Reasoning Subset (`8.24% < 10%`)**: Verified `1,580 / 19,170` across 10 task categories (`288` multi-turn follow-up, `256` simple numerical, `242` everyday logic, `196` basic arithmetic, `180` GSM8K, `158` HotpotQA, `112` comparison, `84` unit conversion, `52` closed-book QA, `12` explanation). Arithmetic values are verified accurate; note minor Hindi slot-grammar mismatches in `orbit_programmatic_reasoning_v2_hi` (`"एक डिब्बे में 98 कुर्सियाँ"`, `"कितनी पृष्ठ"`, `"नेहा आया"`).
- **`SFTDataset` & DataLoader Compatibility (`PASS`, No Training Run)**:
  - Loaded `train.jsonl` (`17,252`, `skipped=0`, `1,307,761` supervised tokens, `18,718` `<|eos|>` targets), `val.jsonl` (`959`, `skipped=0`, `69,647` supervised tokens, `1,046` `<|eos|>`), and `test.jsonl` (`959`, `skipped=0`, `69,905` supervised tokens, `1,041` `<|eos|>`).
  - Verified vocab IDs within `[0, 7999]`, max sequence length `<= 256`, 100% padding and position-0 prompt headers masked `-100`, and exact batch tensor shapes via `create_sft_dataloader`.
  - **Config Note**: [sft_config.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/configs/sft_config.json) still defaults to `C:\orbit_runs\sft_v1\processed\...`; any Phase 34 launcher invocation must explicitly supply `--train-jsonl`, `--val-jsonl`, `--checkpoint-dir`, and `--log-dir`.

---

## 6. Readiness Verdict & Concrete Pre-Training Remediation Checklist

While `scripts/sft.py` can ingest `C:\orbit_runs\sft_v2\processed\{train,val}.jsonl` immediately without runtime errors, **we recommend a brief targeted `sft_v2.1` cleanup (preserving `sft_v2` read-only) before spending compute on Phase 34 SFT**:

1. **Remove Broken Placeholder & Echo Turns**: Filter out the `22` records (`24` turns) containing literal `"None"` (`indic_align_oasst_*`, `aya_dataset_te`) and echo loop `indic_align_oasst_te_7579`.
2. **Repair Cross-Split Leakage**: Regroup XQuAD by normalized passage hash rather than `xquad_ctx_<qid>` (`11` leaked passages) and merge the `28` strict LSH / `57` cross-split assistant-response pairs into unified clusters before splitting so `val`/`test` losses are strictly uncontaminated.
3. **Correct Hindi Provenance Labels & Paraphrase Formatting**: Re-classify `aya_coll_indic_paraphrase_{hi,te}` honestly as `templated_pivot_mined_paraphrase` (not `native_human`), distinguish `aya_dataset` `re-annotations` from `original-annotations`, optionally strip `"..."` quote wrappers / filter pure `797` word-bag permutations in Hindi paraphrases, and source genuine native Hindi instruction dialogues if `>= 35%` strict native Hindi remains a gating requirement.
4. **Harden Indic Multi-Turn Cleanliness**: Drop remaining OpenAssistant AI-refusal/persona turns (`25` `te`, `32` `ta`) and visarga-colon glitches (`16` `te`, `70` `ta`), and document `orbit_programmatic_multiturn_v2_{te,ta}` honestly as synthetic two-template state-tracking examples rather than open-domain Telugu/Tamil conversation.

---

### Complete Phase 33 Audit Artifacts (`C:\orbit_runs\sft_v2\phase33_audit\`)
- [phase33_dataset_audit_report.md](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_dataset_audit_report.md)
- [phase33_protected_assets_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_protected_assets_audit.json)
- [phase33_structure_and_integrity.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_structure_and_integrity.json)
- [phase33_xquad_and_strict_lsh_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_xquad_and_strict_lsh_audit.json)
- [phase33_hindi_provenance_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_hindi_provenance_audit.json)
- [phase33_multiturn_quality_audit.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_multiturn_quality_audit.json)
- [phase33_multiturn_samples_for_review.md](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_multiturn_samples_for_review.md)
- [phase33_comprehensive_checks.json](file:///C:/orbit_runs/sft_v2/phase33_audit/phase33_comprehensive_checks.json)
