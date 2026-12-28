# Phase 28 — Step 1: SFT Dataset Source Audit

**Audit Date**: `2026-12-28`  
**Target Languages**: English (`en`), Hindi (`hi`), Telugu (`te`), Tamil (`ta`)  
**Policy Constraints Applied**: Verified permissive licenses (`Apache 2.0`, `CC BY 4.0`, `CC BY-SA 3.0/4.0`); strictly exclude proprietary LLM-distilled outputs (`OpenAI/GPT-3.5/GPT-4`, `Claude`, `Llama-2` synthetic) and non-commercial (`CC-BY-NC`) components; inspect per-subset licenses rather than assuming one dataset-wide license.

---

## 1. Evaluation of User-Specified Candidate Datasets

| Dataset | HF Revision SHA | Declared License | Target Languages Covered | Provenance (Human vs Synthetic) | Decision & Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CohereForAI/aya_dataset`** | `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` | **`apache-2.0`** | `eng` (`3,944` train + `250` test)<br>`hin` (`1,153` train)<br>`tel` (`8,439` train + `250` test)<br>`tam` (`14,133` train) | **100% Human-annotated** (`crowdsourced` & `expert-generated`: original annotations + human re-annotations) | **SELECTED (Primary Core)** — Clean Apache 2.0 human instruction pairs covering all 4 target languages (`28,169` raw EN/HI/TE/TA pairs; `131.77 MB` download). Notice strong human `tam` (`14,133`) & `tel` (`8,689`) coverage, while `hin` (`1,153`) needs supplementation. |
| **`databricks/databricks-dolly-15k`** | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | **`cc-by-sa-3.0`** | `en` (`15,011` rows) | **100% Human-written** by Databricks employees across 8 instruction categories | **SELECTED (EN Core)** — Clean open-license human instruction data (`12.48 MB` JSONL); subsample/cap in balancing so EN stays near `25%`. |
| **`OpenAssistant/oasst1`** | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | **`apache-2.0`** | `en` (`37,815` non-synthetic clean messages); **`0`** `hi` / `te` / `ta` | Crowd-sourced conversation trees; includes explicit `synthetic: bool` flag (filter strictly `synthetic == False`) | **SELECTED (EN Multi-Turn)** — Reconstructs true multi-turn user/assistant trees (`39.67 MB` train+val parquets) teaching natural EOS & context carry-over; cap EN volume cleanly. |
| **`ai4bharat/indic-instruct-data-v0.1`** | `82cd1437a0a59eec714dfa9521b6efcdc907de00` | **`None` (Mixed per subset!)** | `en`, `hi` only (**no `te` or `ta`**) | **Mixed** — see component audit below | **PARTIAL / SUBSET-ONLY SELECTION**:<ul><li>**EXCLUDE `anudesh`**: Llama-2-70B generated responses (synthetic LLM output).</li><li>**EXCLUDE `lm_sys`**: Derived from `lmsys-chat-1m` (GPT/proprietary LLM outputs + chat license terms).</li><li>**EXCLUDE `wikihow`**: Scraped wikiHow content (typically `CC-BY-NC-SA` non-commercial).</li><li>**EXCLUDE `hh-rlhf`, `flan_v2`**: Preference/NLP template dumps (`hh-rlhf` not clean QA; `flan_v2` `166.8 MB` bulky template tasks).</li><li>**INCLUDE ONLY `dolly/hi` (`15,011` rows, `19.16 MB`, inherits `CC BY-SA 3.0`) & `oasst1/hi` (`20,128` rows, `57.80 MB`, inherits `Apache 2.0`, filtered to `synthetic == False`)**: Both are `IndicTrans2` translations of our verified human `Dolly-15k` & `OASST1` sources with explicit back-translation `chrF++` quality metrics, explicitly tagged `is_translated = True` solely to supplement the `1,153`-row Hindi shortage without proprietary LLM distillation.</li></ul> |

---

## 2. Evaluation of Additional Open Sources Investigated

| Candidate Dataset | HF Revision SHA | License | Languages | Provenance & Quality Findings | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`google-research-datasets/tydiqa`** (`secondary_task`) | `da78f23f9119` | **`apache-2.0`** | Native `telugu` (`669` val; check train) + `english` (`440` val; check train) + others | **100% Native Human Wikipedia QA** (native speakers wrote questions before seeing passages); `25.67 MB` train + `2.37 MB` val GoldP parquets (`primary_task` skipped to avoid unnecessary `2.6 GB` download). | **SELECTED (Native TE + EN QA)** — Adds genuine non-translated Telugu reading/QA examples. |
| **`ai4bharat/IndicQA`** | `d7e91454f5c8` | **`cc-by-4.0`** | `hi` (`1,052` answerable / `1,547` QAs), `te` (`1,398` / `1,734`), `ta` (`1,277` / `1,804`) | **100% Human-created Indic QA** (`2.55–2.97 MB` JSON per language). | **SELECTED (Native HI/TE/TA QA)** — Compact, permissive, native Indic QA (requires filtering passages exceeding `256` tokens). |
| **`google/xquad`** | `51adfef1c128` | **`cc-by-sa-4.0`** | `hi` (`0.31 MB`), `en` (`0.20 MB`) | **Human professional translations** of SQuAD v1.1 paragraphs/QA pairs. | **SELECTED (Human HI + EN QA)** — High-quality parallel human QA pairs (`~1,190` pairs/lang); group parallel IDs before splitting. |
| **`aitamilnadu/thirukkural_instruct`** | `a8597d20309c` | **`apache-2.0`** | `ta` (`3,990` rows, `0.54 MB` zip) | Aya Open Science Tamil community dataset templating classical Thirukkural couplets & commentaries (`expert-generated` + templated). | **SELECTED (Conditional/Capped Tamil Cultural QA)** — Subject to strict template deduplication/capping in Step 3 so repetitive prompt templates do not skew Tamil. |
| **`aitamilnadu/tamil_stories`** | `fc87d12fe538` | **`apache-2.0`** | `ta` (`1,202` rows, `2.46 MB` zip) | Volunteer-tagged Tamil short stories (`~14.5 MB` uncompressed; `12 KB/story`). | **DEFERRED / OPTIONAL** — Story full-texts largely exceed `256` tokens; check if short title/character subset fits only if needed. |
| **`CohereLabs/aya_collection_language_split`** | `a3af2fde4b4c` | **`apache-2.0`** | `english`, `hindi`, `tamil`, `telugu` | `155 GB` full repo (`~1.6–2.0 GB` per single Indic language) mixing `aya_dataset`, templated NLP datasets, and NLLB machine translations. | **NOT NEEDED NOW** — Unnecessarily huge (`~450–850 MB` per shard) relative to `aya_dataset` + `IndicQA` + `TyDiQA` + `XQuAD`, which already supply pure human `eng`, `tel`, `tam`, and `hin`. |
| **`dheepakkaran/TamilTech-QA`** | `a73e451b2e58` | `cc-by-4.0` | Romanized Tanglish + EN | `92%` YouTube Tanglish comments + **`8% GPT`**; written predominantly in Latin script rather than Tamil `\u0B80-\u0BFF`. | **EXCLUDED** — GPT fraction + Latin script weakens Tamil script consistency goals. |
| **`10xtechnologieS/telugu_instruction_dataset`** | `a618ee52c09e` | `apache-2.0` | `te` (`~6.9k` rows) | Hardcoded third-party `"Luuka"` voice assistant persona + `.claude/settings.json` in repo (unverified synthetic persona data). | **EXCLUDED** — Third-party persona contamination & unverified synthetic origin. |
| **`VenkataRamanaKurumallajaddangi/telugu-instructions-pure`** | `4e2ba029f945` | `apache-2.0` | `te` (`72,524` rows) | Derived directly from `yahma/alpaca` & `teknium/GPTeacher` (OpenAI GPT-3.5/GPT-4 distilled outputs). | **EXCLUDED** — Proprietary OpenAI LLM synthetic origin violates ORBIT policy. |

---

## 3. Summary of Selected Acquisition Set (`~296 MB` Total Download)
1. `CohereForAI/aya_dataset` (`eng`, `hin`, `tel`, `tam`) — `Apache 2.0`, 100% human.
2. `databricks/databricks-dolly-15k` (`en`) — `CC BY-SA 3.0`, 100% human.
3. `OpenAssistant/oasst1` (`en`, `synthetic == False`) — `Apache 2.0`, 100% human multi-turn.
4. `google-research-datasets/tydiqa` (`secondary_task`: `telugu`, `english`) — `Apache 2.0`, 100% native human QA.
5. `ai4bharat/IndicQA` (`hi`, `te`, `ta` answerable) — `CC BY 4.0`, 100% native human QA.
6. `google/xquad` (`hi`, `en`) — `CC BY-SA 4.0`, 100% human-translated QA.
7. `ai4bharat/indic-instruct-data-v0.1` (`dolly/hi` `CC BY-SA 3.0` + `oasst1/hi` `Apache 2.0` `synthetic == False`, high `chrF++`) — IndicTrans2 Hindi supplementation explicitly marked `is_translated = True`.
8. `aitamilnadu/thirukkural_instruct` (`ta`) — `Apache 2.0`, Aya Open Science Tamil cultural QA (to be deduplicated/capped cleanly).
