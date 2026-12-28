# Phase 28.2 — Source-Aware Grouping Root Cause & Design Proposal

**Audit Date**: `2026-12-28`  
**Inspected Pipeline Scripts**: `scratch/acquire_sft_sources.py`, `scratch/filter_and_audit_sft_corpus.py`, `scratch/balance_and_split_sft.py`  
**Constraint Verification**: Strictly analysis only — no datasets or checkpoints were altered.

---

## 1. Root Causes: Why Existing `conversation_group_id` Failed

Inspection of Phase 28 acquisition and filtering code identified **four distinct grouping failures**:

### 1.1 `xquad_ctx_<qid>` Assigned Per-Question IDs Instead of Passage Hashes
- In `acquire_sft_sources.py` (`L482`), both `xquad_en` and `xquad_hi` set:
  `"conversation_group_id": f"xquad_ctx_{row.get('id', idx)}"`
- In Google XQuAD / SQuAD v1.1, `row["id"]` is unique per **(paragraph, question)**, not per paragraph. While parallel EN–HI translations sharing the same `qid` stayed linked via `preassigned_groups`, **different questions on the identical Wikipedia context paragraph** received distinct IDs (e.g., `xquad_ctx_57286951ff5b5019007da20e` vs `...20f`).
- **Full-Corpus Impact**: Beyond the `10` XQuAD pairs caught at SimHash/Jaccard `>= 0.85`, an exact context-hash scan over all `24,000` processed rows revealed **`43` XQuAD Wikipedia paragraphs** (`23` `xquad_en` + `20` `xquad_hi`) currently spanning multiple splits!

### 1.2 `databricks_dolly_15k_en` & `indic_instruct_dolly_hi` Used Per-Row IDs on Closed-QA Passages
- In `acquire_sft_sources.py` (`L162`, `L528`), Dolly closed-QA rows set `dolly_{idx}` and `dolly_row_{id}` without hashing non-empty `context` paragraphs (`\n\nContext:\n...` / `\n\nसंदर्भ:\n...`).
- **Full-Corpus Impact**: **`8` additional shared closed-QA contexts** (`3` `databricks_dolly_15k_en` incl. Pair 7 + `5` `indic_instruct_dolly_hi`) currently span multiple splits.

### 1.3 Cross-Source Passage Overlap Between `tydiqa_te` and `aya_dataset_te`
- `tydiqa_te` cleanly grouped within itself via `tydiqa_te_{sha1(ctx)[:12]}` (`L375`).
- However, `CohereForAI/aya_dataset` includes human re-annotations of TyDiQA Telugu passages formatted differently (`"<question>\nPassage about <title>:\n\n<passage>"`, Pairs 19–20) or inverted so the **full TyDiQA context paragraph becomes the Aya assistant output** (Pair 21, `"r శివుడికి మొత్తం ఎన్ని రూపాలు ఉన్నాయి?,"`). Because `aya_dataset` received `aya_{user_id}_{idx}` (`L113`), it bridged `tydiqa_te` (`train`) and `aya_dataset_te` (`test`).

### 1.4 Superficial Prefix Wrappers & `near_dup_fingerprint` Sensitivity
- `aya_dataset` assigned row-unique `aya_{user_id}_{idx}`, separating `original-annotations` from `re-annotations` by other annotators (`user_id` differs).
- In `filter_and_audit_sft_corpus.py` (`L187–198`, `L380–385`), exact first-prompt dedup (`u0_norm`) failed when annotators added wrappers (`"வினா:"`, `"கேள்வி:"`, `"Continue the paragraph:"`, `"इस कहानी को पूरी कीजिये :"`), and `near_dup_fingerprint` retained only the **3 lexically smallest 12-char blake2b shingles** — so adding a 10-char prefix or trailing `"Answer:"` altered the minimum-3 shingle set (`Pairs 1–6, 12–18, 22–26, 32, 34–39`).

---

## 2. Proposed 5-Layer Source-Aware Unified Grouping Specification

Replace independent heuristic keys with a **deterministic Union-Find equivalence graph** over candidate records before train/val/test splitting:

1. **Layer 1 — Preserved Source Tree / Structural Group IDs**: Keep existing tree/couplet identifiers for `oasst1_en` (`oasst1_{tree_id}`), `indic_instruct_oasst1_hi`, `thirukkural_instruct_ta` (`thirukkural_ta_{couplet}`), and `tydiqa_{lang}`.
2. **Layer 2 — Context-Paragraph SHA-1 Key (Closed-QA / Reading Sources)**: Extract normalized context paragraphs (`Context:`, `संदर्भ:`, `సందర్భం:`, `"Passage about ...:\n"`) for `xquad_en`, `xquad_hi`, `tydiqa_en`, `tydiqa_te`, `databricks_dolly_15k_en`, `indic_instruct_dolly_hi`, and `aya_dataset_te`. Link all records sharing `sha1(lang + ":" + norm_ctx)[:12]` (`len >= 40`).
3. **Layer 3 — Cross-Source Passage Stem Key (Telugu TyDiQA ↔ Aya Bridge)**: For `te` (and extensible to other Indic languages), compute a `120`-character normalized stem hash on BOTH extracted prompt passages **and** Aya assistant outputs (`len >= 50`), catching inverted passage-in-answer pairs like Pair 21 (`tydiqa_te` ↔ `aya_dataset_te`).
4. **Layer 4 — Cross-Lingual XQuAD SQuAD-ID Bridge**: Link `xquad_qid:{qid}` across `xquad_en` and `xquad_hi` so parallel EN–HI questions and all same-paragraph SQuAD questions transitively share one unified cross-lingual passage cluster.
5. **Layer 5 — Wrapper-Stripped Canonical Prompt Hash + SimHash LSH Edges**:
   - Strip known language framing wrappers (`வினா:`, `விடை:`, `கேள்வி:`, `பதில்:`, `ప్రశ్న:`, `प्रश्न:`, `Question:`, `Answer:`, continuation wrappers) and hash normalized core prompts (`len >= 16`).
   - Run 4×16-bit LSH `compute_char_simhash64` (`Hamming <= 4`) + `char_ngram_jaccard(..., ngram_size=5) >= 0.85` across `(prompt + assistant)` and union any matching edge.

---

## 3. Verified Dry-Run Cluster Topology Over the `24,000` Corpus

Executing this exact 5-layer Union-Find clustering read-only in memory over `C:\orbit_runs\sft_v1\processed\` produced:
- **Total Records**: `24,000` -> **`22,407` Unified Clusters** (`21,187` singletons + `1,220` multi-item clusters)
- **Maximum Cluster Size**: `16` (parallel EN+HI multi-question XQuAD paragraph groups)
- **Cross-Lingual XQuAD Paragraph Clusters**: `59`
- **Previously Cross-Split Clusters Detected Across All 5 Layers**: **`191`** (capturing all `39` SimHash-Jaccard pairs, all `51` exact-context split groups, wrapper-stripped pairs, and cross-lingual XQuAD groups)
- **Residual Cross-Split Unified Group Leaks Once Assigned Whole**: **`0`**
