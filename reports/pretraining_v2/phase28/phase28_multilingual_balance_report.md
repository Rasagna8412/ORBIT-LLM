# Phase 28 — Step 4: Multilingual SFT Balancing Report

**Balancing Seed**: `42`  
**Total Balanced SFT Records**: **`24,000`** (`21,600` train / `1,200` val / `1,200` test)  
**Total Assistant-Supervised Response Tokens**: **`1,601,637`**  
**Artificial Duplication**: **Strictly `0` records duplicated**

---

## 1. Distribution A (Sample Counts) & Distribution B (Assistant Response Tokens)

Clean unique candidate pools after Step 3 filtering were: `en = 17,344`, `hi = 11,128`, `ta = 9,491`, and `te = 7,689`. To guarantee **`25.00%` per-language sample parity without duplicating any low-resource record**—and without over-weighting short `7`-token extractive TyDiQA spans (`3,405` in `te`) or repetitive classical Thirukkural couplets (`2,407` in `ta`)—each language was balanced cleanly to **`6,000` samples**:

| Language | Sample Count (`A. Sample %`) | Split (`Train / Val / Test`) | Assistant Supervised Tokens (`B. Token %`) | Mean Prompt+Response Input Len | Mean Assistant Response Tokens | Multi-Turn Samples |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English (`en`)** | `6,000` (**`25.00%`**) | `5,400 / 300 / 300` | `443,571` (**`27.69%`**) | `134.34` | `73.93` | `217` |
| **Hindi (`hi`)** | `6,000` (**`25.00%`**) | `5,400 / 300 / 300` | `503,833` (**`31.46%`**) | `141.50` | `83.97` | `207` |
| **Telugu (`te`)** | `6,000` (**`25.00%`**) | `5,400 / 300 / 300` | `336,712` (**`21.02%`**) | `140.96` | `56.12` | **`0`** |
| **Tamil (`ta`)** | `6,000` (**`25.00%`**) | `5,400 / 300 / 300` | `317,521` (**`19.82%`**) | `95.57` | `52.92` | **`0`** |
| **Total** | **`24,000` (`100%`)** | **`21,600 / 1,200 / 1,200`** | **`1,601,637` (`100%`)** | `128.09` | `66.73` | `424` |

---

## 2. Exact Source Composition Within Each Language Quota (`6,000` Each)

- **English (`6,000`)**: `aya_dataset_en` (`2,694`, 100%) + `oasst1_en` (`1,383`, 100%) + `databricks_dolly_15k_en` (`1,096` category-stratified) + `tydiqa_en` (`500` group-sampled) + `xquad_en` (`327`, 100%).
- **Hindi (`6,000`)**: `aya_dataset_hi` (`754`, 100%) + `xquad_hi` (`168`, 100%) + `indic_instruct_oasst1_hi` (`1,487`, 100%) + `indic_instruct_dolly_hi` (`3,591`, category-stratified highest `chrF++ >= 55`).
- **Telugu (`6,000`)**: `aya_dataset_te` (`4,284`, 100% of clean generative Telugu) + `tydiqa_te` (`1,716` passage-grouped native Telugu QA; `1,689` remaining short-span TyDiQA rows held back to keep generative instructions `71.4%` of Telugu).
- **Tamil (`6,000`)**: `aya_dataset_ta` (`5,400` group-sampled from `7,084` human Aya pairs) + `thirukkural_instruct_ta` (`600` unique-couplet Tamil instructions capped at `10%`).

---

## 3. Honest Documentation of Residual Data Gaps & Asymmetries

1. **Multi-Turn Dialogue Shortage in Telugu and Tamil (`0` rows vs `217` EN / `207` HI)**: Neither `CohereForAI/aya_dataset`, `tydiqa`, `thirukkural_instruct`, nor `OpenAssistant/oasst1` provides license-clean human multi-turn dialogues in Telugu or Tamil. Future multi-turn SFT in TE/TA will require native multi-turn curation or cross-turn synthesis verification; Phase 29 must monitor whether EN/HI multi-turn pairs transfer turn-continuation behavior to TE/TA on the `conversational_continuation` benchmark.
2. **Hindi Native Instruction Dependence on `IndicTrans2` Translation (`84.6%` translated vs `15.4%` native human)**: Because `CohereForAI/aya_dataset` had only `1,153` raw (`754` clean unique) Hindi rows, `5,078 / 6,000` Hindi examples come from high-`chrF++` (`>= 55.0`) IndicTrans2 translations of permissive human Dolly/OASST1 rather than native Hindi authorship (`xquad_hi` `168` + `aya_hi` `754` = `922` native/human-translated).
3. **Token-Share Spread (`19.82% TA`, `21.02% TE` vs `27.69% EN`, `31.46% HI`)**: Even at exact `25%` sample counts, Telugu/Tamil responses average `52.9–56.1` supervised tokens vs `73.9` (EN) and `84.0` (HI) because `aya_ta` contains concise answers and `tydiqa_te` contributes extractive QA spans (`~6.9` tok mean). Because we intentionally avoided duplicating TE/TA samples, Phase 29 validation must evaluate **per-language masked SFT validation loss, EOS termination, and benchmark accuracy independently for EN, HI, TE, and TA**.
