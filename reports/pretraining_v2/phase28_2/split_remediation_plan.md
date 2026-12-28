# Phase 28.2 — Deterministic Split Remediation Plan (Non-Destructive Dry Simulation)

**Audit Date**: `2026-12-28`  
**Preservation Confirmation**: Existing `C:\orbit_runs\sft_v1\processed\{train,val,test}.jsonl` remain completely untouched. No files were overwritten or regenerated.

---

## 1. Remediation Objectives & Constraints

Should clean split remediation be authorized prior to (or following) SFT, the procedure must satisfy all six constraints:
1. Eliminate all `39` cross-split SimHash-Jaccard pairs (`12 A`, `27 B`) **and** all `51` exact-context multi-split groups (`xquad_en`, `xquad_hi`, `dolly_en`, `dolly_hi`) **and** `tydiqa_te ↔ aya_te` bridges (`0` cross-split unified cluster leaks).
2. Preserve exact **`5,400 / 300 / 300`** train/val/test language counts across `en`, `hi`, `te`, `ta` (`25.00%` each).
3. Preserve representative source diversity inside `val` and `test`.
4. Introduce **`0` artificial duplicates**.
5. Keep the `48`-prompt locked Phase 27 evaluation benchmark (`sft_eval_benchmark.json`) strictly excluded (`0` hits).
6. Operate purely deterministically (`seed = 42`) into a separately versioned path (e.g., `C:\orbit_runs\sft_v1\processed_v2\`) if authorized later, preserving `processed/` as historical baseline.

---

## 2. Evaluated Reassignment Strategies (Verified In-Memory Dry Runs)

We tested two deterministic strategies on the `22,407` source-aware unified clusters (`scratch/remediation_dry_run.json` & `scratch/remediation_option2_dry_run.json`):

### Option 1: Minimal-Churn Majority-Split Cluster Pull
- Pull every multi-split unified cluster into its current majority split (tie-breaking `train > test > val` to protect evaluation purity), then move degree-1 unclustered singletons only (`seed = 42`) to restore exact `5,400 / 300 / 300`.
- **Outcome**: `401` net records move (`1.671%` churn), `0` cross-split leaks, exact `5,400 / 300 / 300`.
- **Drawback Detected**: Because 3–5-question XQuAD paragraph clusters naturally had majority in `train` (90%), pulling them into `train` depleted `xquad` presence in `val`/`test` (`xquad_en` fell from `16`/`13` to `3`/`2`; `xquad_hi` fell from `11`/`15` to `4`/`1`).

### Option 2 (RECOMMENDED): Source-Stratified Unified Cluster Reassignment
1. Build the 5-layer Union-Find unified clusters (`22,407` clusters; `191` cross-split clusters total).
2. Unify all non-XQuAD cross-split clusters (`aya_*`, `dolly_*`, `tydiqa_te ↔ aya_te`) into their majority split (tie-break `train > test > val`).
3. Assign whole cross-lingual **XQuAD clusters** (`59` EN+HI context-paragraph clusters) deterministically with `random.Random(42)` targeting ~5% (`~16 EN, ~8 HI`) whole into `val` and ~5% (`~17 EN, ~8 HI`) whole into `test`, and remainder into `train`.
4. Rebalance each language's exact **`5,400 / 300 / 300`** counts strictly using **unclustered singletons** (`len(cluster) == 1`, sorted & seeded deterministically with `seed = 42`), so cluster invariants can never be broken during quota balancing.

---

## 3. Verified Option 2 Post-Remediation Telemetry (Simulated Only)

| Metric | Original `processed/` | Simulated `Option 2` |
| :--- | :---: | :---: |
| **Total Unique Records (`0` duplication)** | `24,000` | `24,000` |
| **Split Counts (`en / hi / te / ta`)** | `5,400 / 300 / 300` each | **`5,400 / 300 / 300` exact each** |
| **Net Records Changing Split** | `0` (baseline) | **`408` (`1.700%` of corpus)** |
| **Cross-Split SimHash (`<=4`) + Jaccard (`>=0.85`) Pairs** | `39` (`17 tv / 21 tt / 1 vt`) | **`0`** |
| **Cross-Split Exact-Context Multi-Split Groups** | `51` (`23 xq_en / 20 xq_hi / 3 dolly_en / 5 dolly_hi`) | **`0`** |
| **Cross-Split Unified Cluster Leaks** | `191` clusters | **`0`** |
| **Phase 27 Evaluation Benchmark Hits** | `0` | **`0`** |

### Verified Source Preservation Inside `val` & `test` (Option 2 vs Original)

| Source ID | Original (`Train / Val / Test`) | Option 2 Simulated (`Train / Val / Test`) |
| :--- | :---: | :---: |
| `aya_dataset_en` | `2,445 / 129 / 120` | `2,452 / 127 / 115` |
| `oasst1_en` | `1,254 / 60 / 69` | `1,252 / 62 / 69` |
| `databricks_dolly_15k_en` | `963 / 66 / 67` | `964 / 65 / 67` |
| `tydiqa_en` | `440 / 29 / 31` | `440 / 29 / 31` |
| `xquad_en` | `298 / 16 / 13` | `292 / 17 / 18` |
| `aya_dataset_hi` | `670 / 42 / 42` | `670 / 41 / 43` |
| `indic_instruct_dolly_hi` | `3,244 / 168 / 179` | `3,237 / 170 / 184` |
| `indic_instruct_oasst1_hi` | `1,344 / 79 / 64` | `1,341 / 80 / 66` |
| `xquad_hi` | `142 / 11 / 15` | `152 / 9 / 7` |
| `aya_dataset_te` | `3,844 / 227 / 213` | `3,850 / 225 / 209` |
| `tydiqa_te` | `1,556 / 73 / 87` | `1,550 / 75 / 91` |
| `aya_dataset_ta` | `4,867 / 276 / 257` | `4,871 / 273 / 256` |
| `thirukkural_instruct_ta` | `533 / 24 / 43` | `529 / 27 / 44` |

---

## 4. Documented Compromises & Operational Recommendation
- **Compromises**:
  1. `408` records (`1.70%`) shift splits, meaning any re-split (`processed_v2/`) invalidates SHA-256 parity with `processed/` and should be versioned separately if applied.
  2. Retention vs Deletion: Option 2 keeps all `24,000` distinct records intact (keeping `A`-class distinct questions over the same paragraph together inside one split and keeping `B`-class Aya paraphrases together rather than deleting them); `within_split` paraphrases (`~207` SimHash pairs) remain valid multi-view training data inside `train` unless explicitly deduplicated down below `24,000`.
  3. Recomputing `sft_dataset_manifest.json` + exact SHA-256 hashes is required if Option 2 is materialized in a future authorized phase.
