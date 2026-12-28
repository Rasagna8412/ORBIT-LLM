# Phase 28.3 — Controlled Split Remediation & Isolated Optimizer Smoke Test Report

**Audit Date**: `2026-12-28`  
**Status**: **COMPLETE (SFT Training NOT Started)**  
**Deliverables Directory**: `C:\orbit_runs\pretraining_v2\reports\phase28_3\`  
- [unified_cluster_quality_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/unified_cluster_quality_audit.json)  
- [split_reassignment_manifest.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/split_reassignment_manifest.json)  
- [processed_v2_integrity.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/processed_v2_integrity.json)  
- [source_distribution_comparison.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/source_distribution_comparison.json)  
- [optimizer_smoke_test_results.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/optimizer_smoke_test_results.json)  
- [protected_asset_hashes.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/protected_asset_hashes.json)

---

## 1. Step 1 — Pre-Remediation Unified Clustering Quality Verification

Before applying Option 2, we audited all `22,407` clusters (`21,187` singletons + `1,220` multi-item clusters) formed by our 5-layer Union-Find equivalence graph over the `24,000` records ([unified_cluster_quality_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/unified_cluster_quality_audit.json)):

- **Cluster Size Histogram**: `1: 21,187`, `2: 996`, `3: 159`, `4: 28`, `5: 19`, `6: 7`, `7: 5`, `8: 4`, `12: 1`, `16: 1`.
- **Largest Clusters (`size = 16`, `12`, `8`)**: Verified `100%` coherence — the size-16 cluster groups parallel English & Hindi XQuAD questions over the identical Lady Gaga / Marlee Matlin Super Bowl context paragraph; the size-12 cluster groups Peyton Manning Super Bowl parallel XQuAD questions; size-8 clusters group Tesla/Edison and Southern California Sports XQuAD paragraphs.
- **Transitive Clusters (`diameter >= 3` across multiple edge types: `42`)**: All reflect XQuAD `context_sha1` + `xquad_qid` transitive bridging across EN/HI paragraphs.
- **Multi-Source Clusters (`77`) & Multi-Language Clusters (`59`)**: Exclusively parallel `xquad_en ↔ xquad_hi` groups (`59`) and `tydiqa_te ↔ aya_dataset_te` shared Telugu passages (`ISRO`, `Shiva`). Verified **`0` unexpected non-XQuAD multi-language merges** and **`0` unexpected cross-source merges**.
- **SimHash / `core_prompt` Clusters (`138`)**: Lowest pairwise prompt+answer Jaccard clusters (`0.1085–0.4082`) were manually inspected and confirmed to share the **identical core Tamil question** (e.g., `"தமிழோவியம் கவிதையில் நும்மை மிகவும் ஈர்த்த அடிகள் குறித்து எழுதுக."`, `"அச்சு எழுத்துக்களில் வெளியான முதல் இந்திய மொழி?"`, `"தமிழ்நாட்டின் மாநில பறவை எது?"`) answered differently by different annotators — **`0` false over-merges**.

---

## 2. Step 2 & Step 3 — Option 2 Remediation (`processed_v2/`) & Independent Audit

Option 2 (**Source-Stratified Unified Cluster Reassignment**, `seed = 42`) materialized clean splits into `C:\orbit_runs\sft_v1\processed_v2\` (`train.jsonl`, `val.jsonl`, `test.jsonl`, `sft_dataset_manifest.json`) while leaving `C:\orbit_runs\sft_v1\processed\` untouched. A complete reassignment ledger (`408 / 24,000 = 1.700%` records moved: `train->test: 96`, `train->val: 104`, `val->train: 98`, `val->test: 7`, `test->train: 102`, `test->val: 1`) is recorded in [split_reassignment_manifest.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/split_reassignment_manifest.json).

### Independent Before vs. After Comparison ([processed_v2_integrity.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/processed_v2_integrity.json))

| Verification Dimension | Original `processed/` | Remediated `processed_v2/` |
| :--- | :---: | :---: |
| **Total Verified Records (`0` duplication)** | `24,000` | **`24,000`** |
| **Unique Record IDs / Unique Conversations** | `24,000 / 24,000` | **`24,000 / 24,000`** |
| **Record Payloads Identical to Original** | Baseline | **`24,000 / 24,000` (`0` mismatches)** |
| **Language Quotas (`en / hi / te / ta`)** | `5,400 / 300 / 300` each | **`5,400 / 300 / 300` exact each** |
| **Total Supervised Assistant+EOS Tokens** | `1,601,637` (`24,426` EOS) | **`1,601,637` (`24,426` EOS)** (`1,440,304` train / `79,428` val / `81,905` test) |
| **Cross-Split Unified-Cluster Leaks** | `191` clusters | **`0`** |
| **Cross-Split Exact-Context Multi-Split Groups** | `51` contexts | **`0`** |
| **Cross-Split SimHash (`<=4`) + 5-gram Jaccard (`>=0.85`)** | `39` (`17 tv / 21 tt / 1 vt`) | **`0`** |
| **Cross-Split Exact Duplicate Conversations** | `0` | **`0`** |
| **Cross-Split `near_dup_fingerprint` (3-min-shingle)** | `1` (benign `<40`-char Tamil suffix) | `1` (same benign `"Album"` vs `"array"` `"தமிழில் மொழிபெயர்க்கவும்"` suffix collision; `0` `train`-vs-`val` hits) |
| **Locked Benchmark Overlap (`136` Phase 25–27 prompts)** | `0` | **`0`** |

### Dataset Hashes (`processed_v2/`)
- **`train.jsonl`** (`21,600` records, `28,335,766` bytes): `bc95134eca90345759d2aa2410338fbd467f71aac0ec92f3d622890f7c4098ab`
- **`val.jsonl`** (`1,200` records, `1,566,565` bytes): `097b06ee62bb36243c4638f96cc2e448cf69e53c7c7c964b210a018b65bab4fc`
- **`test.jsonl`** (`1,200` records, `1,600,294` bytes): `8cf5b31f7203b552d2a0323ae7847389dc170c21f0196630ed57ba1dd959b262`

### Source Distribution Preservation ([source_distribution_comparison.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/source_distribution_comparison.json))
- All `13` sources remain well-represented across `train`, `val`, and `test`, with maximum split delta within `±10` rows (`train`), `±3` rows (`val`), and `±8` rows (`test`):
  - `xquad_en`: `298 / 16 / 13` -> **`292 / 17 / 18`**
  - `xquad_hi`: `142 / 11 / 15` -> **`152 / 9 / 7`** (unavoidable variance of `-8` test XQuAD HI items because parallel multi-question EN+HI XQuAD paragraphs moved as atomic units of up to 16 items).
  - Every other source (`aya_*`, `dolly_*`, `oasst1_*`, `tydiqa_*`, `thirukkural`) shifted by `<= 7` items across `21,600` train and `<= 5` across `1,200` val/test.

---

## 3. Step 4 — Isolated One-Step Optimizer Smoke Test (`v0.2 best` Copy)

Executed in an ephemeral `tempfile.TemporaryDirectory()` (`scratch/phase28_3_step4_optimizer_smoke.py`) loading `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` read-only onto CUDA (`RTX 3050 6GB`) with `processed_v2\train.jsonl`, `bf16` AMP, `batch_size=8`, `gradient_accumulation_steps=4`, `AdamW` (`lr=3e-5, wd=0.01, betas=(0.9,0.95)`), and cosine warmup scheduler (`warmup_steps=150, total_steps=2025`):

| Smoke Test Metric | Observed Empirical Value |
| :--- | :--- |
| **Model-Only CUDA Allocated** | `53.37 MB` |
| **Post-Backward Allocated / Reserved** | `155.92 MB` / `1,010.00 MB` |
| **Post-`optimizer.step()` Allocated / Reserved** | `265.49 MB` / `1,040.00 MB` |
| **Steady Allocated After `zero_grad()` (`live_adamw_state_delta`)** | `209.50 MB` (`+156.13 MB` live AdamW FP32 states) |
| **Actual Peak CUDA Allocated VRAM** | **`727.52 MB`** (`5,415.98 MB` headroom below `6,143.5 MB`) |
| **Actual Peak CUDA Reserved VRAM** | **`1,040.00 MB`** (`1.016 GB`) |
| **Host RAM RSS (`start -> after dataset -> after step`)** | `517.93 MB -> 872.33 MB -> 2,175.27 MB` |
| **Available Host RAM (`start -> end`)** | `4.17 GB -> 2.55 GB` |
| **Complete Optimization Step Time (`4` accum microbatches)** | `1,234.45 ms` (includes first-step CUDA/AdamW initialization); temp ckpt save `240.48 ms` (`165,942,783` bytes) |
| **Numerical & Scheduler Check (`2,593` valid supervised tokens)** | `step_loss = 3.346342`, `grad_norm = 2.6547`, `gradients_all_finite = True`, `updated_weights_all_finite = True`, `max_abs_param_update = 2.4e-7`, `lr: 2.0e-7 -> 4.0e-7` |

*(Steady-state step 2+ peak allocated VRAM is projected around `~883 MB` (`~727.5 MB + ~156 MB` persistent AdamW buffers), reserving `~1.0–1.2 GB` — leaving well over `4.5 GB` VRAM headroom on RTX 3050 6GB.)*

---

## 4. Protected Asset Integrity & Remaining Limitations

- **Zero Hash Mismatches (`0`)** verified in [protected_asset_hashes.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_3/protected_asset_hashes.json): `v0_1`, `v0_2 best` (`2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`), `v0_2 latest` (`d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07`), `model_config.json`, `generation_config.json`, `sft_config.json`, `tokenizer_production_v1`, `sft_eval_benchmark.json`, original `processed/` (`deda7fbf...`, `6a369976...`, `ecbe0f19...`), and all `41` files across Phase 23–28.2 reports remain unaltered.
- **`C:\orbit_runs\sft_v1\` subdirectories**: `filtered`, `processed`, `processed_v2`, `raw` (**no production SFT checkpoints or logs exist; SFT training has NOT started**).
- **Remaining Operational Notes / Limitations**:
  1. Underlying corpus limitations remain unchanged (`84.63%` `IndicTrans2` translated Hindi, `0` multi-turn human TE/TA dialogues, `71.40%`/`28.60%` instruction/QA split in TE).
  2. Host available RAM dipped to `2.55 GB` during peak dataset + CUDA co-residency (`rss_after_step = 2,175.27 MB`); keep `pin_memory=false`, `num_workers=0`, and minimal background memory pressure during Phase 29.
  3. [configs/sft_config.json](file:///c:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/configs/sft_config.json) still points to `processed\` by default until Phase 29 approval authorizes updating it or passing `--train-jsonl C:\orbit_runs\sft_v1\processed_v2\train.jsonl --val-jsonl C:\orbit_runs\sft_v1\processed_v2\val.jsonl`.

---

## 5. Final Verdict

**`PASS — Remediated dataset and optimizer validation ready.`**

*(Awaiting explicit approval before starting Phase 29 SFT training.)*
