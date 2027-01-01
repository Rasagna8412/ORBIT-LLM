# PHASE 40 — COMPREHENSIVE ARCHITECTURE & CAPABILITY INVESTIGATION REPORT

**Project:** `ORBIT-LLM v0.1 / v0.2`  
**Phase Scope:** Strictly **READ-ONLY** technical root-cause investigation (`Investigations A–H`) after Phase 39 (`SFT v2.2` evaluation). **Zero** training, **zero** optimizer updates, **zero** production code edits, **zero** larger-model weight instantiation, and **zero** modifications to protected checkpoints, tokenizers, datasets, or benchmarks.  
**Output Directory:** `C:\orbit_runs\sft_v2_2\phase40_investigation\`  
**Investigation Verdict:** **`PASS`** *(Deliverable completeness & read-only integrity verified `946 / 946` files intact; larger-scale capability projections remain **theoretical hypotheses** requiring `Phase 41–44` controlled verification before claiming emergence).*

---

## 1. Executive Synthesis

Following Phase 39, `ORBIT-LLM v0.2 (SFT v2.2 best)` established clear improvements in held-out language modeling (`test_loss = 2.9050`, `ppl = 18.27` vs `19.61` `v2.1` and `26.54` `pretrained`), canonical chat termination (`94.38–96.88%` EOS), runtime stability (`0%` `C5` repetition loops, `0` `\ufffd`, `0` legacy template artifacts), and `0.792s` latency—yet achieved **`0 / 160` strict correctness (`4 / 160` partial)** on the independent 4-language benchmark, **`52.5%` unpenalized greedy looping**, **`23.75%` `<8`-tok premature EOS on raw Phase 26 open continuations** (`50%` Tamil), and **`5–6%` synthetic subtraction template bleed** across C5 chat prompts.

Phase 40's audit across architecture tensors, live CUDA logit probes, checkpoint weight displacements, `filter_audit` logs, and `608` multi-phase prompt traces establishes **why** this split outcome occurred:

1. **Structural Capacity & Pretraining Ceiling (`Investigations A, B, C`):**
   - `ORBITModel` commits **`22.23%` (`3,072,000 / 13,817,856`)** of all weights to tied `8K` embeddings (`d=384`) and **`0.71%`** (`98,304`) to `LearnedPositionalEmbedding(256, 384)`, leaving only **`10,647,552` non-embedding parameters** (`6` layers × `6` heads) partitioned across **four distinct scripts** (`EN`, `HI`, `TE`, `TA`).
   - Pretraining exposed the base model to only **`83.17M` unique tokens** (`272.04M` cumulative predictions across `3` epochs), with sharp asymmetry (**`57.17%` English** vs **`18.30%` Hindi**, **`13.07%` Telugu**, **`11.46%` Tamil**). Stage-2 validation loss was still monotonically improving at step `22,314` (`3.4517`), confirming pretraining budget under-saturation rather than overfitting.
   - Weight-drift measurement between `pretrained v0.2 best` and `SFT v2.2 best` shows **`6.91%`** L2 shift in `positional_encoding` and **`6.15%`** in `token_embedding`, compared to only **`3.21–3.73%`** inside `blocks.0..5` (`cosine >= 0.9993`). SFT cleanly re-aligned surface format and termination priors without creating factual memory or symbolic arithmetic circuits inside the `10.65M`-parameter core.

2. **`ctx=256` × Indic Fertility Bottleneck (`Investigations A, B, D`):**
   - `tokenizer_production_v1` (`8K`) requires **`3.259` tokens/word in Telugu** and **`3.047` tokens/word in Tamil** vs **`1.747` in English** (`~1.74x–1.87x` fertility tax), reducing a `256`-token context to **`~79` Telugu words** or **`~84` Tamil words** total.
   - Directly inspecting Phase 37 [filter_audit.json](file:///C:/orbit_runs/sft_v2_2/filtered/filter_audit.json) reveals **`59,781 / 95,665` (`62.49%` of all rejections!)** were discarded purely for **`exceeds_canonical_ctx256`**, stripping out tens of thousands of richer human multi-turn dialogues (`indic_align_oasst_*`, `indic_instruct_oasst1_hi`, `oasst1_en`), leaving Hindi **`71.94%` (`2,590 / 3,600`) machine-translated**.

3. **Exact SFT Data & Decoding Causes of New Regressions (`Investigations D, E, F`):**
   - **Open-Continuation Over-EOS (`Phase 26`: `23.75%` `<8` tok, TA `50%`):** `14,400 / 14,400` (`100%`) `SFT v2.2` training items used `append_final_eos=True` (`0` non-EOS continuation items). Live CUDA probes confirm `P(EOS | " உள்ளன.")` jumped from `0.000274` (`rank 296`) in `pretrained v0.2` to **`0.3923` (`rank 0`)** in `SFT v2.2` (and `0.000905 -> 0.6256` on EN `' closes it.'`), firing immediately upon punctuation completion even without `U:/A:` tags.
   - **Synthetic Arithmetic Prior Bleed (`22 / 368` C5 hits, `9` non-arith; `19` exact openers):** Over-concentrated synthetic subtraction/addition patterns (`~12.5%`, `88–120` copies per marker like `"Subtracting"`, `"பேனாக்களின் விலை"`, `"இறுதி எண்ணிக்கை"`, `"తీసివేస్తే"`) raised step-0 `P(" S")` from `0.0259` (`v0.2`) and `0.0463` (`v2.1`) to **`0.3257` (`Rank 0`)** on non-arithmetic prompt `sft_en_multi_1`.
   - **Single Cross-Script Escape (`p35_ta_arith_1`: `'37 ஐக்్చిమinal traffic.'`):** Exact RNG step-33 trace proved `protect_utf8_bytes` prevented `\ufffd` (`0` occurrences), while `ngram_soft_penalty = 6.0` stacked atop `repetition_penalty = 1.15` over-demoted `96.51%` valid blocked Tamil completions down to the `0.00209` tail where Telugu `'్చ'` slipped into `top_p=0.9`.
   - **Greedy Loops & KV-Cache Timing:** Greedy triggers entropy collapse (`0.987 -> 0.320 nats`, `max_P = 0.962`) by step `11–17` (`52.5%` loop rate), confirming `C5` controls remain non-optional; meanwhile on RTX 3050 CUDA at `13.82M` / `len <= 128`, lack of KV caching (`12x–71x` redundant forward evaluations) stays flat in wall-clock speed (`21.04 -> 17.06 ms/tok`) due to per-step host/CUDA launch latency—meaning KV cache becomes critical primarily when scaling to `ctx=512+` and `30M+` models.

---

## 2. Recommended Path Forward (`Investigations G & H`)

1. **Immediate Cleanup (`Phase 41`, Option A — Low Risk, Frozen `13.82M` `8K` Vocab):**
   - **41A (Decoding Only):** Test `ngram_soft_penalty = 3.0` (vs `6.0`) on frozen `sft_v2_2_best` to eliminate rare soft-guard tail escapes (`0 / 320` cross-script) without relaxing loop control.
   - **41B (`SFT v2.3` Data Calibration):** Train one isolated `10-min` SFT check on `pretrained v0.2 best` adding `~15%` non-EOS (`append_eos=False`) narrative continuations and capping/diversifying synthetic arithmetic templates (`12.5% -> 4%`), targeting `Phase 26` `<8`-tok `23.8% -> <=6%` and bleed `9 -> <=1` before retiring `13.82M`.
2. **Core Medium-Term Upgrade (`Phases 42–44`, Option C — `30M`, `ctx=512`, `8K` Vocab Preserved):**
   - Implement modular `v0.3` engine features behind new config flags (**preserving `configs/model_config.json` & `v0.1/v0.2` backwards compatibility**): **KV cache**, **`RoPE + RMSNorm + SwiGLU`**, **`ctx=512`**, and **4D block-diagonal packed causal attention**.
   - Expand & balance clean multilingual pretraining data to **`~400M–600M` tokens (`25%` per EN/HI/TE/TA)** and recover the **`59,781` `ctx=512` human dialogues** previously dropped at `ctx=256`.
   - Train **`ORBIT-30M v0.3`** (`29.58M` total, `25.22M` non-emb `2.4x` `v0.2`, `451 MB` static AdamW, comfortably fits RTX 3050 6 GB in resumable chunks `~12–14h`) and benchmark against frozen `13.82M` on locked `Phase 39`.
3. **Defer Larger `100M–200M` & `24K–32K` Vocab (`Option D/E`) Until Post-Phase 44:**
   - Reserving `8K` (`tokenizer_production_v1`) through `30M` isolates capacity/context scaling from tokenization effects and avoids `10–36` continuous GPU days on `6 GB` laptop VRAM.

---

## 3. Deliverable Artifacts & Protected-Asset Verification

All deliverables were written exclusively inside `C:\orbit_runs\sft_v2_2\phase40_investigation\`:

| Deliverable | Path | Verification / Role |
| :--- | :--- | :--- |
| **Investigation A (`Architecture`)** | [phase40_architecture_analysis.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/architecture_analysis/phase40_architecture_analysis.md) | Parameter/FLOP breakdown & [phase40_arch_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/architecture_analysis/phase40_arch_metrics.json) |
| **Investigation B (`Model Capacity`)** | [phase40_model_capacity_report.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/model_capacity_analysis/phase40_model_capacity_report.md) | `13.8M–200M` analytical matrix & [phase40_scaling_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/model_capacity_analysis/phase40_scaling_metrics.json) |
| **Investigation C (`Training Dynamics`)** | [phase40_training_analysis.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/training_analysis/phase40_training_analysis.md) | Schedules, token asymmetry, weight drift & [phase40_training_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/training_analysis/phase40_training_metrics.json) |
| **Investigation D (`Datasets`)** | [phase40_dataset_analysis.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/dataset_analysis/phase40_dataset_analysis.md) | Fertility, `filter_audit` (`59.8K`), provenance & [phase40_dataset_diagnostics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/dataset_analysis/phase40_dataset_diagnostics.json) |
| **Investigation E (`Inference & Logits`)** | [phase40_inference_analysis.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/inference_analysis/phase40_inference_analysis.md) | GPU EOS/bleed/loop/step-33 traces, KV bench & [phase40_inference_diagnostics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/inference_analysis/phase40_inference_diagnostics.json) |
| **Investigation F (`Failure Taxonomy`)** | [phase40_unified_failure_taxonomy.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/failure_analysis/phase40_unified_failure_taxonomy.md) | 16-category Phases `26–39` consolidation & [phase40_failure_consolidation.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/failure_analysis/phase40_failure_consolidation.json) |
| **Investigation G (`Options A–E`)** | [phase40_architecture_comparison.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/recommendations/phase40_architecture_comparison.md) | Structured `Option A–E` feasibility, VRAM, data & rollback matrix |
| **Investigation H (`Roadmap & Summary`)** | [phase40_future_experiment_roadmap.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/recommendations/phase40_future_experiment_roadmap.md) | Single-factor `Phase 41–45` plan + [phase40_final_recommendations.md](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/recommendations/phase40_final_recommendations.md) |
| **Integrity Verification (`Pre/Post`)** | [phase40_integrity_verification.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/integrity_verification/phase40_integrity_verification.json) | `946 / 946` protected files verified SHA-256 unchanged; git clean at `165d7d7` |

**Authorization Status:** Phase 40 (`READ-ONLY` Investigation) is complete. Awaiting explicit user review and authorization before starting **Phase 41** or any training/code phase.
