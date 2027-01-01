# PHASE 40 — INVESTIGATION H: PRIORITIZED EXPERIMENTAL ROADMAP

**Guiding Engineering Principles:**
1. **Single-Factor Experimental Isolation:** Change one axis per phase (`decoding` vs `SFT mix` vs `architecture/ctx` vs `corpus` vs `parameter scale`) so causality is never confounded.
2. **Preserve Baseline Continuity:** Keep `tokenizer_production_v1` (`8,000` vocab), `configs/model_config.json`, all Phase `17–39` checkpoints/reports, and `Phase 26/27/35/39` benchmarks untouched; store every future experiment in an isolated run directory and separate `v0.3` config.
3. **Clear Quantitative Gates & Rollback Rules:** Every step must satisfy explicit validation metrics before advancing; failing a gate reverts immediately without overwriting prior best checkpoints.

---

## Sequenced Prioritized Roadmap

### Priority 1 (`Phase 41`) — Isolated Decoding & `13.82M` `SFT v2.3` Regression Cleanup (Baseline Finalization)
*(Fastest, lowest-risk cleanup on the existing `13.82M` architecture before freezing v0.2 permanently.)*

- **Experiment 41A — Inference `ngram_soft_penalty` Sensitivity Audit (Zero Training, Runtime Only):**
  - **Hypothesis:** Lowering `ngram_soft_penalty` from `6.0 -> 3.0` (`ngram_soft_guard_threshold=0.95, min_remaining_prob=0.005`) keeps high-confidence Tamil verb endings above the `0.002` cross-script noise floor at steps like `p35_ta_arith_1` step `33`, eliminating foreign-script escapes without increasing `repetition_loop` rate.
  - **Single Factor Changed:** `ngram_soft_penalty` (`6.0 -> 3.0` / `2.5` grid) evaluated on frozen `sft_v2_2_best` (`Phase 35 + Phase 39` `320` prompts).
  - **Budget:** `~10 minutes` GPU eval only.
  - **Success Gate:** Cross-script contamination `0 / 320`, `\ufffd = 0`, loop rate `<= 1.0%`.
  - **Rollback:** Revert `C5` preset to `soft_penalty=6.0` if loop rate rises `> 1%`.

- **Experiment 41B — `SFT v2.3` Data Calibration on `pretrained_v0_2_best` (`13.82M`, `ctx=256`, `8K` Vocab):**
  - **Hypothesis:** (1) Mixing `~15%` (`~2,000` examples) raw pretraining-like multilingual narrative continuations encoded with `append_final_eos=False` (reusing Phase 37 P3 `SFTDataset` code!) prevents the LM head from collapsing `P(EOS) -> 0.4–0.6` on non-chat clause boundaries (`Phase 26`), and (2) capping/re-templating `orbit_programmatic_v2_2` (`12.5% -> 4.0%` or varied lexical openers without repeated `"Subtracting"`/`"பேனாக்களின் விலை"` headers) eliminates synthetic prior bleed on unrelated prompts.
  - **Single Factor Changed:** SFT dataset composition (`sft_v2_3`, isolated dir `C:\orbit_runs\sft_v2_3`), keeping `pretrained_v0_2_best`, `Phase 38` hyperparameters (`lr=4e-5`, `1,350` steps, `bs=4x8`), and `8K` tokenizer identical.
  - **Budget:** `~11 minutes` training (`570 MB` VRAM) + `~15 minutes` Phase `26/27/35/39` evaluation.
  - **Success Gate:** Phase 26 `<8`-tok premature EOS drops from `23.75%` -> `<= 6.0%` (Tamil `50%` -> `<= 12%`), non-arith synthetic bleed drops from `9–11` -> `<= 1`, Phase 39 chat EOS stays `>= 91%`, unseen `sft_v2_2 test.jsonl` PPL `<= 19.0`.
  - **Rollback:** Keep `sft_v2_2_best` as frozen v0.2 reference if chat EOS `< 88%` or test PPL degrades significantly (`> +1.0 PPL`).
  - **Honest Expectation Note:** Even if `41B` passes cleanly, **`13.82M` is NOT expected to gain high factual/arithmetic accuracy** (`>= 20%`); `41B` closes out the `v0.2` micro-baseline cleanly.

---

### Priority 2 (`Phase 42`) — Modular `ORBIT v0.3` Engine Upgrades (Code Prep Only, No Training)
*(Solves structural attention/context/inference limits uncovered in Investigation A & E while maintaining backward compatibility for `v0.1/v0.2` checkpoints.)*

- **Changes (Strictly Behind Versioned `v0.3` Config Flags; Zero Alterations to `configs/model_config.json`):**
  1. **KV-Cache Decoding Path (`use_cache=True` in `ORBITModel` + `AutoregressiveGenerator`)** — eliminates `57x–85x` redundant token evaluations once moving to `ctx=512+` & `30M–50M`.
  2. **Rotary Position Embeddings (`RoPE`) + `RMSNorm` + Optional `SwiGLU` FFN** — removes the hard `256`-token learned embedding table ceiling (`positional_encoding`), enabling `ctx=512` (or `1024`) cleanly.
  3. **4D Block-Diagonal Packed Causal Masking + Optional `F.scaled_dot_product_attention`** — allows sequence packing in `MultiShardMemmapDataset` and packed SFT batches with mathematically verified zero cross-document leakage (`> 95%` token utilization vs current padded batches).
  4. **Unit & Equivalence Verification:** Full regression tests preserving `104+` existing `v0.1/v0.2` tests `100%` passing, plus KV-cache logit-equivalence check (`max_diff < 1e-5` vs full forward), block-diagonal anti-leakage gradient test, and RTX 3050 VRAM smoke test at `30M` & `50M`.

---

### Priority 3 (`Phase 43`) — Balanced Multilingual Corpus Expansion (`~400M–600M` Pretraining Tokens + `ctx=512` SFT Pool)
*(Addresses the upstream Indic under-representation and `59,781` `ctx=256` SFT attrition identified in Investigation C & D before scaling parameters.)*

- **Actions (Strictly Audited Open Licenses, Isolated Directories):**
  1. **Pretraining Balance (`~400M–600M` tokens using existing `8K` `tokenizer_production_v1`):** Acquire/curate additional clean Tamil, Telugu, and Hindi web/encyclopedic documents from verified open sources (`AI4Bharat Sangraha verified`, `Wikimedia`, `FineWeb-2` audited subsets) so **each language reaches `~100M–150M` unique tokens (`25% / 25% / 25% / 25%`)** rather than `57% EN / 11.5% TA`. Verify `C:` disk space (`>= 30 GB` free after memmap generation).
  2. **Recover Rejected Multi-Turn SFT Corpus (`ctx=512`):** Re-ingest the **`59,781` previously filtered `indic_align_oasst_*`, `indic_instruct_oasst1_hi`, `oasst1_en`, and `aya_dataset_*` examples** that now fit cleanly inside `ctx=512`, raising native Hindi share (if additional native datasets become viable) and genuine multi-turn dialogue complexity while enforcing `Zero Leakage` against `Phase 26/27/35/39` benchmarks.

---

### Priority 4 (`Phase 44`) — Controlled Capacity & Context Scale-Up Pilot (`ORBIT-30M v0.3`, `ctx=512`, `8K` Vocab)
*(Tests the primary architectural + data hypothesis in isolation on RTX 3050 6 GB.)*

- **Architecture Target (`configs/model_v0_3_30m.json`):** `29.6M–30M` params (`8 layers, 8 heads, d_model=512, SwiGLU / dense GELU, RoPE, RMSNorm, ctx=512, V=8,000`).
  - Why **`30M` (`29.6M`) first instead of `50M`/`100M` directly**: fits comfortably in `451 MB` static AdamW (`< 1.8 GB` total GPU peak), preserves `14.7%` embedding ratio (`85.3%` non-embedding compute params = `2.4x` `v0.2`), processes `~500M–600M` Chinchilla tokens (`~11.5K tok/s`) in **`~12–14 hours`** split cleanly into resumable `3-hour` checkpoints (`~150M tok`/session), and prevents immediate laptop hardware overreach. *(If `30M` completes smoothly and corpus/time allow, step to `50M` in Phase 45.)*
- **Pretraining + SFT Protocol:**
  1. Pretrain `ORBIT-30M` (`500M–600M` tokens, packed `ctx=512` sequences, `bf16` AMP, cosine LR with warmup, full validation monitoring).
  2. Fine-tune using `SFT v3` (`ctx=512`, recovered multi-turn dialogues + `~12%` non-EOS continuation + `<=5%` diverse reasoning examples).
- **Independent Comparative Evaluation (`Phase 39` 160-Prompt Locked Suite + Validation PPL):**
  - **Success Gate:** Statistically meaningful breakthrough beyond `13.82M` ceiling — specifically: unseen validation PPL improvement at matched test splits, **strict manual correctness `>= 10–15%` (`>= 16–24 / 160`)**, multi-turn contextual/slot binding (`>= 25%`), `0` script contamination, and natural EOS calibration on both chat (`>= 90%`) and open continuations (`<8`-tok `<= 8%`).
  - **Failure / Escalation Criterion:** If `30M` (`~25M` non-embedding params across 4 scripts) still stalls `< 5%` strict accuracy on `Phase 39` despite `ctx=512` and `500M+` balanced tokens, that provides empirical evidence that **`50M–100M`+ (`~50M+` non-emb compute) OR an Indic-expanded `24K–32K` tokenizer** (Phase 45) is physically required for 4-script reasoning emergence.

---

### Priority 5 (`Phase 45`, Conditional Only After Phase 44 Results) — `50M–100M` Scale &/or Indic-Optimized `24K–32K` Vocabulary
- **Gating Rule:** Do NOT change the `8K` tokenizer (`tokenizer_production_v1`) until **Phase 44** quantifies how much scaling `(depth, width, ctx=512, balanced pretraining)` achieves while holding tokenization constant.
- Once isolated, a dedicated **Tokenizer Scaling Study (`8K` vs `24K–32K` BPE balanced across Indic scripts)** can test cutting Tamil/Telugu `tokens/word` from `~3.1–3.3` down to `~1.7–1.9`, paired with `50M+` compute parameters—or external GPU rental if targeting `100M+` (`~227+` laptop hours).
