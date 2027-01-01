# PHASE 40 — INVESTIGATION G: ARCHITECTURE & STRATEGY COMPARISON (OPTIONS A–E)

**Context & Hardware Envelope:** Windows 11 laptop (`RTX 3050 6 GB VRAM`, `24 GB System RAM` with `4.4–7.0 GB` interactive headroom), `tokenizer_production_v1` (`8,000` Byte-Level BPE vocab), existing verified `13.82M` `SFT v2.2` baseline.  
**Reference Calculations:** [phase40_scaling_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/model_capacity_analysis/phase40_scaling_metrics.json)  
*(All larger-model metrics are theoretical engineering estimates; no larger model was instantiated or trained in Phase 40.)*

---

## 1. Comprehensive Options Matrix (Options A–E)

| Dimension | **Option A: Keep `13.82M`, Tune SFT/Decoding Only** | **Option B: Keep `13.82M`, Upgrade Architecture/Ctx/KV** | **Option C: Scale to `30M–50M` (`ctx=512`, `V=8K` + RoPE/SwiGLU/KV)** | **Option D: Scale to `100M` (`ctx=512–1024`, Modern Dense)** | **Option E: `200M+` &/or Tokenizer Expansion (`V=32K`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Scope** | Preserve weights (`v0.2 best`) & model (`ctx=256`); fix SFT `v2.3` non-EOS continuations + template mix + `soft_penalty` | Rewrite attention/pos-emb (`RoPE`, `ctx=512`, KV cache, 4D packed mask) keeping `~13.8M` params | Increase depth/width (`8L/d=512` `29.6M` or `12L/d=576` `52.8M`), `ctx=512`, `RoPE + RMSNorm + SwiGLU + KV + 4D pack`, keep `8K` vocab | Scale to `~120M–124M` (`14–16L, d=768`, `ctx=512–1024`), requires `2.4B` Chinchilla tokens | Scale to `200M+` (`20L, d=896`) and/or train new `32K` multilingual Indic tokenizer |
| **Embedding Share** | `22.94%` (`3.07M` tied + `0.10M` pos) | `~22.23%` (`0` pos if RoPE) | **`~14.7%` (`30M`) / `~9.3%` (`50M`)** *(with 8K vocab)* | `5.45%` (`8K`) or `19.87%` (`32K`) | `4.02%` (`8K`) or `12.44%` (`32K`) |
| **Pretraining Checkpoint Reuse?** | **Yes (`v0.2 best` intact)** | **No** *(RoPE / `ctx=512` requires retraining base LM)* | **No** *(full pretraining from random init)* | **No** *(full pretraining from random init)* | **No** *(full corpus re-tokenization + pretraining)* |
| **Pretraining Corpus Required** | `0` new tokens (`10 min` SFT only) | Re-run/expand current `83M`+ (`~3h` for 272M) | **`~400M–1.0B` balanced multilingual tokens** (`~25%`/lang vs current `11.5–18.3%` Indic) | **`~2.0B–2.5B+` unique tokens** *(current 83M = only `0.69x` unique ratio!)* | **`~3.5B–4.6B` unique tokens** |
| **RTX 3050 6 GB VRAM Fit** | **Effortless** (`570 MB` SFT peak) | **Effortless** (`~600–900 MB` peak w/ `bs=4`) | **Fits comfortably** (`451–805 MB` static AdamW; `<1.8 GB` total w/ `bs=2–4` & `ctx=512`) | **Tight** (`1.83 GB` static + activations; needs `bs=1–2` + activation checkpointing) | **Borderline / Fails** (`3.07–3.52 GB` static alone leaves minimal room; 2.3–2.6 GB disk ckpts bloat RAM) |
| **Est. RTX 3050 Pretraining Time** | `~10 min` SFT | `~3.5–4.5 hrs` | **`~6.4h` (`272M`)–`14h` (`592M`) for `30M`; `~11.5–44.5h` for `50M`** | **`~227–251 hrs` (`~10` non-stop GPU days)** at Chinchilla `2.4B` tok | **`~660–865 hrs` (`~27–36` non-stop GPU days)** |
| **Fixes Known Regressions?** | **Yes**: fixes `P26` over-EOS, `Subtracting` bleed, `p35_ta_arith_1` | Fixes `ctx=256` rejection (`59.8K` SFT rows recovered), faster decode | Fixes `ctx=256` attrition + recovers capacity + fixes SFT v2.2 issues cleanly | Same as C, with higher theoretical knowledge ceiling | Same as D + tokenizer `V=32K` cuts TE/TA tokens/word by `~40%` |
| **Expected Reasoning / QA Breakthrough?** | **No (Hypothesis Confidence: High)**: `0/160 -> ~2–5/160` max ceiling; `10.65M` capacity wall remains | **Unlikely / Modest**: helps multi-turn retention fit, still only `~10.7M` compute params split across 4 langs | **Plausible (Requires Empirical Test)**: `2.4x–4.5x` compute + balanced Indic corpus + `ctx=512` rich multi-turn SFT unlocks context extraction & multi-turn binding; arithmetic/open-QA likely still limited | **Stronger theoretical scaling**, but **untested & operationally bottlenecked** by `~10` days continuous local GPU time + `2.4B` token download/storage | **Impractical locally** on RTX 3050 6 GB laptop + breaks existing `8K` tokenizer lineage |
| **Complexity & Rollback Safety** | **Very Low** (`1` SFT script run, isolated `sft_v2_3` dir) | **Medium** (safe via isolated `v0.3` config; loses `v0.2` ckpt reuse) | **Medium-High** (clean modular upgrade + corpus growth; complete isolation preserves `v0.2` / `v2.2`) | **High** (checkpointing, RAM streaming, multi-day heat/power risk) | **Very High** (new tokenizer invalidates every historical memmap, SFT cache, & baseline parity) |

---

## 2. Detailed Option-by-Option Trade-Off Analysis

### Option A — Preserve `13.82M`, Target SFT v2.3 & Decoding Calibration First (Short-Term Cleanup)
- **Pros:** Zero risk to existing assets; completes in `<15 minutes`; preserves exact `13.82M` / `v0.2 best` comparability; empirically addresses all three non-capacity regressions isolated in Phase 39–40 (`P26` over-EOS via mixing `15%` `append_eos=False` continuations, `"Subtracting"` bleed via template cap & diversity, `p35_ta_arith_1` Telugu escape via milder `soft_penalty`).
- **Cons:** **Cannot break the `13.82M` / `ctx=256` / `83.2M`-token ceiling.** Factual recall (`0/32`), arithmetic (`0/32`), and complex instruction adherence (`~0/32`) are fundamentally parameter- and pretraining-bound.
- **Role:** Best immediate low-cost **Phase 41 validation gate** to establish a regression-free `13.82M` final reference before investing compute into larger architecture experiments.

### Option B — Re-Architect at Fixed `13.82M` Scale (`RoPE + ctx=512 + KV Cache`)
- **Pros:** Eliminates `59,781` `ctx=256` SFT rejections and enables packing.
- **Cons:** Fails engineering ROI on compute: because switching to `RoPE` + `ctx=512` breaks compatibility with `pretrained_v0_2_best` (`LearnedPositionalEmbedding(256, 384)`), spending `~4 hours` pretraining from scratch only to arrive back at **`10.65M` non-embedding parameters** leaves the core capacity wall (`22.2%` vocab tax, `4`-way Indic dilution) unresolved. Modern architecture primitives should be bundled cleanly with a capacity step-up (`Option C`) rather than spent in isolation on `13.8M`. *(Exception: **KV cache** and **attention/mask refactor** work cleanly in code and benefit all future sizes!)*

### Option C — Balanced Scale-Up to `30M–50M` (`ctx=512`, Modernized Block, `8K` Vocab Preserved)  **[Recommended Architecture Direction]**
- **Why `30M -> 50M` hits the hardware & research sweet spot:**
  1. **Dramatically Improves Non-Embedding Capacity Density:** Preserving `tokenizer_production_v1` (`V=8,000`) while expanding `(L, d)` to `30M` (`8L, d=512`) or `50M` (`12L, d=576`) reduces embedding overhead from `22.9% -> 9.3–14.7%` and boosts actual Transformer compute parameters **`2.4x–4.5x`** (`25.2M–47.9M`).
  2. **Solves `ctx=256` Starvation:** Raising context to **`512`** (`RoPE` instead of learned `(256, 384)` embeddings!) rescues the `59,781` rejected `oasst`/`dolly` Indic conversations without spending extra embedding table parameters (`0` pos_emb params).
  3. **Respects RTX 3050 6 GB VRAM & Windows 24 GB RAM:** Static AdamW footprint stays at `451–805 MB` (`< 2 GB` total training peak with `bs=2–4`), and checkpoint files stay manageable (`338–604 MB`), avoiding OOM or Windows RAM thrashing while IDEs run.
  4. **Feasible Compute Horizon:** `30M` requires `~6–14` hours in resumable `1–2h` training chunks (vs `227+` hours for `100M` or `660+` hours for `200M`).
  5. **Preserves Tokenizer Lineage:** Keeping `tokenizer_production_v1` (`8K`) allows strict apples-to-apples comparisons against `v0.2` / `v2.2` on exact same validation/test text & `C5` decoding, deferring vocabulary expansion (`8K -> 24K/32K`) until an independent later experiment (`Phase 45+`) so capacity + context scaling vs tokenization scaling aren't confounded!

### Option D (`100M`) & Option E (`200M+` / `32K` Vocab) — Deferred Long-Horizon Research Tracks
- While a larger `32K` Indic tokenizer would reduce Telugu/Tamil `tokens/word` from `~3.1–3.3 -> ~1.7–1.9` (unlocking longer Indic context without enlarging `S`), **running `100M–200M` pretraining locally on a `6 GB` laptop RTX 3050 requires `10–36` continuous GPU days**, `2.0B–4.6B` fresh tokens (consuming `20–40+ GB` raw/tokenized disk on a drive previously around `60–67 GB` free), and heavy activation/optimizer offloading (`>3 GB` static AdamW at `200M`). Without external workstation/cloud GPUs, `Option D/E` risk project stall and hardware bottlenecks before validating `30M–50M` (`Option C`) first.
