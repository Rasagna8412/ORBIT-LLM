# PHASE 40 — FINAL TECHNICAL RECOMMENDATIONS SUMMARY

**Investigation Scope:** End-to-end read-only architecture, capacity, training, dataset, inference, and failure audit following ORBIT-LLM Phase 39 (`SFT v2.2`).  

---

## 1. Core Scientific Verdict: Why ORBIT-LLM Performed as Observed

The Phase 39 gap—where `SFT v2.2` achieved clean, fast, EOS-well-calibrated multilingual syntax (`Test PPL = 18.27`, `94.4%` chat EOS, `0%` C5 repetition loops, `0` `\ufffd`, `0` legacy template leaks) yet scored **`0/160` strict** (`4/160` partial) on semantic tasks—is **NOT primarily a bug in the SFT trainer, serializer, or decoding implementation**. It arises from the interaction of **five verified root causes**:

1. **Fundamental Capacity Ceiling (`13.82M` Total / `10.65M` Non-Embedding Compute Split Across 4 Languages):**
   - Tying an `8,000`-token vocab at `d=384` commits `22.23%` (`3.07M`) of weights to token lookup, leaving `10.65M` weights (`6` layers × `6` heads) shared across **English, Hindi, Telugu, and Tamil**.
   - As proven by parameter drift telemetry (`v0.2 -> SFT v2.2`: `token_emb +6.15%`, `pos_emb +6.91%`, Transformer blocks only `3.21–3.73%`), SFT successfully shapes surface chat formatting and termination boundaries, but `10.65M` params trained on `83.17M` unique tokens lack sufficient capacity to store closed-book world facts (`0/32`), multi-digit arithmetic circuits (`0/32`), or multi-turn state overwrite memory (`0/16`).
2. **Pretraining Scale & Language Exposure Imbalance (`57.2%` EN vs `11.5–18.3%` Indic) + Indic Token Fertility Tax (`3.05–3.26` tok/word):**
   - Stage-2 pretraining (`272.04M` token steps over 3 epochs) was still steadily decreasing validation loss (`3.4517` at step `22,314`, zero overfitting), showing under-exposure relative to multilingual coverage.
   - Tamil (`3.05 tok/word`) and Telugu (`3.26 tok/word`) consume nearly double the token budget of English (`1.75 tok/word`) while receiving `3.1x–5.0x` fewer pretraining tokens.
3. **Hard `ctx=256` Learned Positional Wall Causing `59,781` SFT Example Rejections:**
   - Learned `(256, 384)` embeddings physically cap sequences at `256` tokens (~`79` Telugu / `84` Tamil words total). Coupled with strict zero-truncation enforcement, **`62.5%` (`59,781 / 95,665`)** of all rejected candidate SFT records were pruned solely for exceeding `ctx=256`, disproportionately removing longer multi-turn `oasst`/`dolly` human dialogues.
4. **SFT Data Composition Regressions Introduced in `v2.2`:**
   - **`100%` EOS-terminated SFT supervision (`14,400/14,400`, `0` `append_eos=False` examples)** taught `pos_emb` and `lm_head` to predict `<|eos|>` (`P=0.39–0.63`, rank `0`) right after short grammatical punctuation (`.`, `।`), directly causing the Phase 26 open-continuation regression (`<8`-tok stops rising `18.8% -> 23.8%`, Tamil `50%`).
   - **Narrow synthetic arithmetic templates (`~12.5%`, ~`100–120` copies per phrasing family)** caused `"Subtracting"`/`"பேனாக்களின் விலை"` memorization (`P(" S") = 0.326` on unrelated prompt `sft_en_multi_1`), leaking onto `9–11` non-arithmetic C5 prompts (`22/368` total hits).
   - **Hindi translation dependence (`71.94%` translated)** keeps phrasing biased toward translated English clichés (`"क्षमा करें, लेकिन"`, `"निश्चित रूप से!"`).
5. **Inference Decoding Trade-Offs & Soft-Guard Calibration:**
   - Without KV caching (`O(L^2)` recompute) is currently **masked by Python/CUDA per-step launch overhead (~`17–21 ms/token` flat across `len=16..128`)** at `13.82M`, but will become a severe bottleneck at `ctx=512+` / `30M–50M`.
   - Unpenalized greedy collapses into entropy-starved 2–4 token cycles (`52.5%` loops, `ent=0.32` nats), making `C5` essential—though **`soft_penalty=6.0`** combined with `rep_pen=1.15` over-demoted `96.5%` blocked Tamil endings below `0.00209`, triggering the single `p35_ta_arith_1` Telugu/English escape at step 33.

---

## 2. Final Prioritized Action Decision

| Action Horizon | Recommended Path | Rationale |
| :--- | :--- | :--- |
| **Immediate (`Phase 41`)** | **Option A Micro-Fix (`41A`: tune `soft_penalty=3.0`; `41B`: `SFT v2.3` w/ `15%` `append_eos=False` + `<=4%` diverse arithmetic)** | Eliminates the `2` concrete Phase 39 regressions (`Phase 26` premature EOS and synthetic subtraction bleed + cross-script escape) cleanly in `<30 min` on frozen `v0.2 best` before retiring `13.82M` `ctx=256`. |
| **Core Next Milestone (`Phases 42–44`)** | **Option C (`30M–50M` Scaled Architecture, `ctx=512`, `RoPE + RMSNorm + SwiGLU + KV Cache + Packed 4D Mask`, `8K` Vocab Preserved + `400M–600M` Balanced Corpus)** | Highest-ROI upgrade compatible with RTX 3050 `6 GB` VRAM (`451–805 MB` static AdamW, `~12–14h` resumable `30M` run), rescues `59,781` `ctx=512` Indic conversations, doubles/quadruples non-embedding weights (`10.65M -> 25.2M–47.9M`), and tests capacity emergence cleanly before touching tokenization. |
| **Defer (`Phase 45+`)** | **Options D & E (`100M–200M` &/or `24K–32K` Indic Vocab)** | `100M–200M` Chinchilla requires `~10–36` continuous GPU days on a 6 GB laptop GPU and `2B–4.6B` tokens; tokenizer expansion confounds architecture scaling unless evaluated separately after `30M–50M` (`8K`) baseline results are measured. |
