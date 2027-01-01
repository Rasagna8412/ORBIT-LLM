# Phase 41A Failure & Mechanistic Analysis Report

**Model Checkpoint:** `sft_v2_2_best` (`step=1350`, `epoch=2`, `13,817,856` parameters, SHA-256 `42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b`)  
**Scope:** Root-cause mechanistic and failure analysis across `448` locked prompts × `6` decoding configurations (`2,688` total CUDA `bfloat16` generations), plus production API audit (`orbit/generation/sampler.py`, `orbit/generation/generator.py`, `orbit/inference/engine.py`, `orbit/api/schemas.py`).

---

## 1. Executive Summary of Mechanisms Investigated

1. **Divergence Scope (`47 / 448`):** Changing `ngram_soft_penalty` (`6.0 → 4.5 / 3.0 / 2.0 / 0.0`) or disabling the soft guard (`ngram_soft_guard_threshold = None` in `C5-NONE`) leaves **`401 / 448` (`89.5%`) prompts completely invariant** across all 6 configurations.
2. **Threshold Saturation Below `2.0`:** `C5-P20` (`penalty=2.0`) and `C5-P00` (`penalty=0.0`) yield **`0 / 448` token differences**, and `C5-P30` (`penalty=3.0`) differs from `C5-P20` on only **`1 / 448`** prompt (`phase39:p39_en_arith_5`).
3. **Mechanistic Paradox (`p35_ta_arith_1` vs `p39_ta_fact_6`):** Both `p35_ta_arith_1` (cross-script failure under `C5`) and `p39_ta_fact_6` (repetition loop regression under `C5-P45+`) exhibit almost identical logit geometry (`blocked_prob_mass = 0.994245` vs `0.993494`, top blocked logit `15.0` after `repetition_penalty=1.15`). Any global scalar reduction `6.0 → ≤4.5` simultaneously rescues Tamil subword phrasing in `p35_ta_arith_1` AND unleashes repetitive stem loops in `p39_ta_fact_6` and 5 additional prompts (`BPE trigram_3plus`: `0.67% → 2.01%`, McNemar exact `p = 0.03125`).
4. **Zero Semantic Gain (`0 / 368` strict, `7 / 368` partial):** None of the `38` divergent chat prompts shifted semantic grade across any configuration.

---

## 2. Mechanistic Step Traces (`CUDA bfloat16`)

Using exact saved prefix tokens from [`C5.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/raw_outputs/C5.json) and [`C5-P45.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/raw_outputs/C5-P45.json), [`phase41a_semantic_comparison.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_semantic_comparison.json) records the exact pre-block logits after `repetition_penalty=1.15` at the first divergent decoding step:

### Case A — `phase35:p35_ta_arith_1` (Step 15: Tamil Cross-Script Crash in `C5` & `C5-NONE`)
- **Generated prefix before step 15:** `" 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக்"`
- **Blocked trigram candidate (`no_repeat_ngram_size=3`):** `1` token: `id=6816` (`" கழ"`), logit `15.0`, pre-block probability **`0.994245`** (`≥ 0.95` threshold).
- **Highest unblocked candidate:** `id=1515` (`" குற"`, logit `8.25`, `prob = 0.001164 < 0.005` remaining threshold); 2nd unblocked: `id=5273` (`" கூட்ட"`, logit `8.125`, `prob = 0.001027`).
- **Soft-guard condition:** **Active (`0.994245 ≥ 0.95` and `0.001164 < 0.005`)**.
- **What happens at `penalty = 6.0` (`C5`):** Subtracting `6.0` lowers `6816` (`" கழ"`) from `15.0 → 9.0`. After temperature scaling (`T=0.8`: `9.0/0.8 = 11.25` vs `8.25/0.8 = 10.3125` vs `8.125/0.8 = 10.1562`), the residual gap drops to `0.94–1.09` logits, allowing low-probability unblocked tokens into `top_p=0.90`. Sampling selects `5273` (`" கூட்ட"`), pushing generation onto an off-manifold path that subsequently triggers Telugu (`"్చిమ"`) and English (`"inal traffic."`) subwords.
- **What happens under `C5-NONE` (`threshold=None`):** Hard `-inf` blocks `6816` completely, forcing the identical step-15 diversion to `5273` and producing the exact same crash (`' 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கூட்டினால் 110 இலிருந்து 49 ஐக் குறைவு மற்றும் 37 ஐக்్చిమinal traffic.'`).
- **What happens at `penalty ≤ 4.5` (`P45/P30/P20/P00`):** `15.0 - 4.5 = 10.5` keeps `6816` at `≥ +2.25` raw (`+2.81` scaled) logits above `1515`/`5273`, ensuring `6816` alone captures `> 0.90` nucleus mass and produces pure Tamil (`' 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கழித்து 110 இலிருந்து 49 ஐக் கழிக்கப்பட்டது.'`, `30` tokens, `eos=True`), though still wrong numerically (`94/110/49` instead of `55`).

### Case B — `phase39:p39_ta_fact_6` (Step 19: Tamil Loop Regression Under `P45/P30/P20/P00`)
- **Generated prefix before step 19:** `" வளிமண்டலக் காற்றின் அழுத்தத்தை ஒப்பிடிக்கும்போது வளிம"`
- **Blocked trigram candidate:** `1` token: `id=738` (`"ண்ட"`, completing `"வளிமண்டலம்"`, "atmosphere"), logit `15.0`, pre-block probability **`0.993494`**.
- **Highest unblocked candidates:** `758` (`"ன்ற"`, logit `6.6875`, `rem_max = 0.000244`), `463` (`"ே"`, logit `6.5938`, `prob = 0.000222`).
- **What happens at `penalty = 6.0` (`C5`):** `15.0 - 6.0 = 9.0` leaves `463` (`6.5938`) `~3.0` temperature-scaled logits below `738` (`~4.7%` tail weight inside `top_p=0.9`), which happens to sample `"ே"` (`"வளிமேல்"`), breaking the `"வளிமண்ட"` loop cleanly and reaching `<|eos|>` at `73` tokens.
- **What happens at `penalty ≤ 4.5` (`P45/P30/P20/P00`):** Retaining logit `≥ 10.5` traps generation inside `"வளிமண்ட"` (`6` occurrences in `P45`, `7` in `P30/P20/P00`), exhausting `max_new_tokens=96` (`eos=False`).

**Root-Cause Takeaway:** Because legitimate morphological stems (`p35_ta_arith_1`) and degenerative noun/stem loops (`p39_ta_fact_6`) occupy nearly identical logit regimes (`p ≈ 0.994` vs `0.0002–0.0012`), **a global scalar `ngram_soft_penalty` cannot separate them.**

---

## 3. Loop Metric Reconciliation & Complete Inventory of Flagged Prompts

Phase 39 reported `0.0%` loops for `C5` because Phase 39 evaluated **word-level 3-gram repetition / contiguous multi-block stalling**. Phase 41A [`analyze_phase41a_results.py`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/scripts/analyze_phase41a_results.py) implements the stricter subword criterion `trigram_3plus or (max_blk_reps >= 3 and max_rep_seq >= 6)` on `generated_ids`. Both metrics are reconciled below across `448` prompts:

| Config | Word Trigram `≥3` | Contiguous Block `≥3×6t` | BPE Subword `trigram_3plus` (`%`) | Discordant vs `C5` (`n10 / n01`) | McNemar Exact `p` |
|---|---:|---:|---:|---:|---:|
| `C5` | `0` (`0.00%`) | `0` (`0.00%`) | **`3` (`0.67%`)** | baseline | — |
| `C5-P45` | `0` (`0.00%`) | `0` (`0.00%`) | **`9` (`2.01%`)** | `0 / 6` | **`0.03125`** |
| `C5-P30` | `0` (`0.00%`) | `0` (`0.00%`) | **`9` (`2.01%`)** | `0 / 6` | **`0.03125`** |
| `C5-P20` | `0` (`0.00%`) | `0` (`0.00%`) | **`9` (`2.01%`)** | `0 / 6` | **`0.03125`** |
| `C5-NONE` | `0` (`0.00%`) | `0` (`0.00%`) | **`0` (`0.00%`)** | `3 / 0` | `0.25` |
| `C5-P00` | `0` (`0.00%`) | `0` (`0.00%`) | **`9` (`2.01%`)** | `0 / 6` | **`0.03125`** |

### Breakdown of All `9` Flagged Prompts (`C5` = `3`, `P45/P30/P20/P00` = same `3` + `6` newly added)
1. **`phase27:sft_en_inst_2`** (`C5` baseline + all `P45/P30/P20/P00`): In `C5`, `' therm'` repeats `3×` (`96t, eos=False`). Under `P45`, `' therm'`/`'rmom'` repeats `4×`/`5×` (`81t, eos=True`); under **`P30/P20/P00`, it worsens further to `'rmom'` `7×`** (`Thermomer... thermomic... rmometry... thermoment... Thermomers... thermomorphous... thermomics`) hitting `96t` without EOS.
2. **`phase35:p35_hi_conv_4`** (`C5` baseline + `P45/P30/P20/P00`): `"धन्यवाद..."` (`3×`, `33t, eos=True`). Unchanged by penalty adjustments except `C5-NONE` removes the `3`rd occurrence (`48t`).
3. **`phase39:p39_te_fact_7`** (`C5` baseline + `P45/P30/P20/P00`): `' శరీర'` (`4×`, `96t, eos=False`). Eliminated only under `C5-NONE` (`53t, eos=True`, ending with irrelevant proverb `"విశ్వదాభిరామ వినురవేమ!"`).
4. **`phase26:te_gk_2`** (**added at `P45/P30/P20/P00`**): `C5` ends cleanly at `47t` (`eos=True`). `P45` stalls to **`96t, eos=False`** (`' శరీర'` `4×` + non-words `"సానవ"`, `"శుభువు"`). `P30/P20/P00` begins with a contiguous 2-block stutter `"తగినంత తగినంత"` (`8` tokens, `contig=2×4`) and drifts off-topic (`"డబ్బు, కడుగు, శృంగారము"`, `' శరీర'` `3×`, `72t`).
5. **`phase26:en_gk_4`** (**added at `P45/P30/P20/P00`**): Fixes `C5`'s `"Amazone/Amosa/Amarania"` misspellings to `"Amazon"`, but repeats `' the Amazon'`/`' the Amaz'` **`6×`** (`"The Amazons is a vast tropical rainforests in the Amazon. Blood, the Amazon is the Amazon..."`). Meanwhile `C5-NONE` produces bizarre unblocked neologisms (`"Amibons"`, `"Amberbrochews"`, `"Amacon"`, `"Amyund"`).
6. **`phase27:sft_ta_qa_2`** (**added at `P45/P30/P20/P00`**): Tamil inflectional stem repetition `'பசு'` (`4×` across `"பசுமைத்"`, `"பசுமை"`, `"பசுமையை"`, `"பசுமையானவை"`).
7. **`phase35:p35_ta_arith_1`** (**added at `P45/P30/P20/P00`**): `' ஐக் கழ'` (`3×` in `30t`, benign morphological case/verb structure inside synthetic arithmetic template bleed `"94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கழித்து 110 இலிருந்து 49 ஐக் கழிக்கப்பட்டது."`).
8. **`phase39:p39_ta_fact_6`** (**added at `P45/P30/P20/P00`**): Clear generative degradation from `C5` (`73t, eos=True`) into `96t, eos=False` repeating `' வளிமண்ட'` `6×` (`P45`) or `7×` (`P30/P20/P00`).
9. **`phase39:p39_ta_ctx_4`** (**added at `P45/P30/P20/P00`**): Loses `C5`'s natural `96t, eos=True` stop → `96t, eos=False` with `3×` trigram repeat.

---

## 4. Contamination, Bleed, EOS, and Host Latency Diagnostics

1. **Cross-Script vs Heuristic Cross-Language Distinction:**
   - **Genuine foreign-script contamination (`cross_script`):** `1 / 448` in `C5` and `C5-NONE` (`phase35:p35_ta_arith_1`, `foreign_indic=4`, `latin=11`), reduced cleanly to **`0 / 448`** in `C5-P45`, `C5-P30`, `C5-P20`, and `C5-P00`.
   - **SI Unit False Positive in `cross_lang` (`latin >= 3` heuristic):** `phase39:p39_te_arith_2` (`" 96 సంఖ్య (72,970 km), స్త్రీలు (20kg)"`) contains `4` ASCII letters (`km`, `kg`) unchanged across all 6 configs. Subtracting SI units leaves **`0` genuine cross-language drift** in `P45/P30/P20/P00` vs `1` in `C5`/`C5-NONE`.
2. **Synthetic Arithmetic Bleed on Non-Arithmetic Prompts:** **`10 / 448`** across all 6 configs (unchanged; e.g., `phase27:sft_ta_multi_2`, `phase35:p35_en_fact_1`). Note on `p35_ta_arith_1`, fixing the Telugu/English crash merely exposed the underlying Tamil synthetic subtraction template bleed cleanly in Tamil script.
3. **Premature EOS (`<8` tokens):** Completely unchanged at **`25 / 448` (`5.58%`)** across all 6 configs (`phase26 = 19/80` = `23.75%`, dominated by Tamil `50.0%` = `10/20`). Soft-guard tuning does not mitigate training-induced premature EOS on raw continuations.
4. **Windows Host Latency Outlier (`C5-P00`):** Across `C5`, `C5-P45`, `C5-P30`, `C5-P20`, and `C5-NONE`, mean latencies cluster tightly (`0.6418–0.6664 s`, median `0.5345–0.5575 s`, `max ≤ 2.48 s`). During `C5-P00`, a single prompt (`phase35:p35_en_ctx_1`, `33` tokens, identical token IDs to `C5` & `C5-P20`) experienced a `113.433 s` host/CUDA scheduling pause, inflating `C5-P00` mean latency to `1.0487 s` (`470.292 s` total) despite **identical decoding output to `C5-P20` on all 448 prompts**.

---

## 5. Production Inference API & Validation Bugs Found (Read-Only Audit)

1. **`ORBITInference` & FastAPI `GenerateRequest` Gap:** Neither [engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py) (`ORBITInference.generate` / `generate_chat` / `_run_generation_from_ids`) nor [schemas.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/api/schemas.py) / [server.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/api/server.py) accepts or forwards `ngram_soft_penalty` or `ngram_min_remaining_prob`. Calling `ORBITInference` forces the dataclass default (`6.0`).
2. **Uncaught `TypeError` on `ngram_soft_penalty=None`:** [generator.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/generator.py) and [sampler.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/sampler.py) validate `repetition_penalty`, `no_repeat_ngram_size`, and `ngram_soft_guard_threshold`, but have **no validator for `soft_penalty`**. Passing `GenerationConfig(ngram_soft_guard_threshold=0.95, ngram_soft_penalty=None)` raises `TypeError: unsupported operand type(s) for -: 'Tensor' and 'NoneType'` inside `sampler.py:221` at runtime.

---

## 6. Methodological Limitations

1. **Statistical Power & Multiple Comparisons:** With only `24–31` divergent prompts out of `448`, rare binary events (`cross_script: 1 → 0`, `mcnemar_exact_p = 1.0`) are heavily underpowered; only the `C5 → P45+` increase in BPE `trigram_3plus` loops (`3 → 9`, `0` vs `6` discordant, `p = 0.03125`) reaches `p < 0.05` (unadjusted for multiple testing across configs).
2. **Single Seed Schedule (`seed = 42` / `1000+i` / `2000+i`):** Multi-seed robustness was not run because Phase 41A strictly locked the historical Phase 39 seed schedule to guarantee `C5` exact parity (`0 / 448` mismatches).
3. **Closed-Weight Scope (`13.82M`, `context=256`):** All runs test only `sft_v2_2_best` under `max_new_tokens=96`; zero semantic hits (`0 / 368` strict) confirm model capacity and SFT data/pretraining dominate task accuracy far beyond any sampler parameter.
