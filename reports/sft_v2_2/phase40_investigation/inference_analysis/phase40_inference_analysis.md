# PHASE 40 — INVESTIGATION E: INFERENCE, LOGIT PROBING & DECODING ANALYSIS

**Audited Code:** [generator.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/generator.py), [sampler.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/sampler.py), [engine.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/inference/engine.py)  
**Diagnostics Artifact:** [phase40_inference_diagnostics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/inference_analysis/phase40_inference_diagnostics.json)  
*(All logit probes executed strictly read-only with `model.eval()` and `torch.no_grad()` on CUDA.)*

---

## 1. Serialization & Multi-Turn Encoding Alignment

- **Canonical Turn Alignment (Phase 37 P0+P1):** Unifying [sft_dataset.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/training/sft_dataset.py) (`_encode_user_cue_ids`, `_encode_assistant_payload_ids`, `encode_inference_turns`) and `ORBITInference` eliminated the legacy trailing-space split (`id=36`) (`400/400 -> 0/400`) and achieved exact train/inference token parity (`16/16` multi-turn matches, `max KL = 2e-8`, `0` top-1 flips).
- **Remaining Inference Window Constraint (`ctx=256`):** When multi-turn history plus new query exceeds `256` tokens, `encode_inference_turns` drops oldest `(user, assistant)` pairs (`L180-196`) before generation, and `AutoregressiveGenerator.generate` slides `seq[:, -256:]` (`L200`) if generated tokens push total length past `256`. Therefore, any long multi-turn conversation loses earliest turns at decode time.

---

## 2. Decoding Controls Comparison: Greedy vs. `C5` Preset

Verified from Phase 39 `160`-prompt benchmarks plus live step-by-step CUDA greedy probes:

| Metric (`Phase 39`, `160` prompts) | `pretrained_v0_2` (`C5`) | `SFT v2.1` (`Greedy`) | `SFT v2.2` (`Greedy`) | `SFT v2.1` (`C5`) | `SFT v2.2` (`C5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Repetition Loop Rate (%)** | `0.00%` | `65.00%` | **`52.50%`** | `0.00%` | **`0.00%`** |
| **Natural `<\|eos\|>` Rate (%)** | `1.25%` | `37.50%` | **`50.00%`** | `86.88%` | **`94.38%`** |
| **Mean Distinct-1 / Trigram Rep** | `0.900 / 0.000` | `0.441 / 0.533` | `0.534 / 0.440` | `0.926 / 0.007` | **`0.944 / 0.004`** |
| **Manual Correctness (`Strict / Partial`)** | `0 / 0` | `0 / 1` | **`1 / 1`** *(HI ctx)* | `0 / 0` | **`0 / 4`** |

### E1. Mechanics of Greedy Limit-Cycle Collapse (`52.5%` Loop Rate)
Step-by-step greedy logit tracing (`48` steps on `p39_{en,hi,te,ta}_fact_*`) exposes why `ORBIT-LLM` degenerates rapidly without repetition/n-gram constraints:
- **Early Trigam Lock-In (Steps `11–17`):** Every tested model locks onto a repeating 3-gram by step `11–17` (`p39_en_fact_1`: step `11` on `SFT v2.2`, `14` on `v2.1`, `13` on `v0.2`; `p39_hi_fact_3`: step `15`; `p39_te_fact_1`: step `13`; `p39_ta_fact_6`: step `17`).
- **Entropy Collapse Inside the Loop:** Once a repeated phrase appears in the local `256`-token context, self-attention induction heads reinforce it over all semantic tokens. In `p39_te_fact_1` (`SFT v2.2`), mean distribution entropy plunges from **`0.987 nats` (steps 0–15)** to **`0.320 nats` (steps 16–47)** with **`mean max_P = 0.9623`**, repeating `' మొత్తం'` verbatim (`"పెరిగిన సాలెపురుగుకు మొత్తం మొత్తం..."`).
- **Why `C5` Hides Loops Yet Occasionally Hurts Greedy Exact Extraction:** `repetition_penalty=1.15` + `no_repeat_ngram_size=3` + `T=0.8, top_k=40, top_p=0.9` forces the trajectory off limit cycles (`52.5% -> 0%` loops), **but** in rare short contextual extractions (`p39_hi_ctx_1`), greedy picks the exact clean phrase (`' नीला छाता अलमारी में बंद हुआ था।'`, `14` tok, strict hit), whereas `C5` sampling + penalty on echoed words scatters toward tangential tokens (`"बंद हुआ, अजीबा छाता..."`).

### E2. Root Cause Trace of `p35_ta_arith_1` Cross-Script Leak (`'37 ஐக்్చిమinal traffic.'`)
Tracing the exact CUDA RNG replay (`seed` from `phase39_p35_c5_outputs.json`) step-by-step on `SFT v2.2` reveals an important subtle defect in how `ngram_soft_penalty = 6.0` interacts with `repetition_penalty = 1.15`:
- In `p35_ta_arith_1`, the model repeatedly generated Tamil case-marker patterns `"... ஐக் கழித்தால் ... ஐக் கூட்டினால் ... ஐக் குறைவு ..."` (trigrams starting with `(' ஐ', 'க்')`).
- By **step 33** (`partial_utf8=False`), after emitting `'37 ஐக்'`, all three high-probability Tamil verb completions (`' கழ'`, `' கூட்ட'`, `' குற'`) were in the blocked 3-gram set with **combined pre-mask probability `0.9651 >= 0.95`** and **maximum remaining probability `0.00209 < 0.005`** (`raw top3`: `' கூட்ட'` `0.5485`, `' கழ'` `0.4375`, `' குற'` `0.0079`).
- The soft guard **correctly fired**, subtracting `soft_penalty = 6.0` from the already `repetition_penalty=1.15`-divided logits. **However**, subtracting `6.0` in logit space applies an $\exp(-6.0) \approx 0.00248$ dampening factor on top of `1/1.15`, pushing `' கூட்ட'` / `' கழ'` **down to comparable or lower probability than the `0.00209` tail**. As a result, `top_p=0.9` still included ultra-rare tail noise tokens and sampled Telugu `'్చ'` (`step 33`), continuing via `'ిమ'` -> `'inal'` -> `' traffic'`!
- **Takeaway:** `protect_utf8_bytes=True` worked as intended (`\ufffd = 0`), and the soft guard caught the blocked spike, **but `soft_penalty=6.0` is calibrated too aggressively** relative to `min_remaining_prob=0.005` under `rep_pen=1.15`. A milder soft penalty (`2.5–3.5`) or temperature-aware top-1 preservation when `blocked_mass >= 0.95` would keep candidate flow inside valid script tokens while still breaking exact repeats cleanly.

---

## 3. Forensics of Open-Continuation Over-EOS Regression (`Phase 26`)

Measured forward logits across all **`80` Phase 26 open-ended prompts** + multi-step cutoff traces on `pretrained_v0_2_best`, `sft_v2_1_best`, and `sft_v2_2_best`:

### Step-0 `P(EOS)` Across `80` Phase 26 Prompts (Before Any Generated Token)
| Model | Overall Mean / Median `P(EOS)` | Median `EOS Rank` | EN `P(EOS)` Mean | HI `P(EOS)` Mean | TE `P(EOS)` Mean | TA `P(EOS)` Mean |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `pretrained_v0_2_best` | `1.2e-5` / `5.0e-6` | `1,880.5` | `6.0e-6` | `1.6e-5` | `7.0e-6` | `1.7e-5` |
| `sft_v2_1_best` | `1.32e-4` / `5.4e-5` | `518.0` | `2.2e-5` | `1.14e-4` | `1.10e-4` | `2.82e-4` |
| `sft_v2_2_best` | **`1.84e-4`** / `4.6e-5` | **`499.0`** | `5.7e-5` | `1.41e-4` | `1.24e-4` | **`4.13e-4`** |

### Clause-Boundary EOS Spike Trace (Why Short Cuts Climb to `50%` `<8` Tok in Tamil & `23.75%` Overall)
- Even without `U:/A:` framing, right after the model finishes its first clause + terminal punctuation (`.`, `।`), **SFT `100%` EOS conditioning fires**:
  - **`ta_gk_4`** (prompt ends after `'அணிகலன்கள்'`; model generates `' உள்ளன.'`, `3` tokens):
    - On `' உள்ளன.'`, `pretrained v0.2` predicts `P(EOS) = 0.000274` (**rank `296`**, `'\n'` = `0.1465`).
    - `SFT v2.1` predicts `P(EOS) = 0.2709` (**rank `0`**).
    - **`SFT v2.2` predicts `P(EOS) = 0.3923` (`39.2%`, rank `0`!)**, terminating after 3 tokens!
  - **`en_cont_2`** (prompt `"After discovering an unfamiliar brass key..., Meera carefully"` + `' closes it.'`, `5` tokens):
    - On `' closes it.'`, `pretrained v0.2` predicts `P(EOS) = 0.000905` (**rank `117`**); `SFT v2.1` predicts `0.2999` (**rank `0`**); **`SFT v2.2` predicts `0.6256` (`62.6%`, rank `0`!)**!
- Because `SFT v2.2` trained exclusively (`14,400/14,400`) with `append_final_eos=True` and higher LR (`4e-5`), it strongly binds `<|eos|>` to **terminal punctuation regardless of whether an instruction turn or narrative continuation is underway**, explaining the Phase 26 `<8`-tok cutoff regression (`0% -> 12.5% -> 18.8% -> 23.8%`, TA `50%` `<8` tok).

---

## 4. Forensics of Synthetic Arithmetic Prior Bleed

Measured step-0 canonical prompt logits (`encode_inference_turns`) on non-arithmetic prompts where `SFT v2.2` emitted `"Subtracting..."`:
- **`sft_en_multi_1`** (*"Tell me one interesting fact about clouds in Hindi."*):
  - **`pretrained v0.2`**: `P(" S") = 0.0259` (rank `3`, behind `" The"`, `" A"`, `" W"`).
  - **`SFT v2.1`**: `P(" S") = 0.0463` (rank `1`, behind `" L"` / `" The"`).
  - **`SFT v2.2`**: **`P(" S") = 0.3257` (`32.6%`, Rank `0`!)** — making `"Subtracting"` the single most likely opening trajectory!
- **`sft_en_inst_1`** (*"List three primary uses of freshwater..."*): `P(" S")` tripled from `0.0157` (rank `12`, `v2.1`) to **`0.0708` (rank `2`, `v2.2`)**.
- **`p39_en_ctx_2`** (*"Yesterday Priya walked from the library to the bakery..."*): `P(" S")` hit **`0.0848` (rank `2`, `v2.2`)**.
- **Root Cause Confirmed:** Over-represented synthetic templates (`88` `"Adding"`, `111` `"Subtracting"`, `107` `"घटाने"`, `110` `"తీసివేస్తే"`, `104` `"கழித்தால்"`) inside a `3.73M`-token `v2.2` SFT sweep inflated `"Subtracting"` / numeric-operation token logits (`token_embedding` drift `6.15%`) even on unrelated prose prompts.

---

## 5. Empirical Inference Latency vs. Theoretical KV-Cache Bottleneck

Live CUDA single-sequence benchmark on `sft_v2_2_best` (`RTX 3050`, median of `3` runs per length after warmup, `stop_on_eos=False`, `C5` enabled):

| Output Length (`L`) | Theoretical Forward Tok Evals (`No KV Cache` vs `KV Cache`, `P=15`) | Redundant Compute Ratio | Measured Median Latency | Measured Throughput | Measured `ms / token` |
|---:| :---: | :---: | ---: | ---: | ---: |
| `16` | `360` vs `30` | `12.0x` | `0.3366 s` | `47.53 tok/s` | `21.04 ms` |
| `32` | `976` vs `46` | `21.2x` | `0.6327 s` | `50.58 tok/s` | `19.77 ms` |
| `64` | `2,976` vs `78` | `38.2x` | `1.2201 s` | `52.45 tok/s` | `19.06 ms` |
| `96` | `6,000` vs `110` | `54.5x` | `1.6706 s` | `57.47 tok/s` | `17.40 ms` |
| `128` | `10,048` vs `142` | `70.8x` | `2.1842 s` | `58.60 tok/s` | `17.06 ms` |

**Crucial Empirical Insight:** At `13.82M` params and `seq_len <= 143` on an RTX 3050, generation latency (`~17–21 ms/token`) is currently **Python-loop / CUDA kernel-launch bound**, NOT matrix-compute bound—so `ms/token` remains roughly constant (`21.0 -> 17.1 ms`) rather than scaling quadratically up to `128` tokens! Implementing a KV cache will save major wall-clock latency primarily when scaling **context length (`ctx >= 512–1024`)** or **model width/depth (`>= 50M–100M` params)**, alongside reducing per-step Python sampling overhead.
