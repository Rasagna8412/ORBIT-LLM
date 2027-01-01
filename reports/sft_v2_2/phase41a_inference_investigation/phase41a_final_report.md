# PHASE 41A FINAL REPORT — CONTROLLED INFERENCE CONFIGURATION INVESTIGATION

**Project:** ORBIT-LLM v0.2 (`sft_v2_2_best`, `13,817,856` parameters, `8,000`-token BPE vocabulary, `context_length = 256`)  
**Hardware / Runtime:** Windows 11, AMD Ryzen 5 7535HS, 24 GB RAM, NVIDIA RTX 3050 6 GB VRAM, CUDA `bfloat16`, Python 3.14.3  
**Git State:** Commit `165d7d7c9ac2ad1aec8e75c1c7932e5292b110bb` (repository completely untouched throughout Phase 41A)  
**Protected Checkpoint Verified:** [`orbit_instruction_tuning_best.pt`](file:///C:/orbit_runs/sft_v2_2/phase38_training/checkpoints/orbit_instruction_tuning_best.pt) (`step=1350`, `epoch=2`, SHA-256 `42403d3608c1725334d1aa2e309383f13852713dd7e8a4407f6ed075bb79654b`)

---

## 1. Executive Verdict

- **Recommended Action:** **RETAIN ORIGINAL `C5` BASELINE (`ngram_soft_guard_threshold=0.95`, `ngram_soft_penalty=6.0`, `no_repeat_ngram_size=3`, `repetition_penalty=1.15`, `protect_utf8_bytes=True`). Do NOT promote `C5-P45`, `C5-P30`, `C5-P20`, or `C5-NONE`.**
- **Phase 41A Investigation Status:** **`COMPLETE / CONCLUSIVE`** (all protected assets verified unchanged; exact Phase 39 baseline parity confirmed with `0 / 448` mismatches; Section 10 rule followed strictly — no flawed candidate forced as a winner).

---

## 2. Direct Answers to All Six Core Research Questions (Section 12)

1. **Does reducing `ngram_soft_penalty` eliminate the `p35_ta_arith_1` Tamil cross-script contamination?**
   - **Yes.** All four reduced-penalty candidates (`C5-P45`=`4.5`, `C5-P30`=`3.0`, `C5-P20`=`2.0`, and `C5-P00`=`0.0`) reduce cross-script contamination from **`1 / 448` (`0.22%`) to `0 / 448` (`0.00%`)**, completely removing the Telugu+Latin crash (`"்చిమinal traffic."`) and restoring clean Tamil (`" 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கழித்து 110 இலிருந்து 49 ஐக் கழிக்கப்பட்டது."`). Disabling the soft guard (`C5-NONE`, `threshold=None`) fails to fix it (`1 / 448`, identical crash). Note the remaining heuristic `cross_lang` count (`1 / 448`) across reduced-penalty runs is solely ASCII SI units (`"km"`, `"kg"`) in `phase39:p39_te_arith_2` (`"(72,970 km), (20kg)"`), meaning **`0 / 448` genuine language-mixing drift**.

2. **Does it preserve or improve loop control?**
   - **No — it significantly increases BPE subword repetition.** While word-level 3-grams and contiguous multi-block loops remain `0 / 448` across all configurations (reconciling Phase 39's `0.0%` loop definition), the unified BPE subword loop rate (`trigram_3plus`) triples from **`0.67%` (`3 / 448`) in `C5` to `2.01%` (`9 / 448`) across `C5-P45`, `C5-P30`, `C5-P20`, and `C5-P00`** (paired McNemar exact `p = 0.03125`, `n01=6` added loops vs `n10=0` removed; Tamil loops jump from **`0.00% → 3.57%` (`4 / 112`)**, `mean_trigram_rep_rate` doubles from `0.0018 → 0.0033–0.0040`). Concretely, `phase39:p39_ta_fact_6` regresses from clean 73-token EOS in `C5` to a 96-token loop (`"வளிமண்ட"` `×6–7`), `phase26:te_gk_2` regresses from 47-token EOS to 96-token truncation (`P45`) or immediate stutter `"తగినంత తగినంత"` (`P30/P20`), and `phase27:sft_en_inst_2` worsens `"rmom"` repetition `3× → 7×`. Mechanistic CUDA traces prove `p35_ta_arith_1` (`blocked_prob=0.9942`) and `p39_ta_fact_6` (`blocked_prob=0.9935`) sit in the same logit regime, so lowering a scalar penalty creates an unavoidable trade-off.

3. **Does it alter EOS behavior, premature EOS, UTF-8 validity, or speed?**
   - **No meaningful improvement or degradation.** Across `C5 / P45 / P30 / P20 / NONE`: EOS termination stays **`94.20%–94.87%`**, premature EOS `<8` tokens stays identically **`5.58%` (`25 / 448`)**, invalid UTF-8 and `\ufffd` remain **`0 / 448`**, peak VRAM remains **`72.85 MB`**, and speed stays `0.6418–0.6664 s/prompt` (`57.43–60.04 tok/s`). In ablation `C5-P00`, one Windows host/CUDA pause on `phase35:p35_en_ctx_1` (`113.43 s` for `33` tokens) inflated mean latency to `1.0487 s` even though `C5-P00` produced `448 / 448` identical tokens to `C5-P20`.

4. **Does it improve semantic correctness, instruction adherence, reasoning, or multi-turn state tracking?**
   - **No (`0` flips across all `368` chat prompts).** Manual verification of all `47 / 448` divergent prompts confirms **`0 / 368` strict (`0.0%`)**, **`7 / 368` partial (`1.90%`)**, `0 / 80` instruction adherence improvements, and `0 / 32` multi-turn state improvements across every tested configuration (`P27=0/48 S,0/48 P`; `P35=0/160 S,3/160 P`; `P39=0/160 S,4/160 P`).

5. **What is the safest recommended inference configuration?**
   - **Retain `C5` (`ngram_soft_guard_threshold=0.95`, `ngram_soft_penalty=6.0`, `no_repeat_ngram_size=3`, `repetition_penalty=1.15`, `protect_utf8_bytes=True`, `ngram_min_remaining_prob=0.005`, `temperature=0.8`, `top_k=40`, `top_p=0.9`).** Because no candidate satisfies both `cross_script/cross_lang` cleanliness and `repetition_loop <= 1%` (`C5-P45/P30/P20/P00` fail loops at `2.01%`, `p=0.03125`; `C5-NONE` fails `p35_ta_arith_1` and distorts proper nouns), Section 10 explicitly mandates retaining `C5`.

6. **Are further inference tweaks justified, or do the results confirm the bottleneck is training and model capacity?**
   - **The bottleneck is overwhelmingly model capacity (~13.82M) and training data/curriculum — NOT scalar `ngram_soft_penalty`.** Between `401 / 448` prompts being completely insensitive to soft-guard tuning, saturated convergence below `penalty=2.0` (`0` diffs `P20` vs `P00`), and `0 / 368` strict semantic accuracy across all configurations, further scalar decoding tweaks cannot unlock factual QA, arithmetic, or multi-turn reasoning. Only minor API hardening (`GenerationConfig` validation for `soft_penalty=None`, and optionally exposing `ngram_soft_penalty` in `ORBITInference` if ever needed later) is warranted inside any future inference cleanup.

---

## 3. Deliverables Index (`C:\orbit_runs\sft_v2_2\phase41a_inference_investigation\`)

- [`phase41a_experiment_configurations.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_experiment_configurations.json) — Locked parameters, benchmarks (`448` prompts), and API audit
- [`phase41a_checkpoint_integrity.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_checkpoint_integrity.json) — Model loading, architecture, parameter count, finite check, SHA-256 verification
- [`phase41a_benchmark_metrics.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_benchmark_metrics.json) — Aggregate `448`, `368`, suite-level, and paired McNemar/`CI95` metrics
- [`phase41a_per_language_metrics.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_per_language_metrics.json) — Per-language (`en/hi/te/ta`) overall, chat, and Phase 26 metrics
- [`phase41a_semantic_comparison.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_semantic_comparison.json) — Paired semantic scorecard, manual divergent review, loop reconciliation, logit traces
- [`phase41a_failure_analysis.md`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_failure_analysis.md) — Mechanistic failure taxonomy, step-level traces, API bugs, and limitations
- [`phase41a_qualitative_samples.md`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_qualitative_samples.md) — Verbatim multilingual outputs across all 6 configurations
- [`phase41a_configuration_comparison.md`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_configuration_comparison.md) — Full metric tables & Section 10 selection scorecard
- [`phase41a_final_report.md`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_final_report.md) — This report
- [`phase41a_final_verification.json`](file:///C:/orbit_runs/sft_v2_2/phase41a_inference_investigation/phase41a_final_verification.json) — Post-run SHA-256 hash verification across all `969` locked files and deliverable checks

**STOPPED AFTER PHASE 41A.** Neither Phase 41B, Phase 42, SFT v2.3, ORBIT-30M, nor any production code/config modification was started.
