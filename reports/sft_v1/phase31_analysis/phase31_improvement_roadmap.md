# Phase 31 — Evidence-Based Improvement Roadmap

## Constraints & Guardrails
- **Architecture Preserved**: Keep ORBIT-LLM v0.2 (`13.82M` params, `6L/6H/384d`, `context_length=256`, `tie_word_embeddings=true`); no architecture redesign unless smaller controlled data/SFT interventions still plateau at the `13.82M` capacity ceiling.
- **Tokenizer Preserved**: Keep `checkpoints/tokenizer_production_v1` fixed at **`8,000` tokens** (`PAD=0, BOS=1, EOS=2, UNK=3`).
- **Strict Test-Set Isolation**: Historical Phase 30 metrics on `C:\orbit_runs\sft_v1\processed_v2\test.jsonl` must **never** be mined to construct training examples or select training hyperparameters.
- **Evaluation Protocol Update**: Do **not** recommend brute-force extra epochs on the current biased dataset; prioritize data quality/balance first, paired with non-colliding evaluation seeding (`per-prompt hash seed` rather than global single `seed=42`).

---

## Prioritized Improvement Roadmap

### Priority 1 (Immediate, Low Complexity): Fix Fixed-Seed Multinomial Quantile Bias & Evaluation Protocol in Benchmark Harness
- **Category**: Generation/Evaluation Harness Fix (Investigation B)
- **Identified Problem**: Reusing one constant `seed=42` per prompt with vocab-ID-ordered `torch.multinomial` CDF caused `token 453 ("द")` -> `"दिल्ली"` on **`8/12` (`66.7%`)** Phase 27 Hindi prompts (`0/12` greedy, `0/12` across seeds `1, 2, 3, 7`), plus uniform starter clustering across `en`/`ta`/`pretrained`.
- **Supporting Evidence**: `phase31_hindi_bias_analysis.json`: `p27_sft_greedy_starts_delhi = 0`, `seeds {1,2,3,7} = 0`, `seed=42 = 8`; Pretrained `seed=42` opened `12/12` with `44:"("`.
- **Proposed Solution**: Keep inference defaults unchanged (`configs/generation_config.json`), and in evaluation benchmarks derive deterministic **per-prompt reproducible seeds** (e.g., `seed = base_seed + crc32(prompt_id) % 10000`) plus report greedy and multi-seed mean metrics alongside primary sampling. *(Do not change ORBIT model weights or inference defaults without approval).*
- **Expected Benefit**: Eliminates artificial `seed=42` first-token CDF collisions during evaluation, revealing true model starter diversity without distorting sampling behavior.
- **Potential Risks**: Slightly changes exact single-run determinism vs Phase 24–30 if single `seed=42` comparisons are expected; mitigate by running deterministic seed arrays cleanly.
- **Validation Method**: Re-evaluate Phase 27 (`48`) and Phase 26 (`80`) read-only on existing `SFT v0.2` across `3–5` seeds (`mean ± std` + greedy) and verify `"दिल्ली"` collapses from `66.7%` to baseline prior frequency (`~0%–8%`).
- **Estimated Implementation Complexity**: **Low** (evaluation script change only; zero training).

---

### Priority 2 (High Impact): Rebalance Length & Reduce Ultra-Short Extractive/MCQ Dominance (`C: Tamil/Telugu EOS`, `E: Dataset Composition`, `F: Template Reduction`)
- **Category**: A (Better multilingual instruction data), E (Response-length & EOS supervision), F (Repetitive response templates)
- **Identified Problem**: Telugu (`41.43% <=12` toks, `median=20`) and Tamil (`32.57% <=12` toks, `median=23`) datasets are dominated by ultra-short `tydiqa_te` (`median=6.0`, `1,550` rows) and templated `aya_ta` quizzes (`52.0%` `"விடை:"`/`"பதில்:"` + `529` `'...'` Thirukkural couplets), causing **`r = -0.9620`** premature `<|eos|>` cutoffs (`40%` Phase 26 Tamil `<12` toks, `25%` Phase 27 Telugu `<12` toks) and `21%–30%` smaller `ta`/`te` embedding updates.
- **Supporting Evidence**: `phase31_dataset_composition.json` & `phase31_eos_analysis.json`: `pos_05_11` SFT `P(EOS)` rose `32.6x` (`0.00040 -> 0.01304`); `ta` (`0.01112`) and `te` (`0.00849`) exceed `en` (`0.00594`) and `hi` (`0.00687`); `tydiqa_te` `p75 = 7` tokens.
- **Proposed Solution**:
  1. **Cap extractive/1-word spans (`<= 12` tokens)** to `<= 10%–12%` per language (`~540` instead of `2,237` in `te` and `1,759` in `ta`), replacing excess short `tydiqa_te` / `aya_ta` 1-word items with full-sentence explanations (`20–120` tokens) from open human/synthetic-free multilingual corpora or longer `aya` answers.
  2. **Downsample / strip repetitive templates**: cap `"விடை:"`/`"பதில்:"` MCQ prefixes in Tamil (`2,809 -> <=300`), cap `thirukkural_instruct_ta` (`529 -> <=150`), cap Telugu `A)/B)/C)/D)` MCQ letters (`346 -> <=100`), and cap English Sri Lanka trivia (`58 -> <=15`).
  3. **Normalize per-language assistant token budgets** so each of `en/hi/ta/te` contributes ~`300K–400K` supervised tokens rather than `hi=451K` vs `ta=285K`.
- **Expected Benefit**: Directly eliminates premature `<12`-token EOS cutoffs on `ta`/`te` generation (`40% -> <10%`) and equalizes per-language gradient signal (`delta_l2`) without adding parameters.
- **Potential Risks**: Removing short direct answers could raise verbosity on legitimate concise factual prompts (`"Mercury"` -> long paragraph); preserve a controlled `~10%` concise complete-sentence QA slice.
- **Validation Method**: Measure held-out `val.jsonl` per-language perplexity, `<12`-token rate on Phase 26/27 benchmarks, and teacher-forced `P(EOS)` at `pos_05_11`.
- **Estimated Implementation Complexity**: **Medium** (corpus filtering/re-curating script reusing Phase 28.3 cluster-dedup infrastructure).

---

### Priority 3 (High Impact): Replace Translated Hindi Prefix Noise & Expand Native Hindi/Telugu/Tamil Instruction Data (`B`, `A`)
- **Category**: B (Native Hindi, Telugu, Tamil instruction examples) & F (Template/prefix cleanup)
- **Identified Problem**: Hindi SFT relies **`84.78%` (`4,578 / 5,400`)** on IndicTrans2 translations (`indic_instruct_dolly_hi`, `indic_instruct_oasst1_hi`), introducing `40` broken standalone `"द ..."` titles (`"द गॉडफादर"`, `"द स्मिथ्स"`) and boosting `token 453 ("द")` probability `1,974x` (`0.00001 -> 0.01974`), plus English-centric Western trivia (`chrF++` filtered translations still retain English-source idioms like `"एक ए. आई."`).
- **Supporting Evidence**: `phase31_dataset_composition.json` & `phase31_hindi_bias_analysis.json`: `native_hi = 822 (15.2%)`, `translated_hi = 4,578 (84.8%)`, `40` `"द "` openings solely from `indic_instruct_dolly_hi`, `"क्षमा करें, लेकिन"` top-1 HI trigram (`27`).
- **Proposed Solution**:
  1. Filter/clean literal IndicTrans2 transliterated `"द <English_Title>"` (`40` records) and awkward English-refusal boilerplate (`"क्षमा करें..."`, `"एक ए. आई."`) from Hindi SFT data.
  2. Increase native human-authored Hindi, Telugu, and Tamil instruction-response share (e.g., expanding full-subset `aya_dataset` / `aya_collection` human-written verified entries beyond Phase 28's cap where license-compatible, targeting `>= 35%–50%` native Hindi).
- **Expected Benefit**: Lowers `P(453="द")` anomaly, removes unnatural translationese (`"ताजा, बृहस्पति..."`, `"एक ए. आई."`), and grounds Indic generations in authentic native phrasing.
- **Potential Risks**: Verified native open Indic instruction data (CC-BY / Apache-2.0) is scarce; overly aggressive removal of `dolly_hi`/`oasst1_hi` could reduce task diversity unless clean native replacements are audited first.
- **Validation Method**: Verify native % in manifest, step-0 logit entropy / rank of `453 ("द")` across Phase 27 HI prompts, and human inspection of HI/TE/TA naturalness.
- **Estimated Implementation Complexity**: **Medium–High** (source license audit + curation pipeline + Phase 28.3 deduplication re-run).

---

### Priority 4 (Targeted Quality): Add Multilingual Conversational Multi-Turn Diversity (`D`)
- **Category**: D (Improved conversational diversity)
- **Identified Problem**: Telugu (`0 / 5,400`) and Tamil (`0 / 5,400`) have **zero multi-turn dialogues** in `processed_v2\train.jsonl` (vs `199 en`, `183 hi`), causing `sft_te_conv_1` (`"1. నదులు"`, 6 toks) and `sft_ta_conv_1` (verbatim echo of prior assistant turn) to fail multi-turn resolution.
- **Supporting Evidence**: `phase31_dataset_composition.json`: `single_vs_multi_turn: {te: {single: 5400}, ta: {single: 5400}, en: {single: 5201, multi: 199}, hi: {single: 5217, multi: 183}}`.
- **Proposed Solution**: Curate or collect open-licensed multi-turn `2–3` turn dialogues (`context <= 256` tokens) for Telugu and Tamil (`~300–500` clean multi-turn examples per language matching `en`/`hi` ratios, with assistant-only loss + multi-turn `<|eos|>` supervision cleanly preserved).
- **Expected Benefit**: Teaches coreference resolution across `U: ... A: <eos> U: ... A: ` boundaries in Telugu and Tamil rather than echoing Turn 1 or stopping prematurely.
- **Potential Risks**: `context_length = 256` tightly bounds multi-turn history in Indic BPE (`~85` prompt toks mean in `te`); keep dialogues to concise 2-turn exchanges (`<= 220` tokens total).
- **Validation Method**: Evaluate Phase 27 `conversational_continuation` subset (`8` items across 4 languages) and inspect coreference resolution qualitatively.
- **Estimated Implementation Complexity**: **Medium**.

---

### Priority 5 (Bounded at 13.82M Capacity): Balanced Elementary Reasoning, Closed-Book QA & Arithmetic Mix (`C`)
- **Category**: C (Balanced reasoning and arithmetic examples)
- **Identified Problem**: Arithmetic (`458 / 21,600` heuristic hits = `2.12%`, `ta = 0.65%`) and logical deduction are severely underrepresented and mostly embedded inside passage reading comprehension, contributing to `0/8` QA and `0/8` arithmetic accuracy.
- **Supporting Evidence**: `phase31_semantic_failure_analysis.json` (`0/8` factual QA, `0/8` arithmetic, `1/8` incidental reasoning match) & `phase31_dataset_composition.json` (`arithmetic_like_prompt: en=117, hi=134, ta=35, te=172`).
- **Proposed Solution**: Add a clean, balanced synthetic-free or programmatically verified deterministic elementary slice (`~500–800` examples per language, e.g., simple 1–2 digit arithmetic, comparison ordering, short factual QA without `Context:` leaks, using plain `<= 40`-token explanations) ONLY after Priorities 2–3 fix length/prefix quality. **Important realism note**: Given `13.82M` parameters and byte-level 8K tokenization, do *not* expect high mathematical generalization beyond narrow pattern accuracy.
- **Expected Benefit**: Tests cleanly whether modest arithmetic/comparative supervision improves simple single-step reasoning from `~0%` within the `13.82M` budget.
- **Potential Risks**: Synthetic math/logic templates risk causing template memorization/overfitting (`13.82M` capacity constraint) and hurting open-ended perplexity; keep mix `< 10%` of training corpus.
- **Validation Method**: Unseen Phase 27 `basic_arithmetic` & `simple_reasoning` categories plus validation perplexity monitoring to confirm zero degradation on `val.jsonl`.
- **Estimated Implementation Complexity**: **Medium**.

---

### Priority 6 (Controlled Retraining Only After Data Remediation): Controlled SFT v2 (`G`) & Assessment of PEFT (`H`) / Architecture Scaling
- **Category**: G (Carefully controlled additional SFT from `v0.2 best`) & H (Parameter-efficient fine-tuning assessment)
- **Identified Problem & Recommendation on More Training (`G`)**: Running *more epochs* on the current `processed_v2` dataset is **NOT justified** (`val_loss` already improved monotonically to step `2,025` with `0` overfitting and `delta_W = 4.05%`, while biases stem from dataset skew/template structure and `13.82M` pretraining limits). Additional SFT should ONLY run **from scratch starting from `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`** (never stacked onto Phase 29 weights) **after Priorities 2–5** deliver a rebalanced SFT corpus (`sft_v2`), using Phase 29's validated `lr=3e-5 -> 3e-6`, `warmup=150`, `bs=8`, `accum=4`, and `patience=3`.
- **Assessment of PEFT / LoRA (`H`)**: **NOT justified right now.** Phase 29 full-parameter SFT already runs on RTX 3050 6GB VRAM using only **`865.13 MB`** peak allocated VRAM (`1,042 MB` reserved) and `2.0 GB` host RSS in `13.5` minutes, while full `token_embedding` (`+6.08%`) and `blocks.0.attn.out_proj` (`+15.71%`) updates were crucial to adapt from pretraining to `\nA:` + `<|eos|>`. LoRA would restrict embedding/prefix adaptation without solving any memory bottleneck.
- **Longer-Term Note on Capacity & Architecture (`v0.3+`)**: Because `13.82M` parameters and `256` context length impose an absolute ceiling on parametric world facts and multi-step deduction (`Pretrained v0.2` itself scored `6.25%` before SFT), if a rebalanced `sft_v2` run at `13.82M` achieves clean EOS/style yet stays `< 25%` on factual QA/reasoning, that provides empirical justification for scaling ORBIT-LLM capacity (e.g., `~45M–85M` params / `512` context on pretraining v3) in a future dedicated architecture phase — while **keeping `8K` tokenizer and `v0.2` frozen in Phase 31**.
