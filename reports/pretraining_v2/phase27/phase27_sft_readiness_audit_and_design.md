# Phase 27 — Supervised Fine-Tuning (SFT) Readiness Audit & Training Design

**Project**: ORBIT-LLM v0.1 (`13,817,856` parameters, `vocab_size = 8,000`, `context_length = 256`, decoder-only Transformer)  
**Target Starting Checkpoint**: `v0.2 best` (`C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`, step `22,314`, val loss `3.4517`)  
**Phase Status**: Read-only audit, planning, UTF-8 trace, SFT format prototyping, and `v0.2` SFT baseline benchmarking (**no training started; all checkpoints, tokenizer files, model configs, and datasets untouched**).

---

## 1. Architecture Readiness Audit (Step 1)

Inspected source modules directly: `configs/model_config.json`, `orbit/model/{orbit_model.py, embeddings.py, positional_encoding.py, attention.py, transformer_block.py, feedforward.py, normalization.py, initialization.py}`, `orbit/tokenizer/{tokenizer.py, byte_encoder.py, vocabulary.py}`, `orbit/data/storage.py`, `orbit/training/{trainer.py, dataset.py, dataloader.py, loss.py, optimizer.py, scheduler.py, checkpoint.py}`, `orbit/inference/engine.py`, and `scripts/pretrain.py`.

### 1.1 Architecture Compatibility Verdict: **READY (No Model Architecture Edits Required)**
- **Model Topology (`ORBITConfig` / `ORBITModel`)**:
  - `vocab_size = 8000`, `n_layers = 6`, `n_heads = 6` (`head_dim = 64`), `d_model = 384`, `d_ff = 1536` (`GELU`), `normalization = "layernorm"`, `positional_encoding = "learned"`, `tie_word_embeddings = true`.
  - Exact parameter count: **`13,817,856`** (`token_embedding = 3,072,000` shared with `lm_head`; `positional_encoding = 98,304`; `transformer_blocks = 10,646,784`; `final_norm = 768`).
- **Native SFT Capabilities Already Present**:
  1. **Native Prompt Loss Masking (`ignore_index = -100`)**: `ORBITModel.forward()` computes `F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1).long(), ignore_index=ignore_index)` where default `ignore_index = -100`. Prompt/user/header tokens and padding positions can be masked out cleanly by setting `targets = -100`.
  2. **Padding-Safe Attention**: `CausalSelfAttention.forward()` accepts boolean `attention_mask` `(B, T)` (`True` keeps key, `False` masks padding) and applies `key_keep | eye` so padded query rows remain numerically safe (zero `NaN` in softmax; confirmed `max_pad_key_attention_weight = 0.0` in Phase 14 audit).
  3. **Token-Weighted Accumulation & Validation**: `ORBITTrainer.train()` weights accumulated microbatches strictly by `valid_count = (targets != ignore_idx).sum()`, skips windows with `0` valid targets (`trainer.py` L477), evaluates `evaluate_with_status()` weighted by `valid_tokens`, and supports `bfloat16` AMP, decoupled `AdamW`, cosine warmup LR decay, gradient clipping, best-checkpoint saving, and early stopping.
  4. **Stage Metadata Support**: Both `orbit/training/checkpoint.py` (`TRAINING_STAGES`) and `orbit/inference/engine.py` (`TRAINED_STAGES`) already support `"fine_tuning"` and `"instruction_tuning"`.
- **Special Tokens (`checkpoints/tokenizer_production_v1`)**:
  - Contiguous `0..7999` IDs: `pad_token_id = 0` (`<|pad|>`), `bos_token_id = 1` (`<|bos|>`), `eos_token_id = 2` (`<|eos|>`), `unk_token_id = 3` (`<|unk|>`), byte fallback `4..259`, plus `7,740` BPE merges (`7,740 + 260 = 8,000`). Aligns 1:1 with `configs/model_config.json`.

### 1.2 Why Current Pretraining Pipeline (`scripts/pretrain.py` + `DocumentMemmapDataset`) Cannot Be Reused As-Is for SFT
| Component | Current Pretraining Behavior | Gap for SFT | Required Future Phase 28 Change |
| :--- | :--- | :--- | :--- |
| **Dataset (`DocumentMemmapDataset`)** | Reads raw 1D `uint16` shards + `.idx.npy` and sets every token `t[1:]` as a target; splits documents `>257` toks into independent chunks. | Cannot distinguish prompt tokens (`-100`) from assistant targets; sliding chunks would drop user instructions on tail slices. | Add `SFTDataset` yielding `(input_ids, target_ids)` with prompt/header positions pre-masked to `-100`. |
| **Packing / Attention Mask** | `CausalSelfAttention` rejects 4D `(B, 1, T, T)` masks (`L76-78`). `pretrain.py` forbids `MultiShardMemmapDataset`. | Packed multi-example SFT in one row leaks cross-example attention (`0.6636` weight measured in Phase 14). | Use **unpacked** `1 example per row`, right-padded per batch via `collate_lm_batch(..., pad_token_id=0, ignore_index=-100)`. |
| **Context Length (`256`)** | `LearnedPositionalEmbedding(256, 384)` & `causal_mask(256, 256)` cap `input_ids` length at `256` tokens (`<=257` unshifted incl. `<\|eos\|>`). | Long SFT pairs (>257 total tokens) raise `ValueError` or risk silently truncating `<\|eos\|>` if naively sliced. | Enforce strict length filtering/budgeting in SFT preprocessing so `<\|eos\|>` always sits inside `pos <= 255`. |
| **Launcher (`scripts/pretrain.py`)** | Hardcodes `DocumentMemmapDataset` and `.bin`/`.idx.npy` validation (`_validate_memmap_metadata`). | Cannot load conversational JSONL / masked SFT shards directly. | Add dedicated `scripts/sft.py` supporting `--init-from-weights`, `--training-stage instruction_tuning`, and SFT train/val loaders. |
| **Inference Encoding (`engine.py`)** | `generate_with_metrics()` calls `tokenizer.encode(prompt, add_bos=True, add_eos=False)` (default `parse_special_tokens=True`). | Safe for assistant control tags, **but** untrusted raw user text in SFT training or multi-turn chat could accidentally match `<\|eos\|>` if `parse_special_tokens=True`. | Encode user/assistant strings individually with `parse_special_tokens=False` when constructing SFT tensors; sanitize user inputs in chat UI. |

---

## 2. Dataset Readiness Audit (Step 2)

Inspected `data/manifests/*`, `data/raw/*`, `data/sample/sample_corpus.txt`, `data/tokenizer_corpus/*`, `data/training/train_00000..00003.jsonl`, and `data/validation/val_00000.jsonl`.

### 2.1 Existing Project Datasets Inventory
- **Verdict: ZERO instruction-response / conversational SFT datasets exist in `ORBIT-LLM` today.**
- All `68,385` retained documents (`64,966` train = `378.99 MB` clean UTF-8 / `83,172,859` tokens; `3,419` val = `20.49 MB` / `4,543,166` tokens) have unlabeled document schema `{doc_id, text, doc_hash, source_id, license, source_origin, declared_language, detected_language, ...}` sourced strictly from:
  1. `wikimedia/wikipedia` (`20231101.en/hi/te/ta`, `cc-by-sa-3.0 OR gfdl`) — encyclopedic articles.
  2. `ai4bharat/sangraha` (`verified/eng/hin/tel/tam`, `cc-by-4.0`) — verified web/document prose.
  3. `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `odc-by`) — English educational web pages.
- **Data Quality & Leakage Baseline**: `0` exact duplicates, `0` replacement/control/surrogate chars, `0` JSON/UTF-8 parse errors, `0` train/val leakage (`phase11_validation_report.json`). Average doc length is `1,280.25` tokens (`median = 659`).
- **Smoke Files**: `data/sample/sample_corpus.txt` (`698` B) and `data/tokenizer_corpus/*.txt` (`3,186` B total) are technical/language verification sentences only.
- **Conclusion**: Pretraining data must **not** be re-labeled as instruction-response data; Phase 28 requires sourcing/curating dedicated openly licensed multilingual SFT datasets.

### 2.2 Vetted Open Candidate SFT Sources for Future Phase 28 Investigation (Not Downloaded)
| Candidate Dataset | Languages Relevant to ORBIT | Nature & Origin | Declared License | Audit Notes & Restrictions for Phase 28 |
| :--- | :--- | :--- | :--- | :--- |
| **`CohereForAI/aya_dataset`** | EN, HI, TE, TA (among 65 langs) | Human-annotated native prompt-completion pairs (`>204k` overall) | **Apache 2.0** | Verify exact per-language counts (`eng`, `hin`, `tel`, `tam`) & length distribution `<=256` toks before selection; highest licensing & human-written provenance fit. |
| **`databricks/databricks-dolly-15k`** | EN (`~15k`) | Human-authored by Databricks employees (QA, summarization, brainstorm, classification) | **CC BY-SA 3.0** | English-only; clean non-synthetic benchmark/seed source for concise instructions; requires capping EN sampling so EN does not drown Indic examples. |
| **`OpenAssistant/oasst1`** | EN + multilingual (`35+` langs) | Human crowd-sourced multi-turn conversation trees | **Apache 2.0** | Strong human conversational continuation & EOS behavior source for EN; check exact HI/TE/TA counts (likely small/sparse for TE/TA) and filter short turns `<=256` toks. |
| **`ai4bharat/indic-instruct-data-v0.1`** | EN, HI (**no native TE/TA in v0.1**) | Mixed 8 subsets (`wikihow`, `anudesh`, `dolly`, `oasst1`, `flan_v2`, `lm_sys`, `hh-rlhf`, `nmt-seed`) | **Component-wise** (mixed: Apache 2.0 / CC-BY-SA-3.0 / AI4Bharat open terms) | **Caution**: `anudesh` includes Llama-2-70B generated Hindi responses and some subsets are NMT-translated (`IndicTrans2`); exclude unverified/LLM-synthesized subsets per ORBIT rules unless explicitly approved, and check per-subset licenses. |

---

## 3. SFT Data Format Design (Step 3)

### 3.1 Proposed Template Within Unmodified 8,000 Vocabulary
Preserving `vocab_size = 8,000` (`PAD=0, BOS=1, EOS=2, UNK=3`), use a deterministic plain-Markdown role-delimited chat format paired with `<|bos|>` and per-turn `<|eos|>`:

- **Single-turn**:  
  `<|bos|>### User:\n{user_message}\n### Assistant:\n{assistant_response}<|eos|>`
- **Multi-turn (`k` turns)**:  
  `<|bos|>### User:\n{u1}\n### Assistant:\n{a1}<|eos|>\n### User:\n{u2}\n### Assistant:\n{a2}<|eos|>`
- **Shifted Training Tensors**:
  - `input_ids  = full_ids[:-1]` (length `<= 256`)
  - `target_ids[i] = full_ids[i + 1]` if `loss_mask[i + 1] == 1` else `-100`
  - Supervision applies **strictly** to `{assistant_response}` tokens plus trailing `<|eos|>` (`id = 2`) for every assistant turn; `<|bos|>`, `"### User:\n"`, `{user_message}`, `"\n### Assistant:\n"`, and `"<|pad|>"` are masked (`-100`).
  - **Security Invariant**: Encode `{user_message}` and `{assistant_response}` with `parse_special_tokens=False` before appending trusted control IDs (`bos_token_id=1`, `eos_token_id=2`), preventing prompt-injection of `<|eos|>` / `<|bos|>`.

### 3.2 Real Token-Level Verification via Production ORBIT Tokenizer (`checkpoints/tokenizer_production_v1`)
Verified fixed header overhead (`parse_special_tokens=False`):
- `'### User:\n'` -> `7` tokens `[39, 39, 39, 7078, 286, 62, 14]` (`roundtrip_ok = True`)
- `'\n### Assistant:\n'` -> `9` tokens `[14, 39, 39, 39, 3703, 509, 612, 62, 14]` (`roundtrip_ok = True`)
- Total single-turn framing overhead = `1 (BOS) + 7 + 9 + 1 (EOS) = 18 tokens`, leaving **`238` usable payload tokens** inside `context_length = 256`.

Concrete outputs generated via `sft_format_examples.py`:
1. **English single-turn**: `full_len = 33`, `input_len = 32`, `supervised = 9`, `masked = 23`, `truncated = False`
   - `first_20_inputs `: `[1, 39, 39, 39, 7078, 286, 62, 14, 3638, 392, 280, 4893, 317, 1867, 67, 14, 39, 39, 39, 3703]`
   - `first_20_targets`: `[-100, -100, ..., -100]` (`20` masked positions)
   - `last_15_inputs  `: `[39, 39, 3703, 509, 612, 62, 14, 671, 4893, 317, 1867, 392, 1582, 6027, 50]`
   - `last_15_targets `: `[-100, -100, -100, -100, -100, -100, 671, 4893, 317, 1867, 392, 1582, 6027, 50, 2]` (loss starts exactly at `671`=`'The'` predicted from `14`=`'\n'` and ends cleanly on `2`=`<|eos|>`)
2. **Hindi single-turn** (`"भारत की राजधानी क्या है?"` -> `"भारत की राजधानी नई दिल्ली है।"`): `full_len = 32`, `input_len = 31`, `supervised = 9`, `masked = 22`, `last_targets = [..., 7478, 506, 7552, 431, 890, 4629, 397, 384, 2]`.
3. **Telugu single-turn** (`"భారతదేశ రాజధాని ఏది?"` -> `"భారతదేశ రాజధాని న్యూఢిల్లీ."`): `full_len = 42`, `input_len = 41`, `supervised = 15`, `masked = 26`.
4. **Tamil single-turn** (`"இந்தியாவின் தலைநகரம் எது?"` -> `"இந்தியாவின் தலைநகரம் புது தில்லி ஆகும்."`): `full_len = 42`, `input_len = 41`, `supervised = 15`, `masked = 26`.
5. **Two-turn English conversation**: `full_len = 82`, `input_len = 81`, `supervised = 28`, `masked = 53` (`decoded_supervised_only`: `'Mercury and Venus are two planets in the solar system.<|eos|>Mercury is closer to the Sun.<|eos|>'`).

### 3.3 Critical Empirical Format Finding from `v0.2` Baseline
Testing `### User:\n...\n### Assistant:\n` directly on the un-tuned `v0.2` base checkpoint revealed that ASCII `"###"` + English `"User:"`/`"Assistant:"` activates noisy web-Markdown priors (`#Systems:`, `# User:`, `<disselect>`), pulling non-English prompts sharply toward English (`mean_target_script_pct = 13.42% HI, 16.07% TE, 37.79% TA`). SFT training must therefore pair this delimiter with **balanced multilingual Indic assistant responses** so gradient updates condition `"\n### Assistant:\n"` to mirror the user's language (`EN/HI/TE/TA`).

---

## 4. Multilingual Training Strategy (Step 4)

### 4.1 Token Asymmetry & Pretraining Bias Evidence
- Pretraining token shares (`83,172,859` tokens in `tokenized_dataset_report.json`): **EN `57.11%`** (`47.50M`), **HI `18.16%`** (`15.10M`), **TE `13.00%`** (`10.81M`), **TA `11.33%`** (`9.42M`), Mixed `0.41%`.
- Measured prompt token lengths on the `48`-prompt SFT benchmark (`12` per language): EN `44.75`, HI `47.75` (`1.07×`), TE `50.92` (`1.14×`), TA `52.83` (`1.18×`). Thus Indic samples consume ~`1.07×–1.18×` more tokens for equal semantic content inside the `256`-token cap.

### 4.2 Recommended Multilingual SFT Distribution & Controls
- **Target Sample Balance**: **Strict `25% EN / 25% HI / 25% TE / 25% TA` by supervised sample count** (or `22% EN / 26% HI / 26% TE / 26% TA` if balancing by supervised response tokens). Never allow EN > `30%` of SFT examples—especially given EN's `57.11%` pretraining dominance and `v0.2`'s observed English header bias.
- **Handling Scarcity**: Human Telugu and Tamil SFT data in open datasets (`aya_dataset`) is typically smaller than English (`dolly-15k` + `oasst1`). Balance via:
  1. Capping English SFT subsampling strictly to match the minimum/balanced target quota per language (or gentle `<=2×–3×` capped epoch oversampling of clean native TE/TA/HI examples with distinct shuffled seeds + strict near-duplicate filtering so Indic sets do not overfit).
  2. Never back-filling TE/TA shortfalls with massive unverified/synthetic English data.
- **Length Capping Balance**: Filter long examples (`>257` total tokens) uniformly across all 4 languages so TE/TA complex instructions are not disproportionately dropped; measure language balance **after** final `<=256` tokenization, not before.
- **Independent Per-Language Evaluation**: Compute separate validation loss (response-only masked cross-entropy), EOS termination rate, UTF-8 validity, script retention, and `sft_eval_benchmark.json` task pass rates independently for EN, HI, TE, and TA after every evaluation checkpoint.

---

## 5. Hardware & Training Feasibility on RTX 3050 6GB + 24GB RAM (Step 5)

| Dimension | Pretraining Baseline (Measured) | Phase 28 SFT Estimate & Design |
| :--- | :--- | :--- |
| **Parameter Regime** | Full `13,817,856` params (Phase 22) | **Full Fine-Tuning (`13.82M` params)** — LoRA/adapters unnecessary & adds complexity; full model weighs only `~52.7 MB` FP32 |
| **Peak GPU VRAM (`bf16` AMP + AdamW)** | `bs=4, T=256`: `497.16 MB` alloc (`538 MB` resv)<br>`bs=8, T=256`: `862.97 MB` alloc (`960 MB` resv)<br>`bs=16, T=256`: `1401.75 MB` alloc (`1638 MB` resv) | **`<= 863 MB` allocated** (`<15%` of `6,143.5 MB` RTX 3050 VRAM) with `bs=8`, often lower due to dynamic batch `max_len <= 256` |
| **Precision & Optimizer Memory** | `bfloat16` AMP (Ampere sm_86), `AdamW` FP32 (`105.42 MB` states + `~52.7 MB` weights + `~52.7 MB` grads ≈ `211 MB` static) | Keep `bfloat16` AMP (no `GradScaler` needed) + `AdamW` (`weight_decay=0.01`, `betas=(0.9, 0.95)`) |
| **Batch & Accumulation** | `batch_size = 8`, `grad_accum = 4` (`eff_batch = 32`) | `batch_size = 8`, `grad_accum = 4` (`eff_batch = 32`; or `grad_accum = 2` -> `16` for smaller `<20K` SFT datasets) |
| **System RAM Pressure** | `process_rss_mb = 644.27 MB` (out of `24,260.71 MB` RAM, `~4–6.2 GB` free) on `158.64 MB` memmap shards | `10K–40K` SFT pairs (`~10–40 MB`) consumes `<300 MB` RAM; safe with `num_workers = 0, pin_memory = false` (Windows safe) |
| **Checkpoint Storage** | `165,948,549` bytes (`~165.95 MB`) per checkpoint | `5–8` checkpoints (`best`, `latest`, + periodic) = `~0.83–1.33 GB` outside OneDrive under `C:\orbit_runs\sft_v1\` |
| **Recommended LR & Schedule** | Stage-2 pretrain: `lr=1e-4 -> 1e-5`, `warmup=400` | **`lr = 2e-5` to `3e-5`**, `min_lr = 2e-6`, **`cosine` decay**, **`5–10%` linear warmup**, **`2–3` epochs**, `max_grad_norm = 1.0`, **`early_stopping_patience = 2–3`** |
| **Estimated Duration** | `11,157` steps took `8,091.4s` (`~0.725s/step`) | For `20K–40K` examples @ `eff_batch=32` × `3` epochs (`1,875–3,750` steps): **`~25–50 minutes`** on RTX 3050 GPU |

---

## 6. SFT Evaluation Benchmark Design & `v0.2` Baseline (Step 6)

Created and locked **`C:\orbit_runs\pretraining_v2\reports\phase27\sft_eval_benchmark.json`** (`sha256 = 9fc5638925163b31e743db3db929b1c87baa5be82caa63bd95dacb013f3de262`) containing **`48` newly authored multilingual prompts** (`12` per language: `EN`, `HI`, `TE`, `TA`; `2` each across `6` explicit categories covering all `10` evaluation requirements: `instruction_following`, `question_answering`, `basic_arithmetic`, `simple_reasoning`, `multilingual_response`, `conversational_continuation`).

- **Decontamination Guarantee**: Scanned all `68,385` pretraining/validation JSONL documents — verified **`0` exact substring matches** and **`0` six-word contiguous span overlaps**. The benchmark SHA-256 will be checked to block leakage into any future Phase 28 SFT training split.

### Measured `v0.2 best` Baseline (`C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`, `step = 22,314`)
Evaluated strictly read-only (`strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `max_tokens=96`, `seed=42`, `stop_on_eos=True`) -> full log saved in `phase27_v0_2_baseline_eval.json`:

| Scope | Count | EOS Term % | Mean Len | `D1 / D3` | Target Script % | UTF-8 `\ufffd` | Exact Answer Hits | Latency (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OVERALL** | `48` | **`8.33%`** (`4/48`) | `92.90` | `0.6955 / 1.0000` | **`41.82%`** | `0` | **`2 / 32` (`6.25%`)** | `2.080s` (`44.92`) |
| English (`en`) | `12` | `8.33%` | `94.92` | `0.6790 / 1.0000` | `100.00%` | `0` | `1 / 8` (`12.50%`) | `2.1984s` (`43.63`) |
| Hindi (`hi`) | `12` | `8.33%` | `90.75` | `0.6944 / 1.0000` | **`13.42%`** | `0` | `1 / 8` (`12.50%`) | `2.0330s` (`44.83`) |
| Telugu (`te`) | `12` | `8.33%` | `91.92` | `0.6838 / 1.0000` | **`16.07%`** | `0` | `0 / 8` (`0.00%`) | `2.0830s` (`44.28`) |
| Tamil (`ta`) | `12` | `8.33%` | `94.00` | `0.7248 / 1.0000` | **`37.79%`** | `0` | `0 / 8` (`0.00%`) | `2.0054s` (`46.95`) |

- **By Category Exact Answer Accuracy**: `question_answering = 0/8 (0.0%)`, `basic_arithmetic = 0/8 (0.0%)`, `conversational_continuation = 0/8 (0.0%)`, `simple_reasoning = 2/8 (25.0%)` (false-positive lexical echoes `'Ravi'`/`'रोहन'` inside irrelevant hashtag/URL prose).
- **Baseline Diagnosis**: Confirms `v0.2` has zero instruction compliance, near-zero QA/arithmetic utility, low natural EOS closure (`8.33%`), and strong English drift behind `"### Assistant:\n"`, establishing clear quantitative targets for future SFT.

---

## 7. UTF-8 Replacement Character (`\ufffd`) Investigation (Step 7)

Inspected `checkpoints/tokenizer_production_v1` vocabulary, `orbit/tokenizer/tokenizer.py` (`decode()`), `data/manifests/train_quality_report.json` & `val_quality_report.json`, and all **`9`** `\ufffd` cases recorded across `800` runs in Phase 26 (`5` trailing, `4` interior).

### Root Cause Findings
1. **No Dataset Corruption**: `train_quality_report.json` & `val_quality_report.json` verify **`0` replacement, control, surrogate, or private-use characters** across all `68,385` source documents.
2. **No `ORBITTokenizer.decode()` Bug**: `decode()` (`orbit/tokenizer/tokenizer.py` L269–303) correctly accumulates raw bytes across adjacent non-special tokens into `raw_buf = bytearray()` before calling `raw_buf.decode("utf-8", errors="replace")`.
3. **Byte-Level Cross-Character BPE Merges (`197 / 8,000` tokens)**: Out of `7,996` non-special tokens, `7,799` decode as valid standalone UTF-8 while **`197` tokens are partial/incomplete UTF-8 byte fragments** (`128` base `0x80..0xFF` bytes + `69` learned merges that end or start mid-codepoint across 3-byte Indic characters). Examples:
   - Token `543`: hex `e0 a5 87 e0 a4` (`'े'` + incomplete 2-byte Devanagari lead `0xE0 0xA4`)
   - Token `1898`: hex `a1 e0 a4 bc` (orphan continuation `0xA1` + nukta `'़'`) — designed to pair after `543` to form `'ेड़'` (`'पेड़ों'`).
   - Token `740`: hex `e0 b0 b0 e0 b1 8d e0 b0` (`'ర్'` + incomplete Telugu lead `0xE0 0xB0`).
   - Token `281`: hex `e0 b1 8d e0 b0` (`'్'` + incomplete Telugu lead `0xE0 0xB0`).
4. **Origin of the `5` Trailing `\ufffd` Cases (`te_gk_1`, `te_reas_3`, `te_gk_4`, `te_cont_1`)**: All occurred strictly at **`step = 95` (`max_tokens = 96` truncation)** when the last sampled token was cross-character prefix `740` or `281`, leaving an unfinished `e0 b0` sequence at cutoff (`unexpected end of data`).
5. **Origin of the `4` Interior `\ufffd` Cases (all on Hindi `hi_exp_4`)**: In Baseline `A`, `v0_2` emitted paired tokens `[543, 1898]` cleanly (`'पेड़ों'`, `0` errors). Under **`B`/`E` (`repetition_penalty = 1.15`)**, `543` got penalized on reuse at step `14`, selecting `1124` (`e0 a4 be e0 a4 95` = `'ाक'`) before `1898` (`a1 e0 a4 bc`) -> orphan start byte `0xA1` -> `'पाक\ufffd़'`. Under **`D` (`no_repeat_ngram_size = 3`)**, blocking `[..., 543, 1898]` forced step `77` after `543` to pick `851` (complete UTF-8 `'ड़'`) -> dangling `0xE0 0xA4` -> `'पे\ufffdड़ते'` / `'पे\ufffdड़ों'`.

### Safe Recommendations (Without Modifying `vocab.json` or Retraining Tokenizer)
1. **Inference Truncation Cleanliness (Immediate Safe Option)**: In `AutoregressiveGenerator` / `ORBITInference`, allow `1–2` trailing grace steps if `raw_buf` ends in an incomplete UTF-8 byte prefix when hitting `max_tokens`, OR strip trailing incomplete UTF-8 continuation/prefix bytes before final decode (`eliminates 5/9 cases`).
2. **UTF-8 Automaton Logit Masking (Optional Decoding Constraint in `sampler.py`)**: Track pending UTF-8 byte state (`0, 1, 2, or 3` required continuation bytes `0x80..0xBF`) during autoregressive sampling and mask incompatible vocabulary tokens so `repetition_penalty` or `no_repeat_ngram_size` can never pair invalid UTF-8 boundaries (`eliminates remaining 4/9 interior cases with zero tokenizer changes`).

---

## 8. Protected Artifacts Verification

Verified pre/post SHA-256 hashes across `10` core protected files (`checkpoints/v0_1`, `checkpoints/v0_2 best & latest`, `configs/model_config.json`, `configs/generation_config.json`, `tokenizer_production_v1/*`): **`0` mismatches**. No training or checkpoint modification was performed.
