# Phase 26 — Step 2: EOS Termination Behavior Investigation

## 1. Investigation Summary & Root Cause Classification

**Objective**: Determine why `399 / 400` runs in Phase 25 reached `max_tokens = 96` without emitting `<|eos|>`.

**Verdict**: The root cause is **Category A (Training Data document-length scale) + Category E (Learned Base Language Model Behavior)**—not an inference bug:
- **B. Tokenizer Configuration**: Correct (`eos_token_id = 2`, `"<|eos|>"`).
- **C. Sampling Logic**: Correct (EOS is never artificially suppressed or filtered out by `repetition_penalty` or `no_repeat_ngram_size`; `eos_modified = 0` across all `2,304` probed steps).
- **D. Inference Stopping Logic**: Correct (`stop_on_eos=True` immediately terminates generation on token `2`, verified via forced-EOS probe returning `stopped_on_eos=True, tokens_generated=4, last_token=2`).
- **A + E. Training Data & Learned Model Behavior**: Pretraining documents are long encyclopedic/web articles (`median = 659` tokens, `mean = 1,280.3` tokens), making `<|eos|>` (`0.0716%` of targets, `1` per `1,395.8` tokens) an infrequent long-document closure token. Both checkpoints strongly predict EOS at true document completions (`82.25%` top-1 on `v0_1`, `84.0%` top-1 on `v0_2`), while predicting multi-paragraph continuation (`median P(EOS) ~ 4–6e-5`, median rank `~2,300–2,700`) during short `96`-token prompt continuations.

Because no inference bug exists, no inference code was modified.

---

## 2. Tokenizer, Preprocessing & Dataset Window Alignment

- `configs/model_config.json` `eos_token_id = 2` matches `ORBITTokenizer.eos_token_id = 2` (`"<|eos|>"`).
- `scripts/prepare_tokenized_dataset.py` tokenizes each training document with `encode(text, add_bos=True, add_eos=True, parse_special_tokens=False)`.
- `DocumentMemmapDataset` (`orbit/data/storage.py`) creates contiguous windows strictly inside individual document boundaries so every document's final training window ends with `<|eos|>` (`2`) at target `y[-1]`.

### Training Corpus Target & Document-Length Statistics (`data/tokenized/training`)
| Metric | Measured Value |
| :--- | :---: |
| Total training documents | `64,966` |
| Total training windows | `357,006` |
| Windows ending with EOS target | `64,966` (`18.2%`) |
| Total valid prediction targets | `90,678,989` |
| Total EOS targets | `64,966` (`0.0716%`) |
| Mean valid tokens per EOS target | `1,395.8` |
| Document token length — Min / P25 | `26` / `384` |
| Document token length — Median (P50) / Mean | `659` / `1,280.3` |
| Document token length — P95 / Max | `4,179` / `140,860` |
| Documents `<= 128` tokens | `3.27%` |
| Documents `<= 256` tokens | `12.81%` |

Even short prompts plus `96` generated tokens total only ~`100–130` tokens—shorter than `96.73%` of training documents.

---

## 3. Held-Out Validation Probing (Doc-End vs Mid-Doc)

Probed `400` held-out validation documents (`100` each from `en`, `hi`, `te`, `ta`) at the actual EOS target position vs an interior mid-document position:

| Checkpoint | Position | Mean `P(EOS)` | Median `P(EOS)` | Median Rank | Top-1 | Top-10 | Top-40 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` (step 11157) | True Document End | `0.707` | `0.892` | `0` | `82.25%` | `89.25%` | `94.0%` |
| `v0_1` (step 11157) | Mid-Document | `0.005658` | `5.5e-05` | `339` | — | — | — |
| `v0_2` (step 22314) | True Document End | `0.7271` | `0.9005` | `0` | `84.0%` | `90.5%` | `94.5%` |
| `v0_2` (step 22314) | Mid-Document | `0.005116` | `3.8e-05` | `404` | — | — | — |

### Per-Language True Document-End `P(EOS)` (`100` docs per language)
| Language | `v0_1` Mean / Median | `v0_1` Top-1 / Top-40 | `v0_2` Mean / Median | `v0_2` Top-1 / Top-40 |
| :--- | :---: | :---: | :---: | :---: |
| English (`en`) | `0.7293` / `0.8688` | `87.0%` / `97.0%` | `0.7456` / `0.8652` | `91.0%` / `97.0%` |
| Hindi (`hi`) | `0.6714` / `0.8896` | `77.0%` / `90.0%` | `0.6935` / `0.8947` | `79.0%` / `92.0%` |
| Telugu (`te`) | `0.7082` / `0.9105` | `84.0%` / `91.0%` | `0.7284` / `0.9226` | `84.0%` / `92.0%` |
| Tamil (`ta`) | `0.719` / `0.9334` | `81.0%` / `98.0%` | `0.7407` / `0.922` | `82.0%` / `97.0%` |

Both checkpoints know precisely how to emit `<|eos|>` when document-level closure is reached. Stage-2 pretraining (`v0_2`) slightly sharpened doc-end EOS prediction (`82.25% -> 84.0%` top-1) while further reducing mid-doc EOS probability (`5.5e-05 -> 3.8e-05`).

---

## 4. Live Short-Prompt Trace & Forced-EOS Stopping Verification

Instrumented `12` live `96`-token prompt continuations (`1,152` steps per `(checkpoint, config)`) across `A_baseline`, `B_rep_1.15`, and `D_ngram_3`:

| Checkpoint | Config | Mean `P(EOS)` | Max `P(EOS)` | Median Rank | Min Rank | Steps EOS in Top-40 | Steps EOS in Top-p (0.9) | `eos_modified` Count |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A_baseline` | `4.3e-5` | `0.00268` | `2,453` | `27` | `1 / 1152` | `0 / 1152` | `0` |
| `v0_1` | `B_rep_1.15` | `4.6e-5` | `0.004274` | `2,327` | `13` | `3 / 1152` | `0 / 1152` | `0` |
| `v0_1` | `D_ngram_3` | `5.3e-5` | `0.005572` | `2,244` | `23` | `1 / 1152` | `0 / 1152` | `0` |
| `v0_2` | `A_baseline` | `5.8e-5` | `0.010424` | `2,682` | `11` | `2 / 1152` | `0 / 1152` | `0` |
| `v0_2` | `B_rep_1.15` | `4.6e-5` | `0.010424` | `2,541` | `9` | `4 / 1152` | `0 / 1152` | `0` |
| `v0_2` | `D_ngram_3` | `6.4e-5` | `0.010424` | `2,361` | `11` | `2 / 1152` | `1 / 1152` | `0` |

### Key Conclusions
1. During open-ended `96`-token continuations, `P(EOS)` sits around rank `~2,244–2,682` and is filtered out before sampling by `top_k = 40` and `top_p = 0.9` in over `99.6%` of steps.
2. In the rare Phase 25 natural stop (`v0_2 | D_no_repeat_ngram_3 | hi_reas_1` at step `79`), `P(EOS)` reached `0.00292` (rank `7`) inside the `top_k = 40` candidate set and was validly sampled.
3. Forced-EOS stop tests on both `v0_1` and `v0_2` confirmed `stopped_on_eos = True`, `tokens_generated = 4`, `last_token = 2`, proving `AutoregressiveGenerator` and `ORBITInference` stop immediately when token `2` is sampled.
4. Short-turn stopping on short answers/instructions cannot be solved by decoding heuristics on a raw article-pretrained base LM without distorting generation; solving natural early stopping requires future instruction/conversation fine-tuning (SFT) after pretraining.
