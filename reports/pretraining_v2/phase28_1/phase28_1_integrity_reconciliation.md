# Phase 28.1 — Final Integrity & Readiness Reconciliation Audit

**Audit Date**: `2026-12-28`  
**Audit Scope**: Strictly **READ-ONLY / NON-TRAINING** audit of Phase 28 raw data, processed corpus (`C:\orbit_runs\sft_v1\`), Hindi & Telugu/Tamil provenance, SFT masking & trainer implementation, hardware validation distinction, and protected checkpoint/tokenizer/benchmark integrity.  
**Artifacts Saved Under `C:\orbit_runs\pretraining_v2\reports\phase28_1\`**:
- [raw_count_reconciliation.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/raw_count_reconciliation.json)
- [processed_dataset_integrity.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/processed_dataset_integrity.json)
- [language_provenance_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/language_provenance_audit.json)
- [sft_masking_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/sft_masking_audit.json)
- [protected_asset_hashes.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/protected_asset_hashes.json)

---

## 1. Raw Record-Count Reconciliation (`96,163` Verified, `0` Missing Records)

**Finding**: No `5,000` records are missing from disk, from `dataset_source_manifest.json`, or from Phase 28 reports. Independent JSONL line-by-line parsing across all `16` files under `C:\orbit_runs\sft_v1\raw\` reconciles to **`96,163`** records total, matching both `dataset_source_manifest.json` (`96,163`) and `filter_audit.json` (`45,652` retained `+ 50,511` rejected `= 96,163`, **`0` delta across every source**):

| Language | Sources & Raw File JSONL Line Counts | Verified Total | Prompt-Cited Figure | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`en`** | `aya_en` (`4,194`) + `dolly_en` (`15,011`) + `oasst1_en` (`3,910`) + `tydiqa_en` (`4,136`) + `xquad_en` (`1,190`) | **`28,441`** | `28,441` | `0` |
| **`hi`** | `aya_hi` (`1,153`) + `indicqa_hi` (`1,052`) + `xquad_hi` (`1,190`) + `dolly_hi` (`15,011`) + `oasst1_hi` (`13,597`) | **`32,003`** | `27,003` | **`+5,000`** |
| **`te`** | `aya_te` (`8,689`) + `tydiqa_te` (`6,232`) + `indicqa_te` (`1,398`) | **`16,319`** | `16,319` | `0` |
| **`ta`** | `aya_ta` (`14,133`) + `indicqa_ta` (`1,277`) + `thirukkural_ta` (`3,990`) | **`19,400`** | `19,400` | `0` |
| **Total** | **`16` JSONL files (`0` JSON parse errors, `16/16` byte & SHA-256 matches)** | **`96,163`** | `91,163` | **`+5,000`** |

Repository/report search confirmed `0` stale occurrences of `"27003"`, `"27,003"`, `"91163"`, or `"91,163"` in Phase 28 reports or manifests; actual raw Hindi equals **`32,003`**, not `27,003`.

---

## 2. Processed Corpus Integrity (`24,000` Examples)

Independent verification across `C:\orbit_runs\sft_v1\processed\{train,val,test}.jsonl` ([processed_dataset_integrity.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/processed_dataset_integrity.json)):
- **Split Counts, Hashes & Language Symmetry**:
  - `train.jsonl`: `21,600` records (`5,400`/lang), `28,328,983` bytes, `sha256 = deda7fbfebdd599fafa67d2b1d34914fa452188ae7c4aa54000f189bcea42c01`, `1,438,339` supervised tokens, `21,985` EOS targets.
  - `val.jsonl`: `1,200` records (`300`/lang), `1,571,281` bytes, `sha256 = 6a3699764e87a484de61bb12847932d8d288857418f71f80e005048a177e0e71`, `80,716` supervised tokens, `1,220` EOS targets.
  - `test.jsonl`: `1,200` records (`300`/lang), `1,602,361` bytes, `sha256 = ecbe0f1941ca41707f4cb5b4621ee04d57ce9a8a9808b1aa806d50e7afa24735`, `82,582` supervised tokens, `1,221` EOS targets.
  - **Total Supervised Assistant+EOS Tokens Verified**: **`1,601,637`** (`en`: `443,571` / `27.69%`; `hi`: `503,833` / `31.46%`; `te`: `336,712` / `21.02%`; `ta`: `317,521` / `19.82%`), `0` missing provenance records, `0` context-unfit records.
- **Uniqueness & Cross-Split Near-Duplicate Audit**:
  - **`24,000 / 24,000` unique record IDs**, **`24,000 / 24,000` unique normalized full conversations**, **`24,000 / 24,000` unique normalized first-turn prompts** (`0` exact duplicates across splits), and **`0` `conversation_group_id` overlaps**.
  - **Documented Limitation Found**: While `sft_dataset_manifest.json` reported `0` heuristic fingerprint overlap between `train` & `val`, an independent LSH SimHash (`Hamming <= 4`) + 5-gram Jaccard (`>= 0.85`) audit detected **`39` cross-split near-duplicate / shared-passage pairs** (`17` `train`-vs-`val` = `1.42%` of val; `21` `train`-vs-`test` = `1.75%` of test; `1` `val`-vs-`test`) plus `207` within-split pairs. Root causes: (a) XQuAD rows sharing a Wikipedia paragraph received per-question IDs (`xquad_ctx_<qid>`) rather than a shared paragraph hash, (b) Aya re-annotations added short prefixes (`"வினா:"`, `"Continue the paragraph:"`) that shifted the 3-min-shingle filter key, and (c) `tydiqa_te` shared passages with `aya_dataset_te`. The locked Phase 27 `48`-prompt `sft_eval_benchmark.json` remains `0`-overlap isolated.

---

## 3. Hindi Translation Dependence Audit

Confirmed from [language_provenance_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/language_provenance_audit.json) (`6,000` Hindi examples total):
- **Native / Human Hindi (`922` / `15.37%`)**: `aya_dataset_hi` (`754`, `apache-2.0`, `is_translated=false`, `is_human_written=true`) + `xquad_hi` (`168`, `cc-by-sa-4.0`, `is_translated=false`, `is_human_written=true`).
- **IndicTrans2 Translated Hindi (`5,078` / `84.63%`)**: `indic_instruct_dolly_hi` (`3,591`, inherits `cc-by-sa-3.0`) + `indic_instruct_oasst1_hi` (`1,487`, inherits `apache-2.0`, `207` multi-turn).
- **`chrF++` Verification**: All `5,078` translated records retain `is_translated=true`, `is_human_written=false`, and explicit `chrf_pp` (`0` missing, `0` below `55.0`; `min = 55.02`, `median = 85.22`, `max = 100.0`). Inspection of `6` representative translated records confirms fluent Devanagari Hindi alongside English named entities/transliterations (e.g., `"साल्ट लेक सिटी"`, `"नोडेज"` / Node.js).

---

## 4. Telugu & Tamil Limitations Audit

- **Zero Multi-Turn Dialogues Confirmed**: `te = 0` multi-turn records, `ta = 0` multi-turn records (`en = 217`, `hi = 207`). All `6,000` TE and `6,000` TA examples are strictly 1-turn `(user, assistant)`.
- **Composition Breakdown**:
  - **Telugu (`6,000`)**: `4,284` (`71.40%`) `aya_dataset_te` instruction-response vs `1,716` (`28.60%`) `tydiqa_te` extractive QA.
  - **Tamil (`6,000`)**: `5,400` (`90.00%`) `aya_dataset_ta` + `600` (`10.00%`) `thirukkural_instruct_ta` = **`6,000` (`100.00%`) instruction-response** and `0` (`0.00%`) extractive QA.

---

## 5. SFT Implementation & Masking Audit (No Training Executed)

Direct inspection of `orbit/training/sft_dataset.py`, `orbit/training/trainer.py`, `orbit/training/loss.py`, `orbit/model/attention.py`, `orbit/training/checkpoint.py`, and `scripts/sft.py` plus tensor verification ([sft_masking_audit.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/sft_masking_audit.json)):
1. **Prompt Tokens (`-100`)**: `encode_sft_turns` assigns `loss_mask=0` on `<|bos|>`, `U: `, user prompt, `\n`, and `\nA: `, shifting `target_ids` so `"A: "` aligns to `assistant_token[0]`. Verified `0` leaked prompt labels across EN/HI/TE/TA.
2. **Padding Tokens (`-100`) & Attention Masks**: `collate_sft_batch` sets `inputs=pad_token_id (0)`, `targets=-100`, `attention_mask=False`. `CausalSelfAttention` masks padded keys via `~key_keep | eye`, yielding **`0.0` max valid-logit diff** and **`0.0` loss diff** when padded inputs are arbitrarily perturbed (`7999`).
3. **Assistant & EOS Supervision**: All assistant content tokens and trailing `<|eos|>` (`2`) receive `loss_mask=1`; multi-turn dialogues mask Turn 2 user headers while supervising both Turn 1 and Turn 2 assistant responses + both `<|eos|>` tokens (`eos_targets == kept_turns`).
4. **Truncation Safety**: `drop_trailing_turns` only accepts full pairs fitting `<= 257` shifted tokens; `truncate_tail` trims within Turn 1 response budget while preserving final `<|eos|>` and rejecting prompts longer than `context_length - 1` (`fits=False`).
5. **Loss Normalization**: `ORBITModel.forward` computes `F.cross_entropy(..., ignore_index=-100)` matching manual supervised-only tensor indexing (`diff = 4.77e-7`); `ORBITTrainer` scales accumulation microbatches strictly by `valid_count / total_valid_tokens`.
6. **Checkpoint Save/Resume (Audited Without Training Run)**: `save_checkpoint` writes atomically (`.tmp` -> `os.replace`) with full `optimizer_state_dict`, `scheduler_state_dict`, `epoch_step`, best/patience metadata, and `source_checkpoint` provenance; `scripts/sft.py` aligns `ResumableSeededSampler(start_epoch, skip_samples=epoch_step*bs*grad_accum)` on `--resume`. Read-only `verify_checkpoint_integrity` confirmed `v0.2 best` compatibility (`step=22314`, `epoch=2`). *(Minor edge caveat: `scripts/sft.py` should continue using explicit `max_steps=2025` so scheduler horizon stays fixed across resumes.)*

---

## 6. Hardware Readiness Reassessment

Review of `scratch/phase28_hw_validation.py` and [hardware_validation.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28/hardware_validation.json) highlights the following strict distinction:
- **Measured Forward/Backward CUDA Memory (`bf16` AMP, `bs=8`, `grad_accum=4`)**: **`754.29 MB` allocated** (`982.00 MB` reserved; model-only `61.49 MB`).
- **Estimated Optimizer-State Memory (Analytical Only)**: **`+105.42 MB`** (`8 bytes * 13,817,856` params for AdamW FP32 `m + v`; AdamW was NOT instantiated or stepped).
- **Estimated Complete Training Memory**: **`~859.72 MB` allocated** (`~5,283.78 MB` below `6,143.5 MB` total; reserved allocator footprint expected near `~1.0–1.2 GB`).
- **Actual Measured Complete Training-Step Memory (with live `optimizer.step()` & persistent AdamW states)**: **CURRENTLY UNAVAILABLE** (`optimizer_step_executed = False` in Phase 28). Likewise, `234.53 ms` median step latency excludes `optimizer.step()`, `scheduler.step()`, and checkpoint I/O; host available RAM dropped from `4.39 GB` to `3.09 GB` during validation, warranting `pin_memory=false`, `num_workers=0`, and minimal background memory pressure during Phase 29.

---

## 7. Protected Asset & Report Verification

All protected checkpoints, configurations, tokenizer files, locked Phase 27 evaluation benchmark (`sft_eval_benchmark.json`), and Phase 23–28 reports (`3 + 4 + 4 + 6 + 4 + 9 = 30` files) remain intact ([protected_asset_hashes.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28_1/protected_asset_hashes.json)). `C:\orbit_runs\sft_v1\` contains strictly `filtered`, `processed`, and `raw` (**no SFT checkpoints or training logs exist**):
- `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt`: `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b`
- `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`: `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`
- `C:\orbit_runs\pretraining_v2\orbit_pretraining_latest.pt`: `d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07`
- `configs/model_config.json`: `26bf0dcf4aca32d3e3178bc907f52abadac91f14d656f38e45ada7eb5d44f13a`
- `checkpoints/tokenizer_production_v1/vocab.json`: `eeb55e4ee004149b72da43fbc5a1143f6a5b19e7e5d4ea2cac7bcaeb300e1318`
- `checkpoints/tokenizer_production_v1/merges.txt`: `018e5c4fc22db02fafca2da39dc20475ac8fa2af446e0d94451607effe3ca1fe`
- `C:\orbit_runs\pretraining_v2\reports\phase27\sft_eval_benchmark.json`: `9fc5638925163b31e743db3db929b1c87baa5be82caa63bd95dacb013f3de262`

---

## 8. Final Audit Verdict

**`CONDITIONAL PASS — Specific documented limitations remain.`**

Phase 28 SFT implementation, tokenization/loss masking, raw counts (`96,163`), and protected asset integrity are verified sound with zero critical defects, permitting controlled Phase 29 SFT once explicitly authorized, subject to the following documented limitations:
1. **`39` cross-split LSH SimHash/5-gram-Jaccard `>= 0.85` pairs** (`17` `train`-vs-`val` / `1.42%`, `21` `train`-vs-`test` / `1.75%`, `1` `val`-vs-`test`) from shared XQuAD paragraphs, minor Aya prefix variations, and `tydiqa_te`/`aya_te` passage overlap (`train` vs locked `sft_eval_benchmark.json` remains `0`-overlap isolated).
2. **`84.63%` translated Hindi content** (`IndicTrans2`, `chrF++ >= 55.0`) and **`0` multi-turn human dialogues in Telugu and Tamil** (`71.4%` instruction / `28.6%` extractive QA in Telugu).
3. **Full optimizer-step CUDA memory (`+105.42 MB` estimated AdamW states) is analytically projected rather than empirically measured**, and available host RAM during validation dipped to `3.09 GB`, requiring monitoring during actual training startup.
