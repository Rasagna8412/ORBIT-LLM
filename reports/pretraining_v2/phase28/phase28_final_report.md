# PHASE 28 FINAL REPORT — Multilingual SFT Dataset Engineering & Pipeline Implementation

**Project**: ORBIT-LLM v0.1 (`13,817,856` params, `vocab_size = 8,000`, `context_length = 256`)  
**Phase Status**: **COMPLETE (Dataset Engineering & Pipeline Ready — SFT Training NOT Started)**  
**Artifact Root**: `C:\orbit_runs\sft_v1\` (`raw/`, `filtered/`, `processed/`)  
**Report Directory**: `C:\orbit_runs\pretraining_v2\reports\phase28\`

---

## 1. Selected Dataset Sources & Licenses

All candidate repositories were audited down to per-subset provenance and licensing ([phase28_dataset_source_audit.md](file:///C:/orbit_runs/pretraining_v2/reports/phase28/phase28_dataset_source_audit.md), [dataset_source_manifest.json](file:///C:/orbit_runs/sft_v1/raw/dataset_source_manifest.json)):

| Dataset & Revision SHA | Subset / Languages | License | Provenance |
| :--- | :--- | :--- | :--- |
| `CohereForAI/aya_dataset` (`f9ea0458...`) | `eng`, `hin`, `tel`, `tam` | `apache-2.0` | 100% Human-annotated (`crowdsourced` + `expert-generated`) |
| `databricks/databricks-dolly-15k` (`bdd27f4d...`) | `en` | `cc-by-sa-3.0` | 100% Human-written employee instructions |
| `OpenAssistant/oasst1` (`fdf72ae0...`) | `en` (`synthetic == False`) | `apache-2.0` | Human multi-turn conversation trees |
| `google-research-datasets/tydiqa` (`da78f23f...`) | `secondary_task`: `english`, `telugu` | `apache-2.0` | 100% Native human Wikipedia QA |
| `ai4bharat/IndicQA` (`d7e91454...`) | `hi`, `te`, `ta` | `cc-by-4.0` | Native human Indic QA (100% dropped later by `<=256` ctx length filter) |
| `google/xquad` (`51adfef1...`) | `en`, `hi` | `cc-by-sa-4.0` | Human professional QA translations |
| `ai4bharat/indic-instruct-data-v0.1` (`82cd1437...`) | **ONLY** `dolly/hi` & `oasst1/hi` (`synthetic == False`, `chrF++ >= 55.0`) | Inherits `cc-by-sa-3.0` / `apache-2.0` | High-`chrF++` `IndicTrans2` translations explicitly flagged `is_translated = True`; excluded `anudesh` (Llama-2-70B), `lm_sys` (GPT/proprietary), `wikihow` (`CC-BY-NC-SA`), `hh-rlhf`, `flan_v2` |
| `aitamilnadu/thirukkural_instruct` (`a8597d20...`) | `ta` (capped at `600` unique couplets) | `apache-2.0` | Aya Open Science Tamil couplet QA |

**Rejected Unverified / Proprietary Sources**: `anudesh`, `lm_sys`, `wikihow`, `dheepakkaran/TamilTech-QA` (`8%` GPT + Latin Tanglish), `10xtechnologieS/telugu_instruction_dataset` (unverified synthetic persona), `VenkataRamanaKurumallajaddangi/telugu-instructions-pure` (OpenAI GPT-3.5/GPT-4 distilled).

---

## 2. Raw Corpus & Deduplication Summary

- **Total Downloaded**: `312,531,082` bytes (`298.05 MB`; temporary HF cache removed cleanly after SHA-256 verification).
- **Raw Extracted**: **`96,163`** records (`en: 28,441`, `hi: 32,003`, `ta: 19,400`, `te: 16,319`).
- **Filtering & Deduplication Outcome** ([filter_audit.json](file:///C:/orbit_runs/sft_v1/filtered/filter_audit.json), [phase28_dataset_quality_report.md](file:///C:/orbit_runs/pretraining_v2/reports/phase28/phase28_dataset_quality_report.md)):
  - Rejected `50,511` records with per-record provenance & reason codes: `exceeds_context_256` (`37,673`), `duplicate_instruction_prompt` (`4,453`), `low_chrf_translation (<55)` (`3,443`), `near_duplicate` (`2,253`), `exact_duplicate` (`1,966`), `english_leak_in_indic` (`491`), low-quality/empty/echo (`176`), language/script mismatch (`32`), corrupted Unicode (`16`), `eval_benchmark_leakage` (`8`).
  - **Retained Clean Unique Pool**: **`45,652`** records (`en: 17,344`, `hi: 11,128`, `ta: 9,491`, `te: 7,689`).

---

## 3. Multilingual Balance & Data Gaps

From the `45,652` clean unique pool, **`24,000`** records (`6,000` per language, `seed=42`, **0 artificially duplicated examples**) were selected and split `5,400 / 300 / 300` per language ([phase28_multilingual_balance_report.md](file:///C:/orbit_runs/pretraining_v2/reports/phase28/phase28_multilingual_balance_report.md)):

| Language | Samples (`A. Sample %`) | Train / Val / Test | Supervised Tokens (`B. Token %`) | Mean Prompt+Resp Len | Mean Assistant Tokens | Multi-Turn Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `en` | `6,000` (`25.00%`) | `5,400 / 300 / 300` | `443,571` (`27.69%`) | `134.34` | `73.93` | `217` |
| `hi` | `6,000` (`25.00%`) | `5,400 / 300 / 300` | `503,833` (`31.46%`) | `141.50` | `83.97` | `207` |
| `te` | `6,000` (`25.00%`) | `5,400 / 300 / 300` | `336,712` (`21.02%`) | `140.96` | `56.12` | `0` |
| `ta` | `6,000` (`25.00%`) | `5,400 / 300 / 300` | `317,521` (`19.82%`) | `95.57` | `52.92` | `0` |
| **Total** | **`24,000` (`100%`)** | **`21,600 / 1,200 / 1,200`** | **`1,601,637` (`100%`)** | `128.09` | `66.73` | `424` |

**Documented Data Gaps**:
1. **`0` multi-turn human examples in Telugu and Tamil** (`en: 217`, `hi: 207`).
2. **Hindi translation dependence (`5,078 / 6,000 = 84.6%` IndicTrans2 high-`chrF++`)** due to `aya_dataset` containing only `754` unique clean Hindi rows.
3. **Token-share variation (`19.82% TA`, `21.02% TE` vs `27.69% EN`, `31.46% HI`)** driven by shorter extractive TyDiQA/Aya Indic answers without synthetic duplication.

---

## 4. Conversation Format Selection

Four formats were evaluated empirically on `165` SFT records + `16` read-only `v0.2 best` generation probes ([phase28_conversation_format_comparison.md](file:///C:/orbit_runs/pretraining_v2/reports/phase28/phase28_conversation_format_comparison.md)):
- **`B_compact_role` SELECTED**: `<|bos|>U: {user_message}\nA: {assistant_response}<|eos|>` (multi-turn separated by `\n`, `<|eos|>` after every assistant turn).
- Cuts framing overhead by **50%** (`9.55` avg tokens vs `19.09` for Markdown `### User:`), yields highest supervised target density (`45.52%` vs `41.86%`), prevents `A_markdown_role`'s `0.00%` HI / `17.21%` TE script collapse (`93.98%` Indic retention vs `22.41%`), avoids `D_symbolic_neutral` XML noise (`</> <<>>`), and enforces `parse_special_tokens=False` security.

---

## 5. Data Splits & Leakage Audit

All splits in `C:\orbit_runs\sft_v1\processed\` were grouped by `conversation_group_id` (`seed=42`, `90% / 5% / 5%`):
- **`train.jsonl`**: `21,600` (`sha256 = deda7fbfebdd599fafa67d2b1d34914fa452188ae7c4aa54000f189bcea42c01`)
- **`val.jsonl`**: `1,200` (`sha256 = 6a3699764e87a484de61bb12847932d8d288857418f71f80e005048a177e0e71`)
- **`test.jsonl`**: `1,200` (`sha256 = ecbe0f1941ca41707f4cb5b4621ee04d57ce9a8a9808b1aa806d50e7afa24735`)
- **Zero leakage (`0` violations)** across `train/val/test` conversations, `conversation_group_id`, near-duplicate fingerprints, all `48 + 80` Phase 24–27 evaluation prompts, and all `68,385` pretraining documents.

---

## 6. SFT Pipeline Implementation & Configuration

Implemented `orbit/training/sft_dataset.py`, `orbit/training/__init__.py`, `configs/sft_config.json`, `scripts/sft.py`, and `tests/test_sft.py`.
- Assistant-only `ignore_index=-100` loss masking (BOS, headers, user turns, turn separators, padding excluded; assistant tokens + per-turn `<|eos|>` supervised).
- Unpacked padding-safe collation via `(inputs, targets, attention_mask)` with dynamic batch padding.
- Valid-supervised-token weighted accumulation via `ORBITTrainer` (`batch_size=8`, `grad_accum=4`, `lr=3e-5 -> 3e-6`, `warmup_steps=150`, `epochs=3`, `max_steps=2025`, `amp_dtype=bfloat16`, `pin_memory=false`).

---

## 7. Verification, Tests & Hardware Validation

- **`scripts/sft.py --config configs/sft_config.json --preflight-only`**: `preflight_ok` (`21,600` train / `1,200` val, `1,438,339` / `80,716` supervised tokens, `21,985` / `1,220` EOS targets).
- **`pytest tests/ -v`**: **`98 passed, 1 warning in 30.96s`** (`12` new SFT tests + `86` existing tests; `0` failures/skips).
- **`scripts/run_smoke_test.py`**: **`ALL 10 SMOKE CHECKS PASSED`**.
- **Non-Training Hardware Validation** ([phase28_hardware_validation.md](file:///C:/orbit_runs/pretraining_v2/reports/phase28/phase28_hardware_validation.md)):
  - Peak CUDA VRAM (fwd+bwd, `bs=8`, `bf16` AMP): **`754.29 MB`** allocated (`~859.72 MB` estimated total with AdamW states -> `5,283.78 MB` headroom on RTX 3050 6GB).
  - Median `grad_accum=4` step time: **`234.53 ms`**; full validation (`1,200` ex): **`4.707 s`**; estimated 3 epochs (`2,025` steps): **`~8.70 minutes`**.
  - Host RSS `518.29 -> 876.42 MB` after datasets (`+358.13 MB`); batch collate `0.271 ms`; `56.36%` non-pad fraction.

---

## 8. Protected Artifact Integrity Verification

All baseline assets verified bit-for-bit untouched via SHA-256:
- `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt`: `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b`
- `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt`: `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`
- `C:\orbit_runs\pretraining_v2\orbit_pretraining_latest.pt`: `d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07`
- `configs/model_config.json`: `26bf0dcf4aca32d3e3178bc907f52abadac91f14d656f38e45ada7eb5d44f13a`
- `configs/generation_config.json`: `a477569696f68a4b93742cb80cba82e71e3a18c0a7736202ed1544652ad0ae85`
- `checkpoints/tokenizer_production_v1/vocab.json`: `eeb55e4ee004149b72da43fbc5a1143f6a5b19e7e5d4ea2cac7bcaeb300e1318`
- `checkpoints/tokenizer_production_v1/merges.txt`: `018e5c4fc22db02fafca2da39dc20475ac8fa2af446e0d94451607effe3ca1fe`
- `C:\orbit_runs\pretraining_v2\reports\phase27\sft_eval_benchmark.json`: `9fc5638925163b31e743db3db929b1c87baa5be82caa63bd95dacb013f3de262`
- `C:\orbit_runs\sft_v1\` contains ONLY `raw/`, `filtered/`, `processed/` (**no training checkpoints or logs created**).

---

## 9. Readiness Verdict & Remaining Limitations

- **Verdict**: **READY FOR PHASE 29 SUPERVISED FINE-TUNING** (awaiting explicit user approval; no training executed in Phase 28).
- **Limitations**: (1) `0` multi-turn TE/TA dialogues in current human open sources; (2) `84.6%` translated Hindi proportion (`IndicTrans2 chrF++ >= 55`); (3) `256`-token context excluded `37,673` long records (including `IndicQA`); (4) model capacity remains `13.82M` params with `8K` vocab, constraining world knowledge and arithmetic ceilings.
