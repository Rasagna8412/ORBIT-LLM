# Phase 26 — Multilingual Generation Evaluation & Configuration Selection Report

## 1. Evaluation Setup & Methodology

- **Checkpoints Evaluated**:
  - **Baseline (`v0_1`)**: `C:\orbit_runs\pretraining_v1\orbit_pretraining_latest.pt` — `13,817,856` params, step `11,157` (epoch `0`), vocab `8,000`.
  - **Stage-2 Best (`v0_2`)**: `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` — `13,817,856` params, step `22,314` (epoch `2`), vocab `8,000`.
- **Prompt Suite**: `80` controlled prompts (`20` English, `20` Hindi, `20` Telugu, `20` Tamil; `16` per category across `general_knowledge`, `simple_explanation`, `short_description`, `basic_reasoning`, and `passage_continuation`).
  - **Leakage Screening**: Scanned all `68,385` documents across `data/training/*.jsonl` and `data/validation/*.jsonl` — confirmed `0` exact normalized substring matches and `0` six-word contiguous span overlaps.
- **Decoding Configurations Evaluated** (shared `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `seed=42`, `max_tokens=96`, `stop_on_eos=True`, `penalize_prompt_tokens=False` on `cuda`):
  - **A (`A_balanced_baseline`)**: `repetition_penalty=1.0`, `no_repeat_ngram_size=0`
  - **B (`B_rep_pen_1.15`)**: `repetition_penalty=1.15`, `no_repeat_ngram_size=0`
  - **C (`C_rep_pen_1.20`)**: `repetition_penalty=1.20`, `no_repeat_ngram_size=0`
  - **D (`D_no_repeat_ngram_3`)**: `repetition_penalty=1.0`, `no_repeat_ngram_size=3`
  - **E (`E_rep_1.15_ngram_3`)**: `repetition_penalty=1.15`, `no_repeat_ngram_size=3`
- **Total Runs**: `800` (`80 prompts × 5 configs × 2 models`), completed in `1,593.98` seconds (`~26.6 min`).
- **Metric Rigor**: Token-level `Distinct-1/2/3`, repeated unigram/bigram/trigram rates (`1 - Distinct-n`), `max_repeated_seq_len` (longest non-overlapping repeated token sequence), and loop flags (`repetitive_loop`: `max_repeated_seq_len >= 6` or `contiguous_loop`: consecutive back-to-back repeat `>= 4` tokens; `multiline_loop`: identical stripped lines `>= 10` chars appearing `>= 2` times) were computed directly on raw `generated_ids` (excluding terminal EOS) and averaged without pre-rounding.
- **Artifact Integrity**: Pre/post SHA-256 verification across `57` protected files (checkpoints, 8K tokenizer, configs, datasets, Phase 23–25 reports) recorded `0` mismatches.

---

## 2. Overall Results by Checkpoint & Configuration (`n = 80` per cell)

| Model | Config | `D1` / `D2` / `D3` | Rep `(1g / 2g / 3g)` | Repetitive Loop % (`contig %`) | Max Rep Len (`Mean / Max`) | EOS Stops (`Mean Len`) | Empty / Special Leak | `\ufffd` `(Int / Trail)` | Script % (`>=95%` Runs) | Lang Consistent % | Latency (`tok/s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A_balanced_baseline` | `0.5052 / 0.6626 / 0.7475` | `0.4948 / 0.3374 / 0.2525` | `80.00%` (`40.00%`) | `9.93 / 44` | `0` (`96.00`) | `0 / 0` | `0 / 1` | `100.00%` (`100%`) | `100.00%` (`0` mix) | `2.0858s` (`46.41`) |
| `v0_1` | `B_rep_pen_1.15` | `0.7986 / 0.9371 / 0.9722` | `0.2014 / 0.0629 / 0.0278` | `8.75%` (`0.00%`) | `3.45 / 10` | `0` (`96.00`) | `0 / 0` | `0 / 1` | `99.93%` (`100%`) | `97.50%` (`2` mix) | `1.6477s` (`60.04`) |
| `v0_1` | `C_rep_pen_1.20` | `0.8582 / 0.9676 / 0.9868` | `0.1418 / 0.0324 / 0.0132` | `6.25%` (`0.00%`) | `2.59 / 8` | `0` (`96.00`) | `0 / 0` | `0 / 2` | `100.00%` (`100%`) | `100.00%` (`0` mix) | `1.5085s` (`64.26`) |
| `v0_1` | `D_no_repeat_ngram_3` | `0.6323 / 0.8713 / 1.0000` | `0.3677 / 0.1287 / 0.0000` | `0.00%` (`0.00%`) | `2.00 / 2` | `0` (`96.00`) | `0 / 0` | `1 / 0` | `100.00%` (`100%`) | `100.00%` (`0` mix) | `1.8715s` (`51.47`) |
| `v0_1` | `E_rep_1.15_ngram_3` | `0.8206 / 0.9643 / 1.0000` | `0.1794 / 0.0357 / 0.0000` | `0.00%` (`0.00%`) | `1.96 / 2` | `0` (`96.00`) | `0 / 0` | `0 / 0` | `99.96%` (`100%`) | `98.75%` (`1` mix) | `1.9294s` (`49.91`) |
| `v0_2` | `A_balanced_baseline` | `0.5204 / 0.6758 / 0.7570` | `0.4796 / 0.3242 / 0.2430` | `80.00%` (`37.50%`) | `9.54 / 47` | `0` (`96.00`) | `0 / 0` | `0 / 0` | `100.00%` (`100%`) | `100.00%` (`0` mix) | `1.8484s` (`52.13`) |
| `v0_2` | `B_rep_pen_1.15` | `0.7814 / 0.9264 / 0.9650` | `0.2186 / 0.0736 / 0.0350` | `18.75%` (`1.25%`) | `3.76 / 8` | `0` (`96.00`) | `0 / 0` | `1 / 0` | `99.94%` (`100%`) | `97.50%` (`2` mix) | `2.1288s` (`45.71`) |
| `v0_2` | `C_rep_pen_1.20` | `0.8376 / 0.9567 / 0.9818` | `0.1624 / 0.0433 / 0.0182` | `10.00%` (`0.00%`) | `3.00 / 9` | `0` (`96.00`) | `0 / 0` | `0 / 0` | `100.00%` (`100%`) | `100.00%` (`0` mix) | `2.2766s` (`42.49`) |
| `v0_2` | `D_no_repeat_ngram_3` | `0.6522 / 0.8795 / 1.0000` | `0.3478 / 0.1205 / 0.0000` | `0.00%` (`0.00%`) | `2.00 / 2` | `2` (`95.49`) | `0 / 0` | `1 / 0` | `99.98%` (`100%`) | `98.75%` (`1` mix) | `2.1962s` (`43.96`) |
| `v0_2` | `E_rep_1.15_ngram_3` | `0.8104 / 0.9608 / 1.0000` | `0.1896 / 0.0392 / 0.0000` | `0.00%` (`0.00%`) | `1.95 / 2` | `0` (`96.00`) | `0 / 0` | `1 / 1` | `99.97%` (`100%`) | `98.75%` (`1` mix) | `2.3324s` (`41.70`) |

**Safety & Format Cleanliness**:
- `empty_output_count = 0 / 800` (`0.00%`).
- `special_token_leakage_count = 0 / 800` (`0.00%`).
- `script_consistent_95_pct = 100.00%` across all `800` runs (`0` cross-Indic script contaminations; the `8` `language_mixing` flags across `800` runs were single `2–7` letter parenthetical Latin acronyms/glossary tags typical of encyclopedic text such as `(GP)`, `(RETS)`, `(NET)`, `(Agenta)`, `(Blacker)`).
- `EOS termination`: `2 / 800` (`0.25%` overall), both in `v0_2 | D_no_repeat_ngram_3`: `hi_reas_1` (`79` tokens) and `ta_cont_4` (`72` tokens).
- `Replacement characters (\ufffd)`: `5` trailing `\ufffd` occurrences (multi-byte UTF-8 truncated at the `96`-token limit in Telugu runs) and `4` interior `\ufffd` occurrences (`0.50%`), all occurring on a single Hindi prompt (`hi_exp_4` around Devanagari nukta characters `'ड़'`/`'क़'` under penalized/blocked configs `B`, `D`, `E`, never under `A`).

---

## 3. Language-Wise Breakdown (`n = 20` per checkpoint × config × language)

### Aggregate Across Configs (`n = 100` per model × language)
| Model | Language | `D1 / D2 / D3` | Repetitive Loop % | Contiguous Loop % | EOS Stops | Mean Len | Target Script % | Lang Consistent % | Latency (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `en` | `0.6384 / 0.8551 / 0.9351` | `23.00%` | `7.00%` | `0` | `96.00` | `100.00%` | `100.00%` | `1.8352s` (`53.61`) |
| `v0_1` | `hi` | `0.7326 / 0.8897 / 0.9552` | `19.00%` | `4.00%` | `0` | `96.00` | `100.00%` | `100.00%` | `1.8133s` (`54.19`) |
| `v0_1` | `te` | `0.7792 / 0.9137 / 0.9614` | `15.00%` | `9.00%` | `0` | `96.00` | `100.00%` | `100.00%` | `1.7889s` (`54.82`) |
| `v0_1` | `ta` | `0.7417 / 0.8640 / 0.9135` | `19.00%` | `12.00%` | `0` | `96.00` | `99.91%` | `97.00%` | `1.7969s` (`55.06`) |
| `v0_2` | `en` | `0.6450 / 0.8595 / 0.9352` | `20.00%` | `7.00%` | `0` | `96.00` | `100.00%` | `100.00%` | `2.1349s` (`45.63`) |
| `v0_2` | `hi` | `0.7159 / 0.8737 / 0.9401` | `23.00%` | `6.00%` | `1` | `95.83` | `99.98%` | `99.00%` | `2.1566s` (`45.24`) |
| `v0_2` | `te` | `0.7699 / 0.9066 / 0.9528` | `19.00%` | `11.00%` | `0` | `96.00` | `100.00%` | `100.00%` | `2.1663s` (`45.04`) |
| `v0_2` | `ta` | `0.7509 / 0.8795 / 0.9350` | `25.00%` | `7.00%` | `1` | `95.76` | `99.93%` | `97.00%` | `2.1681s` (`44.87`) |

### Per-Language × Config Comparison (`v0_2` Highlighted; Full Breakdown in `phase26_metrics.json`)

#### English (`en`)
| Model | Config | `D1 / D2 / D3` | Rep `(1g / 2g / 3g)` | Loop % (`Count`) | Contig | Script % / Lang % | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A` | `0.4620 / 0.6479 / 0.7521` | `0.5380 / 0.3521 / 0.2479` | `75.00%` (`15`) | `7` | `100%` / `100%` | `44.66` |
| `v0_1` | `B` | `0.6839 / 0.8968 / 0.9527` | `0.3161 / 0.1032 / 0.0473` | `20.00%` (`4`) | `0` | `100%` / `100%` | `57.04` |
| `v0_1` | `C` | `0.7453 / 0.9337 / 0.9707` | `0.2547 / 0.0663 / 0.0293` | `20.00%` (`4`) | `0` | `100%` / `100%` | `65.36` |
| `v0_1` | `D` | `0.5776 / 0.8495 / 1.0000` | `0.4224 / 0.1505 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `51.46` |
| `v0_1` | `E` | `0.7234 / 0.9474 / 1.0000` | `0.2766 / 0.0526 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `49.54` |
| `v0_2` | `A` | `0.4828 / 0.6653 / 0.7537` | `0.5172 / 0.3347 / 0.2463` | `65.00%` (`13`) | `6` | `100%` / `100%` | `52.10` |
| `v0_2` | `B` | `0.6844 / 0.8932 / 0.9505` | `0.3156 / 0.1068 / 0.0495` | `30.00%` (`6`) | `1` | `100%` / `100%` | `47.06` |
| `v0_2` | `C` | `0.7323 / 0.9263 / 0.9718` | `0.2677 / 0.0737 / 0.0282` | `5.00%` (`1`) | `0` | `100%` / `100%` | `43.27` |
| `v0_2` | `D` | `0.6068 / 0.8695 / 1.0000` | `0.3932 / 0.1305 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `44.12` |
| `v0_2` | `E` | `0.7188 / 0.9432 / 1.0000` | `0.2812 / 0.0568 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `41.61` |

#### Hindi (`hi`)
| Model | Config | `D1 / D2 / D3` | Rep `(1g / 2g / 3g)` | Loop % (`Count`) | Contig | Script % / Lang % | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A` | `0.5453 / 0.7200 / 0.8160` | `0.4547 / 0.2800 / 0.1840` | `85.00%` (`17`) | `4` | `100%` / `100%` | `48.39` |
| `v0_1` | `B` | `0.7990 / 0.9305 / 0.9707` | `0.2010 / 0.0695 / 0.0293` | `10.00%` (`2`) | `0` | `100%` / `100%` | `56.92` |
| `v0_1` | `C` | `0.8641 / 0.9689 / 0.9894` | `0.1359 / 0.0311 / 0.0106` | `0.00%` (`0`) | `0` | `100%` / `100%` | `64.49` |
| `v0_1` | `D` | `0.6359 / 0.8753 / 1.0000` | `0.3641 / 0.1247 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `51.07` |
| `v0_1` | `E` | `0.8187 / 0.9537 / 1.0000` | `0.1812 / 0.0463 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `50.06` |
| `v0_2` | `A` | `0.5167 / 0.6800 / 0.7665` | `0.4833 / 0.3200 / 0.2335` | `80.00%` (`16`) | `6` | `100%` / `100%` | `52.78` |
| `v0_2` | `B` | `0.7656 / 0.9105 / 0.9569` | `0.2344 / 0.0895 / 0.0431` | `15.00%` (`3`) | `0` | `100%` / `100%` | `44.69` |
| `v0_2` | `C` | `0.8396 / 0.9495 / 0.9771` | `0.1604 / 0.0505 / 0.0229` | `20.00%` (`4`) | `0` | `100%` / `100%` | `42.16` |
| `v0_2` | `D` | `0.6494 / 0.8771 / 1.0000` | `0.3506 / 0.1229 / 0.0000` | `0.00%` (`0`) | `0` | `99.92%` / `95%` | `44.70` |
| `v0_2` | `E` | `0.8083 / 0.9516 / 1.0000` | `0.1917 / 0.0484 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `41.89` |

#### Telugu (`te`)
| Model | Config | `D1 / D2 / D3` | Rep `(1g / 2g / 3g)` | Loop % (`Count`) | Contig | Script % / Lang % | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A` | `0.5802 / 0.7458 / 0.8234` | `0.4198 / 0.2542 / 0.1766` | `75.00%` (`15`) | `9` | `100%` / `100%` | `47.71` |
| `v0_1` | `B` | `0.8609 / 0.9668 / 0.9856` | `0.1391 / 0.0332 / 0.0144` | `0.00%` (`0`) | `0` | `100%` / `100%` | `58.14` |
| `v0_1` | `C` | `0.9182 / 0.9916 / 0.9979` | `0.0818 / 0.0084 / 0.0021` | `0.00%` (`0`) | `0` | `100%` / `100%` | `65.93` |
| `v0_1` | `D` | `0.6604 / 0.8805 / 1.0000` | `0.3396 / 0.1195 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `51.99` |
| `v0_1` | `E` | `0.8760 / 0.9837 / 1.0000` | `0.1240 / 0.0163 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `50.31` |
| `v0_2` | `A` | `0.5646 / 0.7121 / 0.7878` | `0.4354 / 0.2879 / 0.2122` | `85.00%` (`17`) | `11` | `100%` / `100%` | `52.13` |
| `v0_2` | `B` | `0.8479 / 0.9637 / 0.9840` | `0.1521 / 0.0363 / 0.0160` | `5.00%` (`1`) | `0` | `100%` / `100%` | `45.05` |
| `v0_2` | `C` | `0.8927 / 0.9811 / 0.9920` | `0.1073 / 0.0189 / 0.0080` | `5.00%` (`1`) | `0` | `100%` / `100%` | `40.58` |
| `v0_2` | `D` | `0.6802 / 0.8974 / 1.0000` | `0.3198 / 0.1026 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `44.92` |
| `v0_2` | `E` | `0.8641 / 0.9789 / 1.0000` | `0.1359 / 0.0211 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `42.53` |

#### Tamil (`ta`)
| Model | Config | `D1 / D2 / D3` | Rep `(1g / 2g / 3g)` | Loop % (`Count`) | Contig | Script % / Lang % | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_1` | `A` | `0.4333 / 0.5368 / 0.5984` | `0.5667 / 0.4632 / 0.4016` | `85.00%` (`17`) | `12` | `100%` / `100%` | `44.87` |
| `v0_1` | `B` | `0.8505 / 0.9542 / 0.9798` | `0.1495 / 0.0458 / 0.0202` | `5.00%` (`1`) | `0` | `99.74%` / `90%` | `68.08` |
| `v0_1` | `C` | `0.9052 / 0.9763 / 0.9894` | `0.0948 / 0.0237 / 0.0106` | `5.00%` (`1`) | `0` | `100%` / `100%` | `61.24` |
| `v0_1` | `D` | `0.6552 / 0.8800 / 1.0000` | `0.3448 / 0.1200 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `51.37` |
| `v0_1` | `E` | `0.8641 / 0.9726 / 1.0000` | `0.1359 / 0.0274 / 0.0000` | `0.00%` (`0`) | `0` | `99.83%` / `95%` | `49.75` |
| `v0_2` | `A` | `0.5177 / 0.6458 / 0.7202` | `0.4823 / 0.3542 / 0.2798` | `90.00%` (`18`) | `7` | `100%` / `100%` | `51.50` |
| `v0_2` | `B` | `0.8276 / 0.9384 / 0.9686` | `0.1724 / 0.0616 / 0.0314` | `25.00%` (`5`) | `0` | `99.74%` / `90%` | `46.06` |
| `v0_2` | `C` | `0.8859 / 0.9700 / 0.9862` | `0.1141 / 0.0300 / 0.0138` | `10.00%` (`2`) | `0` | `100%` / `100%` | `43.95` |
| `v0_2` | `D` | `0.6726 / 0.8739 / 1.0000` | `0.3274 / 0.1261 / 0.0000` | `0.00%` (`0`) | `0` | `100%` / `100%` | `42.08` |
| `v0_2` | `E` | `0.8505 / 0.9695 / 1.0000` | `0.1495 / 0.0305 / 0.0000` | `0.00%` (`0`) | `0` | `99.90%` / `95%` | `40.76` |

---

## 4. Qualitative Evaluation & Representative Samples

Inspecting `200+` full outputs across all four languages yields clear findings that quantitative `Distinct-n` scores alone miss:

### Six Qualitative Dimensions
1. **Grammatical completeness**: Short 4–10 token local spans generally obey language-appropriate clause structure and morphology across EN, HI, TE, and TA. Longer coherence regularly breaks across sentence transitions, producing ungrammatical phrases (e.g. `en_cont_1` `v0_2`: `"aic dancer was \"was a lot of people\""`) or rare stem coinages under `D`.
2. **Topic consistency & Semantic relevance**: Prompts correctly anchor the opening words (`solar system/Sun`, `सौरमंडल/ग्रह`, `రాతి శాసనాలు`, `பொங்கல்/மரப்பெட்டி`), demonstrating domain association learned during pretraining.
3. **Premature topic drift**: Across nearly all generated samples—regardless of decoding strategy—topical focus drifts within `15–40` tokens toward generic Wikipedia/news discourse markers (`"बाहरी कड़ियाँ"`, `"सन्दर्भ"`, politicians, films, cities, unrelated entities).
4. **Answer completeness**: Basic arithmetic/reasoning prompts (`6 × 4 = 24`, `10 - 4 = 6`, `12 ÷ 3 = 4`, `20 - 8 = 12`) are **not** solved correctly by either `v0_1` or `v0_2`; both behave strictly as small base continuation models.
5. **Unnatural repetition prevention (`B` vs `C` vs `D` vs `E`)**:
   - **Baseline `A`** fails in `80%` of runs with blatant degenerate loops (`hi_gk_1` `v0_2`: `"और हमें हमें हमें हमें..."`, `max_rep=47`; `ta_gk_1` `v0_1`: `"சூரியன் சூரியன் சூரியன்..."`, `max_rep=44`).
   - **`D` (`no_repeat_ngram_3` alone)** reaches `0%` trigram loops **only by mutating unigram stems into obsessive lexical echoes and malformed words**: e.g. `v0_2 hi_gk_1`: `"वे ग्रह के ग्रंथों में भी ग्रह में है। ग्रह को ग्रह से ग्रह ग्रह कहते हैं। ग्रप को ग्रप के ग्रन्थ से ग्रस्त करने के बाद..."`; `v0_2 hi_exp_3`: `"पेड़ को पेघलकर पेठाई जाती है... पेचा जाता है... पेड़ का पेफर है"`; `v0_1 te_cont_1`: `"ఆలయం ఆలయం... నారాయణ దేవాలయ ఆలయం దేవాలయం"`; `v0_2 ta_desc_3`: `"வணங்கி... வணக்கம்... வண்கலம்... வணிக்கிழ்ச்சி..."`.
   - **`C` (`rep_pen=1.20`)** over-penalizes frequent grammatical/topic words once used, triggering sharper mid-passage topic jumps into out-of-context named entities (e.g. `v0_2 hi_gk_1`: `"हमारे देश में सौरमंडल के पूर्व प्रधानमंत्री नरेंद्र मोदी ने अपनी राजनीति की स्थापना की थी।"`; `v0_1 hi_gk_1`: `"कोविड-निर्देश्य केंद्र है जो पूर्वी दक्षिण कोरिया..."`).
   - **`B` (`rep_pen=1.15`) vs `E` (`rep_pen=1.15 + ngram=3`)**: `B` produces fluent local prose on non-looping runs and `0–5%` loops in Telugu (`v0_1/v0_2`), **but still enters loops on `18.75%` (`15/80`) of `v0_2` runs** (`30%` English, `25%` Tamil). `E` preserves `B`'s soft unigram penalty (avoiding `C`'s 1.20 over-suppression and `D`'s coined stem loops), produces **identical** output to `B` on `28.8%` (`v0_1`) and `22.5%` (`v0_2`) of runs (`45–50%` identical in Telugu), cleanly breaks `B`'s residual loops down to `0.00%` (`0/160`), and breaks subtle multi-clause repetition (e.g. `v0_2 en_desc_2` repeating `"the water quality"`). Its main residual failure mode is occasional subword substitution when blocking an echoed 2-token noun stem (e.g. `v0_1 en_desc_3`: `"Bright lanoves"` instead of `"Bright lanterns"`).

### Representative Success & Failure Examples (Observed Verbatim)
- **Failure (Degenerative Baseline Loop — `v0_2 | A | hi_gk_1`, `D1=0.031, max_rep=47`)**:
  - Output: `' और हमें हमें हमें हमें हमें हमें ...'` (repeats `' हमें'` until token `96`).
- **Failure (Single-Word Echo / Coinage under `D` — `v0_2 | D | hi_exp_3`)**:
  - Prompt: `'जब बर्फ को कमरे के तापमान पर रखा जाता है, तो वह धीरे-धीरे पिघलकर'`
  - Output: `' पेड़ को पेघलकर पेठाई जाती है। चोट में पेचा जाता है। ... ये पेढ़ा होती है।\nपेड़ का पेफर है। ...'`
- **Failure (Over-Penalized Topic Drift under `C` — `v0_2 | C | hi_gk_1`)**:
  - Prompt: `'सौरमंडल में सूर्य केंद्र में स्थित है और सभी ग्रह उसकी परिक्रमा'`
  - Output shifts unexpectedly into `'...हमारे देश में सौरमंडल के पूर्व प्रधानमंत्री नरेंद्र मोदी ने अपनी राजनीति की स्थापना की थी।'`
- **Failure (Residual Soft Phrase Loop under `B`, Fixed by `E` — `v0_2 | en_desc_3`)**:
  - `B`: `"...The bark in the palm, the bark was the main bark. In some cases the palm, the bark"` (`loop=True, max_rep=8`)
  - `E`: Breaks out of the loop after one occurrence cleanly (`loop=False`), continuing on distinct scene details (`"In some cases the pitcher's ro"`).
- **Success (Fluency + Loop Prevention + Natural EOS — `v0_2 | D | ta_cont_4` & `v0_2 | E | te_cont_1` / `ta_cont_1`)**:
  - `v0_2 | D | ta_cont_4` (`72` tokens, natural `EOS=True`): `'ச் சேர்ந்தவர்.\nநூலகத்துச் சிதைந்தவராக இருந்த மாணவி பழைய கலைஞர்.\nமத்திய கலைச்சரித்துவம், அம்பலூர் நேற்று கலைத் துறை அமைச்சர். ஆ. சுந்தரன்.\nஇந்த சம்பவம் குறித்து நேற்றுவர்.'`
  - `v0_2 | E | en_desc_2` (topic continuation avoiding `B`'s repeated `"the water quality"` clause): `' their boats.\nBuilding is a bicycle ... Training boats, especially in the environment they are now not the best way to use it to the water and then the environment is more efficient than those.\nCurrently, some'`
  - `v0_1 | B / E | te_cont_1` (`D3=0.979 / 1.000`, `loop=False`): Maintains temple/inscription vocabulary (`శాసనాలను`, `పునరుద్ధాన్ని`, `భారతీయ చరిత్ర`) smoothly in Telugu script without loop collapse.

---

## 5. Checkpoint Comparison: `v0_1` vs `v0_2`

1. **Lower Validation Loss Translated Slightly to Baseline Diversity & EOS Readiness**:
   - Under `A_balanced_baseline`, `v0_2` improved mean `Distinct-1/2/3` (`0.5052/0.6626/0.7475 -> 0.5204/0.6758/0.7570`), reduced contiguous loops (`40.0% -> 37.5%`) and multiline loops (`3.75% -> 1.25%`), and achieved the only `2` natural EOS terminations across all `800` runs (`v0_2 | D`: `hi_reas_1` @ `79`, `ta_cont_4` @ `72`).
2. **Higher Confidence Amplified Soft Looping Under `B` Alone**:
   - Because `v0_2` assigns sharper probabilities to high-frequency syntactic frames, soft phrasal looping under `B_rep_pen_1.15` *rose* from `8.75%` (`v0_1`) to `18.75%` (`v0_2`), especially in English (`20% -> 30%`) and Tamil (`5% -> 25%`).
3. **Convergence Parity with `E`**:
   - Under `E_rep_1.15_ngram_3`, both checkpoints achieve `0.00%` loops (`0/160`), `100%` >=95% target-script consistency, and strong local fluency, with `v0_2` slightly stronger on baseline prompt lexical grounding (e.g., maintaining Solar System/festival keywords longer before drift).

---

## 6. Recommended Generation Configurations & Trade-Offs

### Overall Recommended Configuration: **`E_rep_1.15_ngram_3`**
- Settings: `strategy="top_p"`, `temperature=0.8`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `penalize_prompt_tokens=False`.
- **Rationale**: Across all `800` multilingual runs—and especially on the stronger `v0_2` checkpoint—`E` is the **only** configuration combining:
  1. `0.00%` repetitive, contiguous, and multiline loops (eliminating the `18.75%` residual looping of `B` on `v0_2`),
  2. Natural unigram balance (`D1 ~ 0.81–0.82`) without `C`'s (`1.20`) topic-jumping over-suppression, and
  3. Zero coined-stem echo collapse seen in `D` (`rep_pen=1.0, ngram=3`).
- **Measured Trade-Offs vs `B` (`rep_pen=1.15, ngram=0`)**:
  - Latency increases by `~0.20–0.28s` per `96` tokens (`v0_1`: `1.65s -> 1.93s`; `v0_2`: `2.13s -> 2.33s`).
  - Blocking repeated BPE 3-grams alters trajectories in `~71–78%` of runs and can rarely distort a recurring multi-token noun (e.g. `lanoves`).

### Per-Language Recommendations
- **English (`en`)**: **`E_rep_1.15_ngram_3`** — essential because `B` loops on `20–30%` of English runs.
- **Hindi (`hi`)**: **`E_rep_1.15_ngram_3`** — eliminates `B`'s `10–15%` loops cleanly; monitor rare nukta UTF-8 splits (`hi_exp_4`).
- **Tamil (`ta`)**: **`E_rep_1.15_ngram_3`** — cuts `v0_2`'s `25%` residual loops under `B` to `0%`.
- **Telugu (`te`)**: **`B_rep_pen_1.15`** (or `E`) — Telugu agglutination naturally keeps `B` at `0%` (`v0_1`) to `5%` (`v0_2`, `1/20` runs), with `45–50%` of runs identical to `E`; `B` is an optimal low-overhead option for Telugu when avoiding forced subword blocks on agglutinative suffixes is preferred.

### Default Production Config Status
- `configs/generation_config.json` (`repetition_penalty=1.0, no_repeat_ngram_size=0`) has **not** been modified in Phase 26 pending user review of the evidence and trade-offs above. Recommend updating default production inference settings to `repetition_penalty=1.15, no_repeat_ngram_size=3` (overridable to `no_repeat_ngram_size=0` for Telugu) upon explicit approval.

---

## 7. Remaining Limitations

1. **Pretraining Scale**: At `13.82M` parameters and `3` epochs on ~`379 MB` training text, factual accuracy, multi-sentence semantic coherence, and arithmetic reasoning remain constrained (`topic drift` after ~`15–40` tokens is expected base-model behavior).
2. **Low Short-Horizon EOS Rate (`0.25%`)**: Pretraining documents average `1,280` tokens (`median 659`), so short open continuations require future instruction/SFT tuning for natural brief stopping.
3. **Byte-Level UTF-8 Splitting Edge Case (`0.50%` interior `\ufffd`)**: When `repetition_penalty` or `no_repeat_ngram_size=3` suppresses tokens mid-character around multi-byte UTF-8 nukta sequences (`hi_exp_4`), rare invalid byte sequences (`4 / 800` runs) can appear; `B`/`E`/`D` trade-off is tiny (`0.5%`), and UTF-8-aware logit masking could prevent orphan continuation bytes in future inference enhancements.
