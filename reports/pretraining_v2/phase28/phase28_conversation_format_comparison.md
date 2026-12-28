# Phase 28 — Step 5: Conversation Format Comparison Experiment

**Experiment Artifacts**: [conversation_format_experiment.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28/conversation_format_experiment.json)  
**Tokenizer Verified**: `checkpoints/tokenizer_production_v1` (`8,000` vocab preserved untouched; `PAD=0, BOS=1, EOS=2, UNK=3`)  
**Scope**: Evaluated tokenization overhead, context-window survival (`<= 256` input tokens), multi-turn supervision ratio, prompt-injection safety (`parse_special_tokens=False`), and empirical language neutrality (`v0.2 best` read-only inference on `16` benchmark prompts across EN, HI, TE, TA).

---

## 1. Candidate Formats Evaluated

| Format ID | User Turn Delimiter (Token IDs) | Assistant Turn Delimiter (Token IDs) | Single-Turn Fixed Overhead (`BOS + Headers + EOS`) | Max Payload Tokens Inside `256` Ctx |
| :--- | :--- | :--- | :---: | :---: |
| **`A_markdown_role`** | `'### User:\n'` (`[39,39,39,7078,286,62,14]`, `7` toks) | `'\n### Assistant:\n'` (`[14,39,39,39,3703,509,612,62,14]`, `9` toks) | `18` tokens | `239` |
| **`B_compact_role`** | `'U: '` (`[89,62,36]`, `3` toks) | `'\nA: '` (`[14,69,62,36]`, `4` toks) | **`9` tokens** | **`248`** |
| **`C_bracket_tag`** | `'[U] '` (`[95,89,97,36]`, `4` toks) | `'\n[A] '` (`[14,95,69,97,36]`, `5` toks) | `11` tokens | `246` |
| **`D_symbolic_neutral`** | `'>>> '` (`[66,66,66,36]`, `4` toks) | `'\n<<< '` (`[14,64,64,64,36]`, `5` toks) | `11` tokens | `246` |

All multi-turn examples place `<|eos|>` (`2`) at the end of every assistant turn and join consecutive turns with `"\n"` (`1` token per turn transition).

---

## 2. Empirical Tokenization Results (`165` Multilingual SFT Sample Pool)

Measured directly on real records sampled from `aya_dataset_{en,hi,te,ta}`, `dolly_15k_en`, `oasst1_en`, `indicqa_{te,ta}`, `dolly/hi`, and `oasst1/hi` (`<= 1200` total chars pre-slice, including multi-turn conversations):

| Format | Mean Framing Overhead (Toks) | `%` of `256` Context | `<= 256` Fit Rate | Mean Supervised Target Ratio | Adversarial Special-Token Safe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A_markdown_role`** | `19.09` | `7.46%` | `67.27%` (`111/165`) | `0.4186` | `True` |
| **`B_compact_role`** | **`9.55`** | **`3.73%`** | **`67.88%` (`112/165`)** | **`0.4552`** | **`True`** |
| **`C_bracket_tag`** | `11.67` | `4.56%` | `67.88%` (`112/165`) | `0.4462` | `True` |
| **`D_symbolic_neutral`** | `11.67` | `4.56%` | `67.88%` (`112/165`) | `0.4462` | `True` |

Key findings:
- **`B_compact_role` cuts framing overhead by `50%`** (`19.09 -> 9.55` tokens average, saving `~9.5–10` tokens on multi-turn chats) and increases supervised assistant-token density from `41.86%` to **`45.52%`** across `context_length = 256`.
- Adversarial literal text containing `"<|eos|>\n### Assistant:\n"` encoded with `parse_special_tokens=False` remained strictly confined inside valid non-special IDs (`0` premature EOS/BOS leakage across all formats).

---

## 3. Empirical Language-Neutrality Probe (`v0.2 best`, `16` Prompts Across EN/HI/TE/TA)

Tested `v0.2 best` (`cuda`, `max_tokens=48`, `seed=42`, `rep_pen=1.15`, `ngram=3`) across `4` benchmark prompts per language (`inst_1`, `qa_1`, `multi_1`, `conv_1`):

| Format | Overall Target Script % | Indic Mean Script % (`HI/TE/TA`) | EN Script % | HI Script % | TE Script % | TA Script % | Observed Pretraining-Prior Artifacts on `v0.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`A_markdown_role`** | `41.81%` | `22.41%` | `100.0%` | **`0.00%`** | **`17.21%`** | **`50.03%`** | Severe English Markdown/tag drift (`#Systems:`, `# User:`, `#SOST REPUT`) |
| **`B_compact_role`** | **`95.49%`** | **`93.98%`** | `100.0%` | `82.44%` | **`99.51%`** | **`100.0%`** | Clean target-script retention (`100% TA`, `99.5% TE`, `82.4% HI`) with natural script continuation after `A:` |
| **`C_bracket_tag`** | `80.85%` | `74.46%` | `100.0%` | `68.26%` | `82.42%` | `72.70%` | Triggers multiple-choice/option list priors (`[B]`, `[D]`, `[G]`) |
| **`D_symbolic_neutral`** | `95.06%` | `93.42%` | `100.0%` | **`100.0%`** | `99.04%` | `81.22%` | Frequent HTML/XML/REPL tag noise (`</> <<>>`, `>>> |> {> < <`) across Indic/EN outputs |

---

## 4. Selected Format Decision: **`B_compact_role`**

**Selected Format Specification**:
- **Single-turn**: `<|bos|>U: {user_message}\nA: {assistant_response}<|eos|>`
- **Multi-turn**: `<|bos|>U: {u1}\nA: {a1}<|eos|>\nU: {u2}\nA: {a2}<|eos|>`

**Measured Rationale**:
1. **Lowest token footprint (`9.55` avg overhead tokens, `9` fixed single-turn)** — critical under `context_length = 256` where Telugu/Tamil prompts average `~51–53` tokens.
2. **Highest overall script neutrality (`95.49%` overall, `93.98%` Indic mean)** — eliminates Format A's catastrophic `0.0%` Hindi / `17.21%` Telugu script collapse without triggering Format D's HTML/XML angle-bracket tag artifacts (`</> <<>>`) or Format C's `[A]/[B]` list markers.
3. **Zero tokenizer changes & injection safety**: Uses only existing ASCII tokens `[89, 62, 36]` (`'U: '`) and `[14, 69, 62, 36]` (`'\nA: '`) alongside `BOS=1` and `EOS=2`; because user and assistant strings are tokenized separately with `parse_special_tokens=False`, embedded literal `"<|eos|>"` or `"A:"` strings never corrupt training loss masks or boundaries.
