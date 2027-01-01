# PHASE 40 — INVESTIGATION B: MODEL CAPACITY & SCALING ANALYSIS

**Baseline Model:** `ORBIT-LLM v0.2` (`13,817,856` unique params; `10,647,552` non-embedding params; `8,000` vocab; `ctx=256`)  
**Hardware Envelope:** AMD Ryzen 5 7535HS, 24 GB RAM (`23.69` GB usable; `4.4–7.0` GB free alongside IDE tools), NVIDIA RTX 3050 6 GB Laptop GPU (`6,143.5` MB total VRAM; `~4.4–5.15` GB practically free during runs)  
**Metrics Artifact:** [phase40_scaling_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/model_capacity_analysis/phase40_scaling_metrics.json)  
*(All larger model sizes `30M–200M` below are purely analytical parameter/FLOP/memory calculations; **zero** larger models were instantiated, allocated, or trained.)*

---

## 1. Empirical Capability Ceiling at 13.82M Across Task Families

Across four evaluation stages (`pretrained v0.2`, `sft v1`, `sft v2.1`, `sft v2.2`) and `608` locked/independent evaluation prompts per model (Phase 39 report + task accuracy audit), `13.82M` shows a sharp dissociation between **distributional/surface competence** and **semantic/symbolic competence**:

| Capability Domain | Empirical Phase 39 Result (`SFT v2.2 best`, `C5`) | Observed Root Bottleneck (Evidence Status) |
| :--- | :--- | :--- |
| **Language Modeling & Surface Fluency** | Test loss `2.9050` (`PPL 18.27`), EOS `94.4–96.9%`, `0` `\ufffd`, `96.9%` lang consistent | **Empirically sufficient** for short local grammatical clauses at `ctx<=120`. |
| **Closed-Book Factual QA (`32` prompts)** | **`0 / 32` strict (`0 / 32` partial)** | **Empirically bounded by parameter memory + pretraining scale**: `10.65M` non-embedding params (`~20.3 MB` in BF16 weights) must compress lexicon, syntax, world facts, and cross-script representations across 4 languages trained on only `83.17M` unique tokens. Hallucinated associations occur reliably (e.g., spider legs -> *"children have one leg"*, Earth interior -> random geography). |
| **Basic Arithmetic & Comparisons (`32` prompts)** | **`0 / 32` strict (`0 / 32` partial)** | **Empirically unachieved** even with `450`/lang curated synthetic arithmetic examples (`v2.2`). With BPE splitting digits/numbers inconsistently (`27+18` -> `8 plus 18?`) and only 6 layers (`d=384`), the model lacks circuit width/depth for multi-digit arithmetic execution and defaults to fluent number completion priors. |
| **Deductive & Contextual Reasoning (`32` prompts)** | **`0 / 32` strict, `2 / 32` partial (`C5`)**; `1/160` strict (`p39_hi_ctx_1`) under greedy | **Capacity & interference limit**: Can occasionally align to local lexical spans (`Snow blocked`, `జామకాయలు... బొప్పాయిలు`, greedy `अलमारी`), but `C5` top-p sampling + limited attention head selectivity (`6` heads) lets topically noisy tokens derail single-clause extraction. |
| **Instruction Formatting & Constraints (`32` prompts)** | **`0 / 32` strict, `1 / 32` partial** (`p39_en_inst_6`: prefix `'Note:'` + water) | Simple 1-token prefix cues (`Note:`) can condition the next word, whereas numerical/compositional constraints (*"exactly 2 items"*, *"no numbers"*, *"yes or no only"*) fail `100%` of the time. |
| **Multi-Turn State Tracking (`16` prompts)** | **`0 / 16` strict (`0 / 16` partial under C5)**; `sft_v2_2` repeats stale slot (`Nagpur` vs `Pune`) | Shallow `6`-layer cross-turn binding + `ctx=256` turn compaction + only `16–31%` multi-turn SFT ratio fail to bind overwritten entity states (`Nagpur -> Pune`) or sequential quantities (`14 - 5 = 9`). |

---

## 2. Structural Bottlenecks Specific to `13.82M` Multilingual Training

### B1. "Four-Language Split Tax" on `10.65M` Compute Parameters
In a monolingual `13.8M` English TinyStories-style LM (`V=8K`), `100%` of FFN key-value memory serves one orthography and syntax family. ORBIT-LLM splits `10.65M` transformer weights across **four typologically distinct languages and scripts** (Indo-European Latin/English, Indo-Aryan Devanagari/Hindi, Dravidian Telugu, Dravidian Tamil). At ~`2.6M` effective non-embedding weights per language if partitioned evenly, capacity sits far below known empirical thresholds for factual recall or arithmetic generalization.

### B2. Context Budget (`ctx=256`) × Tokenizer Fertility Interaction
Measured directly on `SFT v2.2 train.jsonl` assistant responses using `tokenizer_production_v1` (Investigation D):
- **English:** `3.417` chars/token, **`1.747` tokens/word** (`256` tokens ≈ `146` English words).
- **Hindi:** `2.601` chars/token, **`1.953` tokens/word** (`256` tokens ≈ `131` words).
- **Tamil:** `2.817` chars/token, **`3.047` tokens/word** (`256` tokens ≈ `84` words).
- **Telugu:** `2.318` chars/token, **`3.259` tokens/word** (`256` tokens ≈ `79` words).

Because Telugu and Tamil require **`1.74x–1.87x` more tokens per word** than English, a `256`-token context leaves barely **40–50 Indic words per side** in multi-turn conversations—and mathematically caused **`59,781` candidate SFT examples** to be rejected outright by `exceeds_canonical_ctx256` in Phase 37!

### B3. Surface Memorization vs. Algorithmic Generalization
When `448–451` programmatic synthetic arithmetic/reasoning items per language (~`12.5%` of `sft_v2_2`) were added inside `13.82M`, the model **did not learn general arithmetic algorithms**. Instead, weights shifted to memorize frequent synthetic phrasing priors:
- Opening 2-word/3-word phrases in `train.jsonl` became heavily skewed (`"பேனாக்களின் விலை"` = `#1` Tamil opener at `30` occurrences; `"இறுதி எண்ணிக்கை"` = `#2` at `24`; `"The final count"` = `29` EN; `"Adding "`/`"Subtracting "` = `202` EN turns).
- Consequently, `SFT v2.2` emitted subtraction/addition boilerplate **`22` times across `368` C5 chat outputs (`9` on strictly non-arithmetic prompts)** vs **`4` times (`0` non-arithmetic)** in `SFT v2.1`.

### B4. Empirical Proof vs. Theoretical Scaling Expectation
- **Empirically established in this repo:** `13.82M` (`ctx=256`, `83.17M` unique pretraining tokens) produces fluent local multilingual syntax and high EOS calibration (`94–97%`) after canonical SFT, but fails **closed-book factual QA (`0/32`), arithmetic (`0/32`), deductive reasoning (`0/32` strict), and multi-turn state updates (`0/16`)** under `C5`. Clean SFT data (`v2.2` vs `v2.1` vs `v1`) reduced held-out test PPL (`19.96 -> 19.61 -> 18.27`) and eliminated template pollution, yet could not raise strict C5 correctness above `0/160`.
- **Theoretical expectation (NOT experimentally verified here):** Scaling laws (Chinchilla, ~`20 × N` tokens) predict that enlarging non-embedding capacity (`50M–120M+`) and expanding pretraining corpora into **multi-hundred-million to billion+ unique tokens** are necessary before factual recall, pattern induction, and instruction adherence begin emerging reliably—particularly across 4 scripts. Because we have **not** trained `30M/50M/100M` models here, exact emergence points in this 4-language setup remain **hypotheses requiring controlled future testing**, not guaranteed outcomes.

---

## 3. Theoretical Scaling Matrix (`13.8M` vs. `30M`, `50M`, `100M`, `200M`)

All figures below are deterministic formula computations from [phase40_scaling_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/model_capacity_analysis/phase40_scaling_metrics.json). Static training memory assumes standard mixed-precision PyTorch AMP + FP32 AdamW (no CPU offload / no 8-bit Adam: FP32 weights + FP32 grads + AdamW `m, v` = `16 bytes/param`, plus activations scaling with `batch * S * L * d`). Wall-clock hours scale from ORBIT's actual measured `pretraining_v2` RTX 3050 speed (`25,817 tok/s` on full `ctx=256` batches) weighted by forward FLOP ratio (`linear + causal attention`):

| Config Tier (`ffn` / `ctx`) | Exact Total Params | Emb Share (`V*d + S*d`) | Non-Emb Params | Disk Ckpt (`model+m+v`) | Static Train VRAM (`16B/p`) | Chinchilla `20*N` Tokens | Current `83.2M` Corpus Ratio (`272M` 3ep) | Est. RTX 3050 `tok/s` (`272M` / Chinchilla hrs) | RTX 3050 6GB Viability |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **`13.8M` Baseline** (`6L, 6H, d=384, V=8K, ctx=256`) | `13,817,856` (`13.82M`) | `22.94%` | `10.65M` | `158.1 MB` *(actual 158.3 MB)* | `210.8 MB` *(measured peak 863 MB w/ bs=8)* | `276.4M` (`213.0M` non-emb) | `6.02x` (`19.69x`) | `25,817` (`2.93h` / `3.0h`) | **Comfortably fits** (`bs=8`, plenty of margin) |
| **`30M` Dense** (`8L, 8H, d=512, V=8K, ctx=512`) | `29,578,240` (`29.58M`) | `14.73%` | `25.22M` | `338.5 MB` | `451.3 MB` | `591.6M` (`504.4M` non-emb) | `2.81x` (`9.20x`) | `~11,755` (`6.4h` / `14.0h`) | **Comfortably fits** (`bs=4–8`, `ctx=512`) |
| **`50M` Dense** (`12L, 8H, d=576, V=8K, ctx=512`) | `52,769,664` (`52.77M`) | `9.29%` | `47.87M` | `603.9 MB` | `805.2 MB` | `1,055.4M` (`957.3M` non-emb) | `1.58x` (`5.16x`) | `~6,592` (`11.5h` / `44.5h`) | **Fits cleanly** (`bs=2–4`, grad accum, `ctx=512`) |
| **`100M` Dense** (`16L, 12H, d=768, V=8K, ctx=512`) | `119,944,704` (`119.94M`) | `5.45%` | `113.41M` | `1,372.7 MB` | `1,830.2 MB` | `2,398.9M` (`2,268.1M`) | `0.69x` (`2.27x`) | `~2,933` (`25.8h` / **`227h`**) | **Tight (~2 GB static + activations)**: needs `bs=1–2`, grad checkpointing |
| **`100M` Modern** (`SwiGLU+RoPE, 14L, d=768, V=32K, ctx=1024`) | `123,688,704` (`123.69M`) | `19.87%` | `99.11M` | `1,415.5 MB` | `1,887.3 MB` | `2,473.8M` (`1,982.3M`) | `0.67x` (`2.20x`) | `~2,737` (`27.6h` / **`251h`**) | **Tight**: needs `bs=1`, activation checkpointing |
| **`200M` Dense** (`20L, 16H, d=896, V=8K, ctx=1024`) | `200,996,096` (`201.00M`) | `4.02%` | `192.91M` | `2,300.2 MB` | `3,067.0 MB` | `4,019.9M` (`3,858.2M`) | `0.41x` (`1.35x`) | `~1,689` (`44.7h` / **`661h`**) | **Very tight**: `3.07 GB` static leaves `<1.4–2.0 GB` for `ctx=1024` activations/CUDA workspace; risks OOM without grad checkpointing + optimizer offload |
| **`200M` Modern** (`SwiGLU+RoPE, 20L, d=896, V=32K, ctx=1024`) | `230,559,616` (`230.56M`) | `12.44%` | `201.89M` | `2,638.5 MB` | `3,518.1 MB` | `4,611.2M` (`4,037.8M`) | `0.36x` (`1.18x`) | `~1,481` (`51.0h` / **`865h`**) | **Near VRAM wall on 6 GB**: ~`3.5 GB` static states exceed comfortable single-GPU margin without AdamW offload / 8-bit states |

### Critical Scaling Takeaways for Local Hardware & Corpus Reality
1. **Compute-Data Mismatch (`83.17M` Unique Corpus vs. `>30M` Scale):** At `13.82M`, training `3` epochs (`272.0M` token updates) hits **`19.69x` total params** (`~25.5x` non-embedding params) with only `3x` data repetition. Scaling to **`100M+` on the existing `83.17M`-token corpus** gives **`0.69` unique tokens/parameter** — severe under-training / rapid overfitting unless an order-of-magnitude larger multilingual pretraining corpus (`1B–2.5B+` tokens) is acquired first!
2. **VRAM + Wall-Clock Practicality on RTX 3050 6GB Laptop:**
   - **`30M–50M` (`ctx=512`)** comfortably fits inside `6 GB` VRAM (`451–805 MB` static states) and keeps embedding share small (`9.3–14.7%`), boosting non-embedding capacity **`2.4x–4.5x`** (`25.2M–47.9M`) with practical `~6–45h` budgets depending on token target.
   - **`100M` with Chinchilla `2.4B` tokens (~`227–251` GPU hours ≈ `9.5–10.5` continuous laptop days) and `200M` (~`660–865` GPU hours ≈ `27–36` days + severe VRAM/RAM pressure)** exceed realistic single-laptop 6 GB interactive development without external compute or aggressive memory-saving infrastructure.
3. **Host RAM Constraint (`24 GB` total / `~4.4–7.0 GB` free):** On-disk checkpoint size jumps from `158 MB` (`13.8M`) to `1.37 GB` (`100M`) and `2.30 GB` (`200M`); CPU-side serialization/reloading of `2+ GB` checkpoints while keeping IDEs running must be carefully managed (`torch.load(mmap=True)`, external checkpoints outside OneDrive).
