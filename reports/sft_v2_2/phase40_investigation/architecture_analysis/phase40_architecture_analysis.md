# PHASE 40 — INVESTIGATION A: DETAILED ARCHITECTURE AUDIT

**Model Audited:** `ORBIT-LLM` (`v0.1` architecture config; unchanged from baseline)  
**Config File:** [model_config.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/configs/model_config.json)  
**Core Source:** [orbit_model.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/orbit_model.py), [attention.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/attention.py), [feedforward.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/feedforward.py), [normalization.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/normalization.py), [positional_encoding.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/positional_encoding.py), [initialization.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/initialization.py)  
**Metrics Artifact:** [phase40_arch_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/architecture_analysis/phase40_arch_metrics.json)  

---

## 1. Exact Architectural Specification

`ORBITModel` is a classic pre-norm decoder-only autoregressive Transformer with weight-tied token embeddings and learned absolute positional embeddings:

| Structural Hyperparameter | Verified Value | Notes / Source |
| :--- | :---: | :--- |
| Architecture family | Pre-Norm Decoder-Only Transformer | `x = x + attn(norm1(x)); x = x + ffn(norm2(x))` ([transformer_block.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/model/transformer_block.py)) |
| Vocabulary size ($V$) | `8,000` | Special IDs: `PAD=0, BOS=1, EOS=2, UNK=3`; `256` byte fallback (`[4..259]`); `7,740` BPE merges ([tokenizer_config.json](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/checkpoints/tokenizer_production_v1/tokenizer_config.json)) |
| Layers ($L$) | `6` | Sequential `TransformerBlock` modules `blocks.0` .. `blocks.5` |
| Hidden dimension ($d_{\text{model}}$) | `384` | Aspect ratio $d_{\text{model}} / L = 64.0$ |
| Attention heads ($H$) | `6` | Standard multi-head attention (`MHA`, `1:1` Q:KV ratio); $d_{\text{head}} = 64$ |
| Feed-forward width ($d_{\text{ff}}$) | `1,536` | Standard 2-layer dense MLP (`4.0 * d_model`), not gated |
| Activation function | `GELU` | Applied between `w1` and `w2` (`FeedForward`) |
| Normalization | `ORBITLayerNorm` | Custom FP32 `(x - mean) * rsqrt(var + 1e-5)` with learnable weight & bias (`pre-norm` × 2 per layer + `final_norm`) |
| Positional encoding | `LearnedPositionalEmbedding` | `nn.Embedding(256, 384)`, added to token embedding before `dropout(0.1)` |
| Linear biases | `True` (blocks), `False` (`lm_head`) | All `q/k/v/out_proj` and `w1/w2` have bias vectors |
| Embedding weight tying | `True` | `self.lm_head.weight = self.token_embedding.embedding.weight` |
| Dropout | `0.1` | Applied after embedding sum, attention probabilities, attention out, and FFN out |
| Weight initialization | $\mathcal{N}(0, 0.02^2)$, scaled residuals | Output projections (`out_proj`, `w2`) scaled by $0.02 / \sqrt{2L} = 0.02 / \sqrt{12} \approx 0.005774$; biases `0`, norms `weight=1, bias=0` |
| Context length ($S$) | `256` | Hard ceiling imposed by both `LearnedPositionalEmbedding(256, 384)` and causal mask buffer `(1, 1, 256, 256)` |

---

## 2. Exact Parameter & FLOPs Breakdown

Enumerated directly from live `ORBITModel` parameter tensors in [phase40_arch_metrics.json](file:///C:/orbit_runs/sft_v2_2/phase40_investigation/architecture_analysis/phase40_arch_metrics.json):

| Component / Tensor Group | Exact Parameter Count | Share of Total | Shape Detail |
| :--- | ---: | ---: | :--- |
| `token_embedding` (+ tied `lm_head`) | `3,072,000` | `22.23%` | `(8000, 384)`; `lm_head` bias disabled (`0` extra params) |
| `positional_encoding` | `98,304` | `0.71%` | `(256, 384)` |
| **Transformer Attention (all 6 layers)** | `3,548,160` | `25.68%` | `6 × 591,360` (`4 × (384×384 + 384)` per layer) |
| **Transformer FFN (all 6 layers)** | `7,089,408` | `51.31%` | `6 × 1,181,568` (`w1: 384→1536+bias` + `w2: 1536→384+bias`) |
| **Transformer LayerNorms (12 norms)** | `9,216` | `0.07%` | `6 × 2 × (384 weight + 384 bias)` |
| `final_norm` | `768` | `0.01%` | `384 weight + 384 bias` |
| **Non-Embedding Compute Params** | **`10,647,552`** | **`77.06%`** | All Transformer blocks + `final_norm` |
| **Total Unique Trainable Params** | **`13,817,856`** | **`100.00%`** | Exact checksum `3,072,000 + 98,304 + 10,647,552 = 13,817,856` |

- **Compute cost per token (forward pass at `ctx=256`):**
  - Linear projections (`Q, K, V, Out, w1, w2`) + `lm_head` projection: **`27,377,664` FLOPs/token**.
  - Causal self-attention $QK^\top$ and $\text{Attn}\cdot V$ dot products averaged over full `ctx=256` triangular mask: **`1,179,648` FLOPs/token** (full unmasked matrix `2,359,296`).
  - Total causal forward compute: **`~28.56M` FLOPs/token** (`~85.67M` training FLOPs/token forward + backward, closely matching standard $6P_{\text{total}} \approx 82.9M$).

---

## 3. Data-Flow Mechanics & Identified Structural Limitations

Inspecting `ORBITModel`, `CausalSelfAttention`, `FeedForward`, `LearnedPositionalEmbedding`, and `AutoregressiveGenerator` exposes six concrete architectural constraints relative to modern compact transformers:

### A1. Embedding Budget Dominance (`22.23%` Parameter Tax) & Tied-Output Bottleneck
- Nearly **one quarter (`3.07M / 13.82M`, `22.23%`)** of the model's entire capacity sits inside the input/output lookup matrix, leaving just **`10.65M`** non-embedding compute parameters across all `6` layers (`1.77M` per layer).
- Furthermore, tying `lm_head.weight` directly to `token_embedding.embedding.weight` forces a single `384`-dimensional basis to balance lexical semantics, 4-script byte prefixes (`EN`, `HI`, `TE`, `TA`), role tokens, and next-token probability sharpness simultaneously (notice later in Investigation C that `token_embedding` exhibits `6.15%` L2 weight drift during SFT `v2.2` vs `3.21–3.73%` inside internal blocks).

### A2. Hard `256`-Token Context Ceiling (`LearnedPositionalEmbedding`)
- `LearnedPositionalEmbedding(256, 384)` strictly indexes absolute integer positions `0..255` with no relative position mechanism (no `RoPE` or `ALiBi`).
- Impact observed in Phase 37–39:
  1. Cannot extrapolate beyond `256` tokens during inference (`seq[:, -256:]` hard-drops earliest dialogue turns).
  2. Directly rejected **`59,781`** candidate SFT training records in Phase 37 (`filter_audit.json` reason `exceeds_canonical_ctx256`), stripping out dense multi-turn dialogues (`indic_align_oasst_*`, `indic_instruct_oasst1_hi`, long `dolly`/`aya` explanations) disproportionately in Indic scripts.
  3. Compounded by `DocumentMemmapDataset` windowing during pretraining: any passage $> 256$ tokens loses cross-window discourse beyond `256` tokens (~`80–84` Telugu/Tamil words or `~146` English words).

### A3. Shallow Reasoning Depth (`L = 6`) & Classic Dense MLP (`GELU`, No SwiGLU)
- With `n_layers = 6` and `d_model = 384` (`d_head = 64`), multi-step symbolic composition (such as extracting numbers from a word problem, normalizing a comparison, tracking a multi-turn state update `Nagpur -> Pune`, and planning an answer) must complete within 6 sequential residual transformations.
- Uses standard 2-layer `GELU` (`1.18M` FFN params/layer) rather than gated bilinear FFN (`SwiGLU`), and standard LayerNorm (with additive bias and FP32 mean subtraction) rather than `RMSNorm`. While numerically very stable (`0` NaN/Inf events across all pretraining and SFT phases), standard dense `GELU` + `LayerNorm` + bias linear layers offer slightly lower parameter-efficiency per FLOP than modern `RoPE + RMSNorm + SwiGLU` blocks at equivalent small scale.

### A4. Attention Implementation & Lack of Sequence-Packed Block-Diagonal Masking
- `CausalSelfAttention` computes attention explicitly in Python/PyTorch via `(q @ k.transpose(-2, -1)) * scale`, upcasting full `(B, 6, S, S)` logits to `float32` for masking and softmax before casting back (`scores.to(x.dtype)`), rather than fused `F.scaled_dot_product_attention` (Flash/Memory-Efficient Attention).
- The mask API only accepts a 2D key-padding tensor `(B, S)` where `eye` unmasks diagonal self-attention for padding tokens so softmax avoids `NaN` on all-masked rows. Consequently, **sequence packing** across short documents/SFT examples cannot prevent cross-document attention leakage without changing the mask tensor path to 4D/block-diagonal masks. Every microbatch pays padding compute overhead whenever sequences are shorter than batch max length (`SFT v2.2` mean length `126–141` vs `256`).

### A5. Zero KV Cache in Inference ($O(L^2)$ Recompute Bottleneck)
- In [generator.py](file:///C:/Users/LOQ/OneDrive/Desktop/LLM_anti/ORBIT-LLM/orbit/generation/generator.py) (`L200-201`), every decoding step recomputes the **entire prefix**: `logits = self.model(seq[:, -max_ctx:]).logits[:, -1, :]`.
- Over a `96`-token continuation on a `24`-token prompt, ORBIT evaluates **`6,864` forward token passes** instead of `119` (**`57.68x` redundant token evaluations**); on a `64`-token prompt it evaluates **`10,704` vs `159` (`67.32x`)**.
- Wait on measured wall-clock behavior: Investigation E's live CUDA micro-benchmark shows that at `13.82M` (`len=16..128`), per-token wall-clock latency currently remains nearly flat (`21.04 -> 17.06 ms/token`) because Python-loop and CUDA kernel-launch overhead dominate tensor compute; therefore, KV caching becomes a critical wall-clock bottleneck once scaling to `ctx >= 512` or larger models (`>= 30M–50M+`).

---

## 4. Summary Verdict for Investigation A

The current `ORBITModel` implementation (`13.82M`, `6L/6H/384d`, `ctx=256`) is **mathematically clean, strictly verified (`0` NaN/Inf, deterministic weight init, padding-safe mask)**, and ideal for fast hardware verification on a 6 GB RTX 3050. However, as an architecture for a 4-language (`EN`, `HI`, `TE`, `TA`) instruction-following model, **three structural properties directly limit downstream capability**: (1) **`77%` (`10.65M`) non-embedding compute capacity split across 4 scripts**, (2) **hard `ctx=256` learned positional wall** starving multi-turn/long-answer Indic supervision, and (3) **no KV cache**, inflating autoregressive generation latency by `~23x–85x` redundant token evaluations at long horizons.
