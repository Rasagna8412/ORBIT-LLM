# ORBIT-LLM v0.1

**O.R.B.I.T.** — *Optimized Reasoning, Brain-inspired Intelligence & Technology*

ORBIT-LLM v0.1 is an independently implemented, randomly initialized decoder-only autoregressive Transformer language model built in Python and PyTorch. This baseline establishes a clean, reproducible, modular foundation—custom Byte-Level BPE tokenizer, Transformer architecture, training/checkpoint pipeline, local inference engine, FastAPI backend, and web console—before introducing experimental O.R.B.I.T. research architectures or large-scale pretraining.

> **Honesty & Baseline Status Notice:**
> By default, ORBIT-LLM initializes with **random weights** (`training_stage="random_init"`). An untrained or smoke-trained model does **not** understand language and produces raw uncalibrated token sequences. All interfaces and API responses explicitly report the active training stage and display an untrained warning.

---

## 1. Architecture & Design Decisions

- **Tokenizer (`orbit/tokenizer/`)**: Custom UTF-8 **Byte-Level BPE** implemented from scratch:
  - Maps all 256 byte values reversibly to printable non-whitespace Unicode characters (`byte_encoder.py`), guaranteeing lossless byte fallback for arbitrary Unicode (English, Telugu, Hindi, math, code, emojis).
  - Pre-tokenizes using Unicode categories (`unicodedata`) so Indic combining marks (`Mc`/`Mn` in Telugu & Hindi) remain attached to their base characters rather than fragmenting across merges.
  - Trains reproducible BPE merges deterministically by highest frequency (lexicographic tie-break).
- **Transformer (`orbit/model/`)**: Decoder-only Pre-Norm Transformer built directly with PyTorch primitives (no `torch.nn.Transformer` wrapper):
  - `TokenEmbedding` with explicit `[0, vocab_size)` boundary checks.
  - Configurable `LearnedPositionalEmbedding` or `SinusoidalPositionalEncoding` enforcing `context_length`.
  - `CausalSelfAttention` with explicit `q_proj`, `k_proj`, `v_proj`, `out_proj` and lower-triangular causal mask.
  - `FeedForward` (GELU / ReLU / SiLU), `ORBITLayerNorm` / `RMSNorm`, residual connections, optional weight tying (`lm_head.weight = token_embedding.embedding.weight`), and GPT-style residual initialization scaling (`init_std / sqrt(2 * n_layers)`).
- **Target Parameter Configurations**:
  - `configs/model_config.json` (Default Baseline): `vocab_size=8000`, `n_layers=6`, `n_heads=6`, `d_model=384`, `context_length=256`, `d_ff=1536`, tied embeddings → **13,817,856 parameters** (within the 10–30M target range).
  - `configs/model_config_small.json` (CPU / Low-Memory Testing): `vocab_size=1000`, `n_layers=2`, `n_heads=4`, `d_model=128`, `context_length=128`, `d_ff=512`, tied embeddings → **541,184 parameters**.

---

## 2. Folder Structure

```text
ORBIT-LLM/
├── configs/
│   ├── model_config.json
│   ├── model_config_small.json
│   ├── training_config.json
│   └── generation_config.json
├── orbit/
│   ├── tokenizer/        # byte_encoder, bpe_trainer, vocabulary, tokenizer
│   ├── model/            # embeddings, positional_encoding, attention, feedforward, normalization, block, orbit_model, initialization
│   ├── generation/       # sampler (greedy/temp/top-k/top-p), autoregressive generator
│   ├── training/         # dataset, dataloader, loss, optimizer, scheduler, checkpoint, metrics, trainer
│   ├── inference/        # local ORBITInference engine, safe model_loader
│   ├── api/              # FastAPI server & Pydantic schemas
│   └── utilities/        # device detection, logging, reproducibility, config validation
├── interface/frontend/   # HTML/CSS/JS local UI served at /
├── data/                 # sample/, tokenizer_corpus/, training/, validation/
├── checkpoints/          # Saved .pt checkpoints and trained tokenizer dirs
├── logs/                 # Training logs & JSONL metrics
├── tests/                # Unit & integration tests
├── scripts/              # CLI tools (environment_check, train_tokenizer, initialize_model, run_inference, run_smoke_test)
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## 3. Environment & PyTorch Installation (Windows 11)

Create and activate a virtual environment (recommended) or use Python 3.10+:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### PyTorch Installation (CPU vs NVIDIA CUDA)

If `torch.cuda.is_available()` reports `False` even when an NVIDIA GPU (such as RTX 3050 6GB) is installed, your environment currently has the CPU-only wheel (`+cpu`). Use the official PyTorch index for Windows CUDA support:

```powershell
# Official PyTorch CUDA 12.x wheel for Windows (check https://pytorch.org/get-started/locally/ for your Python/CUDA match)
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
```

Or for CPU-only execution:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 4. GPU Compatibility & Hardware Checks

Run the automatic environment diagnostic script:

```powershell
python scripts\environment_check.py
```

This reports OS, Python, PyTorch version, CUDA availability, GPU name/VRAM, CPU cores, system RAM, and mixed-precision support, and selects `"cuda"` or `"cpu"` automatically. For 6GB VRAM GPUs (e.g., RTX 3050 6GB), start with `batch_size` 2–8 and `context_length` 256–512.

---

## 5. Core Workflows

### Train Custom Byte-Level BPE Tokenizer
```powershell
python scripts\train_tokenizer.py --corpus data\tokenizer_corpus --vocab-size 1000 --min-frequency 2 --output checkpoints\tokenizer_smoke
```

### Initialize Model & Inspect Parameter Count
```powershell
python scripts\initialize_model.py --config configs\model_config.json
python scripts\initialize_model.py --config configs\model_config_small.json
```

### Run Complete Smoke Test (End-to-End Verification)
```powershell
python scripts\run_smoke_test.py
```

### Run Local CLI Inference
```powershell
python scripts\run_inference.py --prompt "What is artificial intelligence?" --max-tokens 32 --strategy top_p
```

### Run Full Unit & Integration Test Suite
```powershell
python -m pytest -v
```

---

## 6. FastAPI Backend & Frontend Interface Startup

Start the local FastAPI server (which also serves the frontend UI at `/`):

```powershell
uvicorn orbit.api.server:app --host 127.0.0.1 --port 8000
```

Then open in your browser:
- **Web Interface:** `http://127.0.0.1:8000/`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

### Available API Endpoints
- `GET /health` — Server and model readiness status.
- `GET /model/info` — Active model configuration, parameter count, training stage, and listed checkpoints/configs.
- `POST /generate` — Run real autoregressive generation with `strategy`, `temperature`, `top_k`, `top_p`, `max_new_tokens`, and optional `seed`.
- `GET /metrics` — Request counts, token throughput, hardware profile, and memory usage.
- `POST /model/load` — Safely switch between local config initializations or `.pt` checkpoints inside `checkpoints/`.

---

## 7. Checkpoint Management

Checkpoints saved by `orbit/training/checkpoint.py` store:
- `orbit_checkpoint_format` marker (`ORBIT-LLM-CKPT-v0.1`) — prevents loading unknown external checkpoints.
- `model_state_dict`, `model_config`, `tokenizer_metadata`
- `optimizer_state_dict`, `scheduler_state_dict`, `step`, `epoch`, `seed`
- `training_stage` (`random_init`, `smoke_training`, `pretraining`, `fine_tuning`, `instruction_tuning`)
- `experiment_metadata`

---

## 8. Known Limitations & Future Training

- **Untrained Baseline**: Included sample corpora (`data/sample/`, `data/tokenizer_corpus/`) are strictly for tokenizer and smoke-training verification.
- **No KV-Cache Yet**: Generation recomputes full-context self-attention up to `context_length` on each step, prioritizing clarity and correctness over throughput in v0.1.
- **Future Pretraining**: Place large cleaned `.txt` corpora in `data/training/` and `data/validation/`, train a full 8,000+ vocab BPE tokenizer, update `configs/training_config.json` (`training_stage: "pretraining"`), and run multi-epoch GPU training via `ORBITTrainer`.
