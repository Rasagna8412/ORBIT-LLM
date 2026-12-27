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
│   ├── training_config_gpu.json
│   └── generation_config.json
├── orbit/
│   ├── tokenizer/        # byte_encoder, bpe_trainer, vocabulary, tokenizer
│   ├── data/             # manifest, language, ingestion, cleaning, deduplication, validator, splitter, storage, pipeline
│   ├── model/            # embeddings, positional_encoding, attention, feedforward, normalization, block, orbit_model, initialization
│   ├── generation/       # sampler (greedy/temp/top-k/top-p), autoregressive generator
│   ├── training/         # dataset, dataloader, loss, optimizer, scheduler, checkpoint, metrics, trainer
│   ├── inference/        # local ORBITInference engine, safe model_loader
│   ├── api/              # FastAPI server & Pydantic schemas
│   └── utilities/        # device detection, logging, reproducibility, config validation
├── interface/frontend/   # HTML/CSS/JS local UI served at /
├── data/                 # raw/, cleaned/, deduplicated/, training/, validation/, manifests/, sample/, tokenizer_corpus/
├── checkpoints/          # Saved .pt checkpoints and trained tokenizer dirs
├── logs/                 # Training logs & JSONL metrics
├── tests/                # Unit, GPU, & integration tests
├── scripts/              # CLI tools (environment_check, verify_gpu, check_pretraining_readiness, train_tokenizer, initialize_model, run_inference, run_smoke_test)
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

If `torch.cuda.is_available()` reports `False` even when an NVIDIA GPU (such as RTX 3050 6GB) is installed, your environment currently has the CPU-only wheel (`+cpu`). To preserve your CPU environment, create a separate GPU virtual environment (e.g., `C:\Users\LOQ\orbit_venv_gpu` outside OneDrive) and install the official CUDA PyTorch build:

```powershell
# Official PyTorch CUDA 12.6 wheel for Windows (verified with Python 3.14.3 + RTX 3050 6GB)
python -m venv C:\Users\LOQ\orbit_venv_gpu
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe -m pip install numpy fastapi uvicorn pydantic psutil pytest httpx
```

Or for CPU-only execution:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 4. GPU Compatibility & Hardware Checks

Run the automatic environment diagnostic and RTX 3050 GPU verification scripts:

```powershell
python scripts\environment_check.py
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe scripts\verify_gpu.py
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe scripts\check_pretraining_readiness.py
```

`environment_check.py` reports OS, Python, PyTorch version, CUDA availability, GPU name/VRAM, CPU cores, system RAM, and mixed-precision support, selecting `"cuda"` or `"cpu"` automatically. For 6GB VRAM GPUs (e.g., RTX 3050 6GB), `configs\training_config_gpu.json` uses `batch_size=4`, `gradient_accumulation_steps=8`, `use_amp=true` (`torch.bfloat16` on Ampere SM 8.6), and `pin_memory=true`.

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

## 8. Adding & Preparing Multilingual Datasets

1. Place verified raw dataset files (`.txt`, `.md`, `.jsonl`, `.csv`, or `.tsv`) inside `data/raw/<lang>/` where `<lang>` is `en`, `te`, `hi`, `ta`, or `mixed`.
2. Copy `data/manifests/dataset_manifest_template.json` to `data/manifests/<your_manifest>.json` and document `dataset_id`, `name`, `language`, `source_url_or_origin`, `license`, `format`, and `relative_path`.
3. Inspect or run streaming ingestion, cleaning, deduplication, quality reporting, and reproducible document-level splitting:

```powershell
python scripts\prepare_dataset.py --manifest data\manifests\<your_manifest>.json
python scripts\validate_dataset.py --target data\training
```

All outputs and reports (`split_metadata.json`, `train_quality_report.json`, `val_quality_report.json`, `pipeline_summary.json`) are saved under `data\manifests\`.

---

## 9. Known Limitations & Future Training

- **Untrained Baseline**: Included sample corpora (`data/sample/`, `data/tokenizer_corpus/`) are strictly for tokenizer and smoke-training verification.
- **No KV-Cache Yet**: Generation recomputes full-context self-attention up to `context_length` on each step, prioritizing clarity and correctness over throughput in v0.1.
- **Future Pretraining**: Place large cleaned `.txt` corpora in `data/training/` and `data/validation/`, train a full 8,000+ vocab BPE tokenizer, update `configs/training_config.json` (`training_stage: "pretraining"`), and run multi-epoch GPU training via `ORBITTrainer`.

---

## 10. Development Progress & Pretraining Milestones (Through Phase 24)

ORBIT-LLM has progressed from initial baseline implementation through controlled multilingual corpus acquisition, production tokenizer training, document-aligned CUDA pretraining (`v0.1` and Stage-2 `v0.2`), and comparative validation/generation audits on RTX 3050 6GB (`torch.bfloat16`, `DocumentMemmapDataset`, `context_length=256`, `vocab_size=8000`, `13,817,856` parameters):

- **Phases 8–13 (Multilingual Data & Production 8K BPE):** Acquired ~400 MB clean pilot text (`68,385` documents across English, Hindi, Telugu, and Tamil; `64,966` train / `3,419` val split with zero document leakage), trained `checkpoints/tokenizer_production_v1` (`vocab_size=8000`, `7,740` merges), and generated sharded `uint16` memmap datasets (`83,172,859` raw training tokens / `4,543,166` raw validation tokens; binary shards excluded from Git via `.gitignore`). Full provenance manifests reside in [`data/manifests/`](data/manifests/).
- **Phase 17–18 (`ORBIT-LLM v0.1`, Epoch 1):** Trained for `11,157` optimizer steps on `data/tokenized/training/` (`configs/pretraining_config.json` adapted for full run; `val_loss=3.662105`, perplexity `38.9432` across `4,931,671` held-out validation prediction tokens). See [`reports/pretraining_v1/logs/`](reports/pretraining_v1/logs/) and [`data/manifests/phase18_validation_report.json`](data/manifests/phase18_validation_report.json).
- **Phase 22–23 (`ORBIT-LLM v0.2`, Stage-2 Epochs 2–3):** Loaded v0.1 weights (`--init-from-weights`) with fresh optimizer/cosine scheduler (`configs/pretraining_stage2_config.json`, `max_steps=22314`, `--start-epoch 1`). Held-out validation improved across all four languages (`val_loss=3.451696`, perplexity `31.5538`, `-18.97%` perplexity reduction). See [`reports/pretraining_v2/phase23/phase23_validation_audit_report.md`](reports/pretraining_v2/phase23/phase23_validation_audit_report.md).
- **Phase 24 (v0.1 vs v0.2 Controlled Generation Evaluation):** Evaluated `240` runs (`40` non-leaked multilingual prompts × `3` native decoding settings × `2` models). v0.2 reached `100.0%` expected primary script integrity with `0` `\ufffd` errors and reduced Tamil repetitive loops (`50.0% -> 33.33%`), while revealing sharper token repetition in Hindi (`26.67% -> 40.0%`), `0/240` EOS emissions within `96` tokens, unimplemented `repetition_penalty` in `orbit/generation/`, and limited reasoning/multi-sentence coherence at 13.8M scale. See [`reports/pretraining_v2/phase24/phase24_evaluation_report.md`](reports/pretraining_v2/phase24/phase24_evaluation_report.md).
- **Trained `.pt` Checkpoints:** Because checkpoint files exceed GitHub's 100 MB per-file Git push limit (`~165.9 MB` each), the final `v0.1` (`orbit_pretraining_latest.pt`) and `v0.2` (`orbit_pretraining_best.pt`, `orbit_pretraining_latest.pt`) model checkpoints are attached as **GitHub Releases** (`v0.1` and `v0.2`).
