# Phase 28 — Step 9: Non-Training SFT Hardware Validation Report

**Raw Telemetry Artifact**: [hardware_validation.json](file:///C:/orbit_runs/pretraining_v2/reports/phase28/hardware_validation.json)  
**Validation Protocol**: Strictly **NON-TRAINING** (`optimizer_step_executed = False`, `weights_unchanged_verified = True`, `sft_checkpoint_dir_exists = False`). Loaded `C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt` (`13,817,856` params) read-only on CUDA to measure actual `SFTDataset` RAM footprint, dynamic padding throughput, `bf16` AMP forward/backward peak VRAM, and projected 3-epoch duration.

---

## 1. Host & Accelerator Environment

| Component | Verified Value |
| :--- | :--- |
| **OS / CPU** | Windows 11, AMD Ryzen 5 7535HS (`4` physical / `8` logical cores) |
| **System RAM** | `23.69 GB` total (`4.39 GB` free at validation start, `3.09 GB` free at validation end) |
| **GPU** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6143.5 MB` total VRAM, `5153.0 MB` free before load, Compute `8.6`) |
| **Runtime** | `Python 3.14.3`, `PyTorch 2.14.1+cu126`, `cuDNN 91002`, `bf16` AMP supported |

---

## 2. Dataset Load RAM, DataLoader Latency & Padding Efficiency

Measured on full `C:\orbit_runs\sft_v1\processed\train.jsonl` (`21,600` examples, `1,438,339` supervised tokens) and `val.jsonl` (`1,200` examples, `80,716` supervised tokens) with `batch_size=8`, `num_workers=0`, `pin_memory=False`:

| Metric | Observed Measurement |
| :--- | :--- |
| **`SFTDataset` Build Time (`train.jsonl` / `val.jsonl`)** | `15.033 s` / `0.700 s` |
| **Process RSS (`start -> after train_ds -> after val_ds -> end`)** | `518.29 MB -> 873.75 MB (+355.46 MB) -> 876.42 MB (+2.67 MB) -> 1947.68 MB peak` |
| **Collate Latency (`100` batches, `bs=8`)** | **`0.271 ms` median** (`0.277 ms` mean) |
| **Mean / Max Padded Batch Length (`100` batches)** | `219.86` / `256` tokens |
| **Dynamic Padding Efficiency (non-pad fraction)** | **`56.36%`** |
| **Supervised Fraction (of non-pad / of padded tensor)** | **`50.58%`** of non-pad tokens (`28.51%` of padded batch slots) |

Note: Keeping `pin_memory=False` and `num_workers=0` prevents extra page-locked host RAM pressure and worker process duplication while leaving median collation under `0.3 ms`, safe alongside `~4.4 GB` free host RAM.

---

## 3. Non-Training GPU VRAM & Step Latency (`bf16` AMP, `bs=8`, `grad_accum=4`)

Executed 5 repetitions of 4-microbatch forward + token-weighted backward + `clip_grad_norm_` (`zero optimizer.step()`):

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Model-Only VRAM** | `61.49 MB` | `13,817,856` params in FP32 on CUDA |
| **Measured Peak Allocated VRAM (fwd + bwd)** | **`754.29 MB`** | Reserved peak: `982.00 MB` |
| **Analytical AdamW (`m + v`) FP32 State Overhead** | `+105.42 MB` | `8 bytes * 13,817,856` params |
| **Estimated Total Training Allocated VRAM** | **`859.72 MB`** | Leaves **`5,283.78 MB` headroom** below `6,143.5 MB` (`~4.1+ GB` under current free VRAM) |
| **4-Microbatch Step Latencies (fwd+bwd+clip)** | `[352.85, 252.87, 234.53, 234.38, 233.99] ms` | **Median: `234.53 ms`** per optimizer step (`ef_bs=32`) |
| **Non-Training Window Losses / Grad Norms** | `3.3400 – 3.3691` / `3.1603 – 3.2570` | Finite across all 5 repetitions; parameters verified `torch.equal` after test |
| **Full 1,200-Example Validation Duration** | **`4.707 s`** | `evaluate_sft_by_language` (`batch_size=8`, `torch.no_grad()`) |

### Projected Full 3-Epoch Duration (`2,025` Optimizer Steps)
- `21,600 / 32 = 675` steps/epoch (`3` epochs = `2,025` optimizer steps)
- Step compute time: `2,025 * 0.23453 s = 474.9 s`
- Validation evaluations (`eval_interval=225`, `9` periodic + final = `10` runs): `10 * 4.707 s = 47.1 s`
- **Estimated Total 3-Epoch Wall-Clock Time**: **`~522.0 s` (`~8.70 minutes`)**, plus negligible checkpoint save I/O.

---

## 4. Baseline (`v0.2 best`) Initial Masked SFT Validation Metrics (Read-Only)

Measured read-only prior to any SFT parameter updates (`evaluate_sft_by_language`, `1,200` val records, `80,716` supervised assistant+EOS tokens):

| Subset | Examples | Supervised Tokens | Masked Val Loss | Perplexity |
| :--- | :---: | :---: | :---: | :---: |
| **Overall (`val.jsonl`)** | `1,200` | `80,716` | `3.366127` | `28.9661` |
| **English (`en`)** | `300` | `21,903` | `3.441810` | `31.2435` |
| **Hindi (`hi`)** | `300` | `25,257` | `3.155585` | `23.4668` |
| **Tamil (`ta`)** | `300` | `15,997` | `3.579313` | `35.8489` |
| **Telugu (`te`)** | `300` | `17,559` | `3.380342` | `29.3808` |

Verdict: **HARDWARE VALIDATED AND READY FOR FUTURE PHASE 29 SFT TRAINING** (no SFT training started).
