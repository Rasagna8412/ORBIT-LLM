# Phase 23 — ORBIT-LLM v0.2 Full Validation & Checkpoint Integrity Audit

## 1. Exact Validation Command & Outputs

```powershell
C:\Users\LOQ\orbit_venv_gpu\Scripts\python.exe scripts/validate_pretrained_checkpoint.py --checkpoint C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt --report C:\orbit_runs\pretraining_v2\reports\phase23_best_checkpoint_validation.json --batch-size 8 --device auto
```

- Raw validation JSON: `C:\orbit_runs\pretraining_v2\reports\phase23_best_checkpoint_validation.json`
- Consolidated audit JSON: `C:\orbit_runs\pretraining_v2\reports\phase23_validation_audit_report.json`
- Environment: `cuda` (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`), `torch.bfloat16`, `batch_size=8`, `DocumentMemmapDataset` (`context_length=256`, `stride=256`)

## 2. Standalone Validation Metrics (`orbit_pretraining_best.pt`)

| Split / Language | Documents | Windows | Batches | Valid Tokens | Val Loss | Perplexity | Duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall (Full Held-Out) | 3419 | 19414 | 2427 | 4,931,671 | 3.451696 | 31.5538 | 70.861 |
| English (`en`) | 1770 | 11111 | 1389 | 2,828,700 | 3.598569 | 36.5459 | 41.825 |
| Hindi (`hi`) | 720 | 3836 | 480 | 966,679 | 3.407584 | 30.1922 | 14.058 |
| Telugu (`te`) | 511 | 2486 | 311 | 633,037 | 3.018900 | 20.4688 | 8.808 |
| Tamil (`ta`) | 418 | 1981 | 248 | 503,255 | 3.255290 | 25.9271 | 7.217 |
| Mixed (Detected Subset) | — | 101 | 13 | 24,653 | 3.646310 | 38.3330 | 0.349 |

Consistency: declared language token sum = `4,931,671` == overall valid tokens (`trainer_vs_reweighted_abs_diff = 0.0`), `weights_mutated_during_validation = false`, `grads_populated_during_validation = false`.

## 3. v0.1 vs v0.2 Comparison (Identical Dataset & Settings)

| Split / Language | v0.1 Loss | v0.2 Loss | Loss Delta | v0.1 PPL | v0.2 PPL | PPL Delta |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 3.662105 | 3.451696 | -0.210409 (-5.75%) | 38.9432 | 31.5538 | -7.3894 (-18.97%) |
| English | 3.799628 | 3.598569 | -0.201059 (-5.29%) | 44.6846 | 36.5459 | -8.1387 (-18.21%) |
| Hindi | 3.621370 | 3.407584 | -0.213786 (-5.90%) | 37.3887 | 30.1922 | -7.1965 (-19.25%) |
| Telugu | 3.247803 | 3.018900 | -0.228903 (-7.05%) | 25.7337 | 20.4688 | -5.2649 (-20.46%) |
| Tamil | 3.488501 | 3.255290 | -0.233211 (-6.69%) | 32.7368 | 25.9271 | -6.8097 (-20.80%) |
| Mixed (Detected) | 3.847824 | 3.646310 | -0.201514 (-5.24%) | 46.8909 | 38.3330 | -8.5579 (-18.25%) |

## 4. Stage-2 Checkpoint Inspection & NaN/Inf Audit

- `best` vs `latest` `model_state_dict` bitwise identical: `True`
- `orbit_pretraining_best.pt`: SHA-256 `2cb37978945b46cda2d8aa066934dd24f65633befd089591a134aeb8736859c8`, step `22314`, epoch `2`, params `13,817,856`, vocab `8000`, best_val_loss `3.4516955450511677`, NaN `0`, Inf `0`, optimizer NaN/Inf `0/0`
- `orbit_pretraining_latest.pt`: SHA-256 `d31cc507d4c57d507df126aac596271d61f887a117d93159f7f55e98fea89a07`, step `22314`, epoch `2`, params `13,817,856`, vocab `8000`, best_val_loss `3.4516955450511677`, NaN `0`, Inf `0`, optimizer NaN/Inf `0/0`
- Source provenance: Phase 17 checkpoint SHA-256 `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b`, step `11157`, `old_optimizer_loaded=False`, `old_scheduler_loaded=False`

## 5. Immutability Verification

- Phase 17 checkpoint matches `496bcb6deab16d6192bcc7d02a4a03c1c9df7e23caacd4007fcac7941aafc71b`: `True`
- `configs/pretraining_config.json` unchanged: `True`
- `configs/model_config.json` unchanged: `True`
- `tokenizer_production_v1` unchanged (`vocab_size=8000`): `True`
- Tokenized training & validation shards match manifest: `True`
- Validation immutability check mismatches across 37 files: `0`
