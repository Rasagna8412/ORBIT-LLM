"""Assess whether ORBIT-LLM is ready for actual language-model pretraining."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.utilities import detect_hardware


def _dir_text_stats(path: Path) -> dict:
    if not path.is_dir():
        return {"exists": False, "file_count": 0, "total_bytes": 0}
    files = list(path.rglob("*.txt"))
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    return {
        "exists": True,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024**2), 3),
    }


def main() -> int:
    hw = detect_hardware()
    model_cfg = ORBITConfig.from_json(PROJECT_ROOT / "configs" / "model_config.json")
    gpu_train_cfg = json.loads((PROJECT_ROOT / "configs" / "training_config_gpu.json").read_text(encoding="utf-8"))

    # Parameter & memory math (FP32 master weights + AdamW m/v + gradients + AMP copy)
    model = ORBITModel(model_cfg)
    params = model.count_parameters()
    # Standard mixed-precision AdamW memory footprint:
    # 4 bytes (fp32 params) + 4 bytes (fp32 grads) + 8 bytes (AdamW m & v) + 2 bytes (amp weights) = ~18 bytes/param
    static_mem_mb = round((params * 18) / (1024**2), 2)

    train_stats = _dir_text_stats(PROJECT_ROOT / "data" / "training")
    val_stats = _dir_text_stats(PROJECT_ROOT / "data" / "validation")

    tok_dir = PROJECT_ROOT / "checkpoints" / "tokenizer_smoke"
    tok_vocab = None
    if tok_dir.is_dir():
        tok_vocab = ORBITTokenizer.load(tok_dir).vocab_size

    blockers = []
    if not hw.cuda_available:
        blockers.append("CUDA PyTorch is not active in this Python environment (use GPU venv).")
    if train_stats["file_count"] == 0 or train_stats["total_bytes"] < 1_000_000:
        blockers.append(
            f"data/training/ has {train_stats['file_count']} .txt files ({train_stats['total_bytes']} bytes). "
            "Large-scale pretraining requires tens/hundreds of MB of cleaned corpus text."
        )
    if val_stats["file_count"] == 0:
        blockers.append("data/validation/ has 0 .txt files for held-out perplexity evaluation.")
    if tok_vocab is None or tok_vocab < model_cfg.vocab_size:
        blockers.append(
            f"Tokenizer vocab_size ({tok_vocab}) does not match model_config.json vocab_size ({model_cfg.vocab_size}). "
            "Train a full 8,000-token BPE tokenizer on the pretraining corpus."
        )

    report = {
        "hardware": {
            "recommended_device": hw.recommended_device,
            "pytorch_version": hw.pytorch_version,
            "cuda_available": hw.cuda_available,
            "gpu_name": hw.gpu_name,
            "gpu_total_memory_mb": hw.gpu_total_memory_mb,
            "gpu_free_memory_mb": hw.gpu_free_memory_mb,
            "ram_total_gb": hw.ram_total_gb,
        },
        "baseline_model": {
            "model_name": model_cfg.model_name,
            "parameters": params,
            "vocab_size": model_cfg.vocab_size,
            "context_length": model_cfg.context_length,
            "estimated_static_amp_adamw_vram_mb": static_mem_mb,
        },
        "gpu_training_config": gpu_train_cfg,
        "datasets": {
            "training": train_stats,
            "validation": val_stats,
        },
        "tokenizer_smoke_vocab_size": tok_vocab,
        "ready_for_actual_pretraining": len(blockers) == 0,
        "blockers": blockers,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
