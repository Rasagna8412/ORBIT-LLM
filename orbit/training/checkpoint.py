"""Checkpoint saving, loading, and configuration compatibility validation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from orbit.model.orbit_model import ORBITConfig, ORBITModel

ORBIT_CHECKPOINT_FORMAT = "ORBIT-LLM-CKPT-v0.1"

TRAINING_STAGES = {
    "random_init",
    "smoke_training",
    "pretraining",
    "fine_tuning",
    "instruction_tuning",
}


@dataclass
class CheckpointPayload:
    """Validated contents loaded from an ORBIT checkpoint file."""

    model_state_dict: Dict[str, torch.Tensor]
    model_config: ORBITConfig
    tokenizer_metadata: Dict[str, Any]
    optimizer_state_dict: Optional[Dict[str, Any]]
    scheduler_state_dict: Optional[Dict[str, Any]]
    step: int
    epoch: int
    seed: Optional[int]
    training_stage: str
    experiment_metadata: Dict[str, Any]


def validate_config_compatibility(
    ckpt_cfg: ORBITConfig,
    expected_cfg: ORBITConfig,
) -> None:
    """Verify architectural compatibility between checkpoint config and target model config."""
    critical_fields = [
        "vocab_size",
        "n_layers",
        "n_heads",
        "d_model",
        "context_length",
        "d_ff",
        "activation",
        "normalization",
        "positional_encoding",
        "bias",
        "tie_word_embeddings",
    ]
    mismatches = []
    for field in critical_fields:
        c_val = getattr(ckpt_cfg, field)
        e_val = getattr(expected_cfg, field)
        if c_val != e_val:
            mismatches.append(f"{field}: checkpoint={c_val!r} vs expected={e_val!r}")
    if mismatches:
        raise ValueError("Incompatible checkpoint configuration:\n  " + "\n  ".join(mismatches))


def save_checkpoint(
    path: str | Path,
    model: ORBITModel,
    tokenizer_metadata: Optional[Dict[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    step: int = 0,
    epoch: int = 0,
    seed: Optional[int] = None,
    training_stage: str = "random_init",
    experiment_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save an ORBIT-LLM checkpoint with full model, training, and experiment state."""
    if training_stage not in TRAINING_STAGES:
        raise ValueError(
            f"Invalid training_stage {training_stage!r}. Expected one of {sorted(TRAINING_STAGES)}"
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(experiment_metadata or {})
    meta.setdefault("saved_at", time.time())
    meta.setdefault("parameter_count", model.count_parameters())
    meta.setdefault("orbit_version", "0.1")

    payload: Dict[str, Any] = {
        "orbit_checkpoint_format": ORBIT_CHECKPOINT_FORMAT,
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "tokenizer_metadata": dict(tokenizer_metadata or {}),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "seed": seed,
        "training_stage": training_stage,
        "experiment_metadata": meta,
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    expected_config: Optional[ORBITConfig] = None,
) -> CheckpointPayload:
    """Load and validate an ORBIT-LLM checkpoint; rejects unknown external checkpoint formats."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(raw, dict) or raw.get("orbit_checkpoint_format") != ORBIT_CHECKPOINT_FORMAT:
        raise ValueError(
            f"Refusing to load unrecognized or external checkpoint '{ckpt_path}'. "
            f"Expected ORBIT format marker '{ORBIT_CHECKPOINT_FORMAT}'."
        )

    required_keys = {"model_state_dict", "model_config", "step", "epoch", "training_stage"}
    missing = required_keys - set(raw.keys())
    if missing:
        raise ValueError(f"Corrupt ORBIT checkpoint '{ckpt_path}'; missing keys: {sorted(missing)}")

    ckpt_cfg = ORBITConfig.from_dict(raw["model_config"])
    if expected_config is not None:
        validate_config_compatibility(ckpt_cfg, expected_config)

    stage = str(raw["training_stage"])
    if stage not in TRAINING_STAGES:
        raise ValueError(f"Invalid training_stage in checkpoint: {stage!r}")

    return CheckpointPayload(
        model_state_dict=raw["model_state_dict"],
        model_config=ckpt_cfg,
        tokenizer_metadata=dict(raw.get("tokenizer_metadata") or {}),
        optimizer_state_dict=raw.get("optimizer_state_dict"),
        scheduler_state_dict=raw.get("scheduler_state_dict"),
        step=int(raw["step"]),
        epoch=int(raw["epoch"]),
        seed=raw.get("seed"),
        training_stage=stage,
        experiment_metadata=dict(raw.get("experiment_metadata") or {}),
    )
