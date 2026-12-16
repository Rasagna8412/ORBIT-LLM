"""Safe model, checkpoint, and tokenizer loader for ORBIT-LLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.checkpoint import load_checkpoint
from orbit.utilities.device import resolve_device
from orbit.utilities.reproducibility import set_seed


@dataclass
class LoadedModelBundle:
    """Loaded ORBIT model, tokenizer, device, and provenance metadata."""

    model: ORBITModel
    tokenizer: ORBITTokenizer
    device: torch.device
    training_stage: str
    checkpoint_name: Optional[str]
    step: int
    epoch: int
    tokenizer_source: str


def list_available_checkpoints(checkpoints_dir: str | Path) -> List[Dict[str, Any]]:
    """List ORBIT checkpoint files inside the designated checkpoints directory."""
    cdir = Path(checkpoints_dir)
    if not cdir.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for p in sorted(cdir.glob("*.pt")):
        entries.append(
            {
                "filename": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 3),
                "modified_timestamp": p.stat().st_mtime,
            }
        )
    return entries


def load_model_bundle(
    tokenizer_dir: str | Path,
    model_config_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    device: str = "auto",
    seed: Optional[int] = 42,
) -> LoadedModelBundle:
    """Load an ORBITTokenizer and either a saved ORBIT checkpoint or fresh random-init model."""
    resolved_device = resolve_device(device)
    if seed is not None:
        set_seed(seed)

    tok_dir = Path(tokenizer_dir)
    tokenizer = ORBITTokenizer.load(tok_dir)

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        payload = load_checkpoint(ckpt_file, map_location=resolved_device)
        model = ORBITModel(payload.model_config)
        model.load_state_dict(payload.model_state_dict)
        model = model.to(resolved_device)
        model.eval()
        return LoadedModelBundle(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            training_stage=payload.training_stage,
            checkpoint_name=ckpt_file.name,
            step=payload.step,
            epoch=payload.epoch,
            tokenizer_source=str(tok_dir),
        )

    if model_config_path is None:
        raise ValueError("Provide either checkpoint_path or model_config_path.")

    cfg = ORBITConfig.from_json(model_config_path)
    if tokenizer.vocab_size > cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({cfg.vocab_size})."
        )
    model = ORBITModel(cfg).to(resolved_device)
    model.eval()
    return LoadedModelBundle(
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        training_stage="random_init",
        checkpoint_name=None,
        step=0,
        epoch=0,
        tokenizer_source=str(tok_dir),
    )
