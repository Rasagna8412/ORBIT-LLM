"""Configuration loading and validation utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict


def load_json_config(path: str | Path) -> Dict[str, Any]:
    """Load and parse a JSON configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration in {cfg_path} must be a JSON object.")
    return data


def validate_model_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate ORBIT model architecture configuration values."""
    required_int = ["vocab_size", "n_layers", "n_heads", "d_model", "context_length", "d_ff"]
    for key in required_int:
        val = cfg.get(key)
        if not isinstance(val, int) or val <= 0:
            raise ValueError(f"Model config '{key}' must be a positive integer, got {val!r}")

    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise ValueError(
            f"d_model ({cfg['d_model']}) must be divisible by n_heads ({cfg['n_heads']})."
        )

    dropout = cfg.get("dropout", 0.0)
    if not isinstance(dropout, (int, float)) or not (0.0 <= dropout < 1.0):
        raise ValueError(f"Model config 'dropout' must be in [0.0, 1.0), got {dropout!r}")

    activation = cfg.get("activation", "gelu").lower()
    if activation not in {"gelu", "relu", "silu"}:
        raise ValueError(f"Unsupported activation '{activation}'. Choose from gelu, relu, silu.")

    norm = cfg.get("normalization", "layernorm").lower()
    if norm not in {"layernorm", "rmsnorm"}:
        raise ValueError(f"Unsupported normalization '{norm}'. Choose from layernorm, rmsnorm.")

    pos_enc = cfg.get("positional_encoding", "learned").lower()
    if pos_enc not in {"learned", "sinusoidal"}:
        raise ValueError(
            f"Unsupported positional_encoding '{pos_enc}'. Choose from learned, sinusoidal."
        )

    vocab_size = cfg["vocab_size"]
    for tok_key in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id"):
        tok_id = cfg.get(tok_key)
        if tok_id is not None and (not isinstance(tok_id, int) or not (0 <= tok_id < vocab_size)):
            raise ValueError(
                f"Token ID '{tok_key}'={tok_id!r} must be in [0, vocab_size={vocab_size})."
            )
    return cfg


def validate_training_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate training configuration parameters."""
    if cfg.get("batch_size", 0) <= 0:
        raise ValueError("Training config 'batch_size' must be > 0.")
    if cfg.get("learning_rate", 0) <= 0:
        raise ValueError("Training config 'learning_rate' must be > 0.")
    if cfg.get("epochs", 0) <= 0 and cfg.get("max_steps", 0) <= 0:
        raise ValueError("Training config requires positive 'epochs' or 'max_steps'.")
    val_split = cfg.get("val_split", 0.1)
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"Training config 'val_split' must be in [0.0, 1.0), got {val_split!r}")
    return cfg


def validate_generation_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate text generation configuration parameters."""
    if cfg.get("max_new_tokens", 0) <= 0:
        raise ValueError("Generation config 'max_new_tokens' must be > 0.")
    strategy = cfg.get("strategy", "top_p")
    if strategy not in {"greedy", "temperature", "top_k", "top_p"}:
        raise ValueError(f"Unsupported generation strategy: {strategy!r}")
    if cfg.get("temperature", 1.0) <= 0:
        raise ValueError("Generation config 'temperature' must be > 0.")
    if cfg.get("top_k", 1) < 0:
        raise ValueError("Generation config 'top_k' must be >= 0.")
    top_p = cfg.get("top_p", 1.0)
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"Generation config 'top_p' must be in (0.0, 1.0], got {top_p!r}")
    rep_pen = cfg.get("repetition_penalty", 1.0)
    if isinstance(rep_pen, bool) or not isinstance(rep_pen, (int, float)):
        raise ValueError(
            f"Generation config 'repetition_penalty' must be finite and >= 1.0, got {rep_pen!r}"
        )
    if not math.isfinite(float(rep_pen)) or float(rep_pen) < 1.0:
        raise ValueError(
            f"Generation config 'repetition_penalty' must be finite and >= 1.0, got {rep_pen!r}"
        )
    ngram = cfg.get("no_repeat_ngram_size", 0)
    if isinstance(ngram, bool) or not isinstance(ngram, int) or ngram < 0:
        raise ValueError(
            f"Generation config 'no_repeat_ngram_size' must be an int >= 0, got {ngram!r}"
        )
    penalize_prompt = cfg.get("penalize_prompt_tokens", False)
    if not isinstance(penalize_prompt, bool):
        raise ValueError(
            f"Generation config 'penalize_prompt_tokens' must be bool, got {penalize_prompt!r}"
        )
    return cfg
