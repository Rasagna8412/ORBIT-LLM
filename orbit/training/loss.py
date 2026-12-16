"""Autoregressive next-token cross-entropy loss and perplexity helpers."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def shift_tokens_for_causal_lm(token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert raw token sequences ``(B, T)`` into shifted ``(inputs, targets)`` of shape ``(B, T-1)``."""
    if token_ids.ndim != 2 or token_ids.size(1) < 2:
        raise ValueError(
            f"Expected 2D token_ids with seq_len >= 2 for shifting, got {tuple(token_ids.shape)}"
        )
    return token_ids[:, :-1].contiguous(), token_ids[:, 1:].contiguous()


def compute_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute token-level next-token prediction cross-entropy loss."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, T, V), got {tuple(logits.shape)}")
    if targets.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected targets shape {tuple(logits.shape[:2])}, got {tuple(targets.shape)}"
        )
    vocab_size = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1).long(),
        ignore_index=ignore_index,
    )


def compute_perplexity(loss_value: float) -> float:
    """Compute perplexity safely from a mean cross-entropy loss value."""
    return math.exp(min(float(loss_value), 20.0))
