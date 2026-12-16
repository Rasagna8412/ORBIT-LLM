"""Positional encoding implementations enforcing configured context length."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """Learned absolute positional embeddings for positions ``0 .. context_length - 1``."""

    def __init__(self, context_length: int, d_model: int) -> None:
        super().__init__()
        if context_length <= 0 or d_model <= 0:
            raise ValueError("context_length and d_model must be positive.")
        self.context_length = context_length
        self.d_model = d_model
        self.embedding = nn.Embedding(context_length, d_model)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len <= 0:
            raise ValueError(f"Sequence length must be > 0, got {seq_len}")
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds configured context_length ({self.context_length})."
            )
        positions = torch.arange(0, seq_len, dtype=torch.long, device=device)
        return self.embedding(positions).unsqueeze(0)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding table."""

    def __init__(self, context_length: int, d_model: int) -> None:
        super().__init__()
        if context_length <= 0 or d_model <= 0:
            raise ValueError("context_length and d_model must be positive.")
        self.context_length = context_length
        self.d_model = d_model

        pe = torch.zeros(context_length, d_model, dtype=torch.float32)
        position = torch.arange(0, context_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            cos_term = div_term[: d_model // 2]
            pe[:, 1::2] = torch.cos(position * cos_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len <= 0:
            raise ValueError(f"Sequence length must be > 0, got {seq_len}")
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds configured context_length ({self.context_length})."
            )
        return self.pe[:, :seq_len, :].to(device=device)


def build_positional_encoding(
    kind: str,
    context_length: int,
    d_model: int,
) -> nn.Module:
    kind_norm = kind.lower()
    if kind_norm == "learned":
        return LearnedPositionalEmbedding(context_length=context_length, d_model=d_model)
    if kind_norm == "sinusoidal":
        return SinusoidalPositionalEncoding(context_length=context_length, d_model=d_model)
    raise ValueError(f"Unknown positional encoding kind: {kind!r}")
