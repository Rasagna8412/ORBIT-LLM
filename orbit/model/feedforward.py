"""Position-wise feed-forward network (MLP) for ORBIT Transformer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """Two-layer MLP with configurable non-linearity (GELU by default)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.activation_name = activation.lower()
        if self.activation_name not in {"gelu", "relu", "silu"}:
            raise ValueError(f"Unsupported activation: {activation!r}")

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "gelu":
            return F.gelu(x)
        if self.activation_name == "relu":
            return F.relu(x)
        return F.silu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(self._activate(self.w1(x))))
