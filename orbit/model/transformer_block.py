"""Pre-norm Transformer decoder block."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from orbit.model.attention import CausalSelfAttention
from orbit.model.feedforward import FeedForward
from orbit.model.normalization import build_norm


class TransformerBlock(nn.Module):
    """Decoder-only Transformer block with pre-normalization and residual connections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        normalization: str = "layernorm",
        norm_eps: float = 1e-5,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = build_norm(normalization, d_model=d_model, eps=norm_eps, bias=bias)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            context_length=context_length,
            dropout=dropout,
            bias=bias,
        )
        self.norm2 = build_norm(normalization, d_model=d_model, eps=norm_eps, bias=bias)
        self.ffn = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            bias=bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(
            self.norm1(x),
            attention_mask=attention_mask,
            return_attention_weights=return_attention_weights,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights
