"""Multi-head causal self-attention implemented with PyTorch primitives."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head autoregressive self-attention with strict causal masking."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.context_length = context_length

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, context_length, context_length),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, embed_dim = x.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds context_length ({self.context_length})."
            )
        if embed_dim != self.d_model:
            raise ValueError(f"Expected embedding dim {self.d_model}, got {embed_dim}.")

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply strict lower-triangular causal mask so position i cannot attend to j > i.
        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~causal, mask_value)

        if attention_mask is not None:
            # attention_mask: (B, T) where 1/True keeps key position and 0/False masks padding.
            if attention_mask.shape != (bsz, seq_len):
                raise ValueError(
                    f"Expected attention_mask shape {(bsz, seq_len)}, got {tuple(attention_mask.shape)}"
                )
            key_keep = attention_mask.bool().view(bsz, 1, 1, seq_len)
            # Keep diagonal self-attention unmasked even on padded rows to avoid NaN softmax.
            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device).view(1, 1, seq_len, seq_len)
            combined_keep = key_keep | eye
            scores = scores.masked_fill(~combined_keep, mask_value)

        attn_probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn_probs_dropped = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs_dropped, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_dropout(self.out_proj(context))

        return out, (attn_probs if return_attention_weights else None)
