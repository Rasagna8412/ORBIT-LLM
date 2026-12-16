"""Phase 3 tests for CausalSelfAttention and strict causal masking."""

from __future__ import annotations

import pytest
import torch

from orbit.model.attention import CausalSelfAttention


def test_causal_attention_output_shape_and_weights() -> None:
    attn = CausalSelfAttention(d_model=64, n_heads=4, context_length=16, dropout=0.0)
    attn.eval()
    x = torch.randn(2, 8, 64)
    out, weights = attn(x, return_attention_weights=True)
    assert out.shape == (2, 8, 64)
    assert weights is not None
    assert weights.shape == (2, 4, 8, 8)

    # Every future weight (col > row) must be strictly zero.
    upper = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
    future_weights = weights[:, :, upper]
    assert torch.all(future_weights == 0.0)

    # Each row's attention weights must sum to 1.
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_causal_invariance_to_future_tokens() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=32, n_heads=4, context_length=16, dropout=0.0)
    attn.eval()

    x1 = torch.randn(1, 6, 32)
    x2 = x1.clone()
    # Perturb future positions 3, 4, 5
    x2[:, 3:, :] = torch.randn(1, 3, 32) * 10.0

    y1, _ = attn(x1)
    y2, _ = attn(x2)
    # Outputs at positions 0, 1, 2 must be identical regardless of future tokens.
    assert torch.allclose(y1[:, :3, :], y2[:, :3, :], atol=1e-6)


def test_attention_respects_context_limit() -> None:
    attn = CausalSelfAttention(d_model=32, n_heads=4, context_length=8, dropout=0.0)
    with pytest.raises(ValueError):
        attn(torch.randn(1, 9, 32))
