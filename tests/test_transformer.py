"""Phase 3 tests for normalization, feed-forward, TransformerBlock, and ORBITModel construction."""

from __future__ import annotations

import torch

from orbit.model import (
    FeedForward,
    ORBITConfig,
    ORBITLayerNorm,
    ORBITModel,
    RMSNorm,
    TransformerBlock,
)
from orbit.utilities import set_seed


def test_layernorm_and_rmsnorm() -> None:
    x = torch.randn(2, 5, 32)
    ln = ORBITLayerNorm(32)
    y_ln = ln(x)
    assert y_ln.shape == x.shape
    assert torch.allclose(y_ln.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)

    rms = RMSNorm(32)
    y_rms = rms(x)
    assert y_rms.shape == x.shape
    assert torch.isfinite(y_rms).all()


def test_feedforward_and_transformer_block() -> None:
    ffn = FeedForward(d_model=32, d_ff=128, dropout=0.0, activation="gelu")
    x = torch.randn(2, 6, 32)
    assert ffn(x).shape == x.shape

    block = TransformerBlock(
        d_model=32,
        n_heads=4,
        context_length=16,
        d_ff=128,
        dropout=0.0,
        normalization="rmsnorm",
    )
    out, _ = block(x)
    assert out.shape == x.shape


def test_orbit_model_init_and_parameter_count() -> None:
    set_seed(42)
    cfg = ORBITConfig(
        vocab_size=500,
        n_layers=2,
        n_heads=4,
        d_model=64,
        context_length=32,
        d_ff=256,
        tie_word_embeddings=True,
    )
    model_a = ORBITModel(cfg)
    set_seed(42)
    model_b = ORBITModel(cfg)

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(p_a, p_b)

    summary = model_a.parameter_summary()
    assert summary["total_parameters"] == model_a.count_parameters()
    assert summary["total_parameters"] > 0
    assert model_a.lm_head.weight is model_a.token_embedding.embedding.weight
