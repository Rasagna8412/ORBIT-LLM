"""Phase 3 tests for TokenEmbedding and PositionalEncoding modules."""

from __future__ import annotations

import pytest
import torch

from orbit.model.embeddings import TokenEmbedding
from orbit.model.positional_encoding import (
    LearnedPositionalEmbedding,
    SinusoidalPositionalEncoding,
)


def test_token_embedding_shape_and_bounds() -> None:
    emb = TokenEmbedding(vocab_size=100, d_model=32)
    ids = torch.tensor([[0, 5, 99], [1, 2, 3]], dtype=torch.long)
    out = emb(ids)
    assert out.shape == (2, 3, 32)

    with pytest.raises(ValueError):
        emb(torch.tensor([[100]], dtype=torch.long))
    with pytest.raises(ValueError):
        emb(torch.tensor([[-1]], dtype=torch.long))


def test_learned_and_sinusoidal_positional_encoding() -> None:
    learned = LearnedPositionalEmbedding(context_length=16, d_model=32)
    out_l = learned(seq_len=10, device=torch.device("cpu"))
    assert out_l.shape == (1, 10, 32)
    with pytest.raises(ValueError):
        learned(seq_len=17, device=torch.device("cpu"))

    sinus = SinusoidalPositionalEncoding(context_length=16, d_model=32)
    out_s = sinus(seq_len=16, device=torch.device("cpu"))
    assert out_s.shape == (1, 16, 32)
    assert torch.isfinite(out_s).all()
    with pytest.raises(ValueError):
        sinus(seq_len=17, device=torch.device("cpu"))
