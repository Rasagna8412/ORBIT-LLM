"""Phase 4 tests: forward pass, target shifting, cross-entropy loss, and gradient propagation."""

from __future__ import annotations

import pytest
import torch

from orbit.model import ORBITConfig, ORBITModel


@pytest.fixture
def small_model() -> ORBITModel:
    cfg = ORBITConfig(
        vocab_size=256,
        n_layers=2,
        n_heads=4,
        d_model=64,
        context_length=32,
        d_ff=256,
        dropout=0.0,
        tie_word_embeddings=False,
    )
    return ORBITModel(cfg)


def test_forward_logits_shape_and_finiteness(small_model: ORBITModel) -> None:
    input_ids = torch.randint(0, 256, (3, 12))
    out = small_model(input_ids)
    assert out.logits.shape == (3, 12, 256)
    assert out.loss is None
    assert torch.isfinite(out.logits).all()


def test_forward_loss_and_gradient_propagation(small_model: ORBITModel) -> None:
    small_model.train()
    seq = torch.randint(0, 256, (2, 13))
    # Autoregressive next-token prediction shifting:
    # Input: [t0..t_{N-2}], Targets: [t1..t_{N-1}]
    input_ids = seq[:, :-1]
    targets = seq[:, 1:]

    out = small_model(input_ids, targets=targets)
    assert out.loss is not None
    assert out.loss.ndim == 0
    assert torch.isfinite(out.loss)
    assert out.loss.item() > 0.0

    small_model.zero_grad()
    out.loss.backward()

    grad_count = 0
    for name, param in small_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            grad_count += 1
    assert grad_count > 0


def test_causal_mask_blocks_future_gradients(small_model: ORBITModel) -> None:
    small_model.eval()
    seq_len = 8
    input_ids = torch.randint(0, 256, (1, seq_len))
    # Verify logits at position t=2 do not change when tokens at t>=3 change
    input_modified = input_ids.clone()
    input_modified[:, 3:] = (input_modified[:, 3:] + 7) % 256

    with torch.no_grad():
        logits_a = small_model(input_ids).logits
        logits_b = small_model(input_modified).logits

    assert torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-5)


def test_forward_rejects_oversized_context(small_model: ORBITModel) -> None:
    too_long = torch.randint(0, 256, (1, 33))
    with pytest.raises(ValueError):
        small_model(too_long)
