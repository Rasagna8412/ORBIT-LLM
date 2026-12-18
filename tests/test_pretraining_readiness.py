"""Tests for Phase 14 pretraining readiness: 2D attention mask contracts, doc isolation, and trainer invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from orbit.model import ORBITConfig, ORBITModel
from orbit.training import ORBITTrainer, TokenizedDataset, TrainingConfig, create_dataloader


def test_2d_attention_mask_convention_and_zero_pad_or_batch_leakage() -> None:
    cfg = ORBITConfig(
        vocab_size=256,
        n_layers=2,
        n_heads=4,
        d_model=64,
        context_length=16,
        d_ff=128,
        dropout=0.0,
    )
    model = ORBITModel(cfg)
    model.eval()

    # Non-2D masks must be explicitly rejected by CausalSelfAttention
    x = torch.tensor([[1, 10, 11, 2, 0, 0], [1, 20, 21, 22, 23, 2]], dtype=torch.long)
    with pytest.raises(ValueError):
        model(x, attention_mask=torch.ones((2, 1, 6, 6), dtype=torch.bool))

    # Boolean convention: True keeps key position, False masks padding
    attn_mask = torch.tensor(
        [[True, True, True, True, False, False], [True, True, True, True, True, True]],
        dtype=torch.bool,
    )
    with torch.no_grad():
        out = model(x, attention_mask=attn_mask, return_attention_weights=True)

    assert out.attention_weights is not None
    triu = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)
    for w in out.attention_weights:
        assert float(w[:, :, triu].max().item()) == 0.0
        assert float(w[0, :, :4, 4:].max().item()) == 0.0

    # Active prefix logits must be strictly invariant to padded tokens and other batch documents
    x_pert = x.clone()
    x_pert[0, 4:] = 199
    x_pert[1, :] = 188
    with torch.no_grad():
        out_pert = model(x_pert, attention_mask=attn_mask)
    assert torch.equal(out.logits[0, :4], out_pert.logits[0, :4])


def test_trainer_evaluate_does_not_mutate_weights_or_populate_grads(tmp_path: Path) -> None:
    cfg = ORBITConfig(vocab_size=128, n_layers=1, n_heads=2, d_model=32, context_length=16, d_ff=64, dropout=0.0)
    model = ORBITModel(cfg)
    tokens = list(range(10, 90))
    ds = TokenizedDataset(tokens, context_length=16, stride=16)
    loader = create_dataloader(ds, batch_size=2, shuffle=False, pad_token_id=0)

    t_cfg = TrainingConfig(
        device="cpu",
        batch_size=2,
        gradient_accumulation_steps=1,
        epochs=1,
        max_steps=1,
        warmup_steps=1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=False,
    )
    trainer = ORBITTrainer(model, loader, val_loader=loader, config=t_cfg)
    try:
        before = model.token_embedding.embedding.weight.detach().clone()
        model.train()
        val_loss = trainer.evaluate()
        assert val_loss is not None and torch.isfinite(torch.tensor(val_loss))
        assert model.training is True
        assert torch.equal(before, model.token_embedding.embedding.weight.detach())
        assert all(p.grad is None for p in model.parameters())
    finally:
        trainer.close()


@pytest.mark.gpu
def test_baseline_8k_model_document_aligned_cuda_step_finite(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch not installed in this environment.")

    root = Path(__file__).resolve().parents[1]
    val_tok_dir = root / "data" / "tokenized" / "validation"
    if not val_tok_dir.is_dir():
        pytest.skip("Tokenized validation dataset not present.")

    from orbit.data import DocumentMemmapDataset

    cfg = ORBITConfig.from_json(root / "configs" / "model_config.json")
    model = ORBITModel(cfg)

    with DocumentMemmapDataset(val_tok_dir, context_length=cfg.context_length) as ds:
        sub = torch.utils.data.Subset(ds, list(range(8)))
        loader = create_dataloader(sub, batch_size=4, shuffle=False, pad_token_id=0)
        t_cfg = TrainingConfig(
            device="cuda",
            batch_size=4,
            gradient_accumulation_steps=2,
            epochs=1,
            max_steps=1,
            warmup_steps=1,
            eval_interval=0,
            save_interval=1,
            checkpoint_dir=str(tmp_path / "ckpts"),
            log_dir=str(tmp_path / "logs"),
            training_stage="pretraining",
            use_amp=True,
        )
        trainer = ORBITTrainer(model, loader, config=t_cfg)
        try:
            summary = trainer.train()
        finally:
            trainer.close()

    assert summary.steps_completed == 1
    assert summary.amp_enabled is True
    assert torch.isfinite(torch.tensor(summary.final_loss))
    assert summary.peak_gpu_memory_mb is not None and summary.peak_gpu_memory_mb < 6000.0
