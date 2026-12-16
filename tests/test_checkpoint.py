"""Phase 6 tests for checkpoint save, load, compatibility validation, and resumption."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from orbit.model import ORBITConfig, ORBITModel
from orbit.training import (
    ORBITTrainer,
    TokenizedDataset,
    TrainingConfig,
    create_dataloader,
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_save_load_and_rejects_invalid(tmp_path: Path) -> None:
    cfg = ORBITConfig(
        vocab_size=300,
        n_layers=2,
        n_heads=2,
        d_model=32,
        context_length=16,
        d_ff=64,
        dropout=0.0,
    )
    model = ORBITModel(cfg)
    ckpt_path = save_checkpoint(
        path=tmp_path / "orbit_test.pt",
        model=model,
        tokenizer_metadata={"vocab_size": 300, "tokenizer_type": "ORBITByteLevelBPE"},
        step=7,
        epoch=1,
        seed=123,
        training_stage="smoke_training",
        experiment_metadata={"note": "unit test"},
    )
    assert ckpt_path.is_file()

    payload = load_checkpoint(ckpt_path, map_location="cpu", expected_config=cfg)
    assert payload.step == 7
    assert payload.epoch == 1
    assert payload.seed == 123
    assert payload.training_stage == "smoke_training"
    assert payload.tokenizer_metadata["vocab_size"] == 300

    reloaded_model = ORBITModel(payload.model_config)
    reloaded_model.load_state_dict(payload.model_state_dict)

    model.eval()
    reloaded_model.eval()
    x = torch.randint(0, 300, (1, 8))
    with torch.no_grad():
        assert torch.allclose(model(x).logits, reloaded_model(x).logits)

    # Incompatible config must be rejected
    wrong_cfg = ORBITConfig(
        vocab_size=400,
        n_layers=2,
        n_heads=2,
        d_model=32,
        context_length=16,
        d_ff=64,
    )
    with pytest.raises(ValueError):
        load_checkpoint(ckpt_path, expected_config=wrong_cfg)

    # Unknown external checkpoint without ORBIT format marker must be rejected
    foreign_path = tmp_path / "foreign.pt"
    torch.save({"weights": [1, 2, 3]}, foreign_path)
    with pytest.raises(ValueError):
        load_checkpoint(foreign_path)


def test_training_resumes_from_checkpoint(tmp_path: Path) -> None:
    cfg = ORBITConfig(
        vocab_size=260,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=16,
        d_ff=32,
        dropout=0.0,
    )
    tokens = list(range(10, 200))
    ds = TokenizedDataset(tokens, context_length=16, stride=8)
    loader = create_dataloader(ds, batch_size=2, shuffle=False)

    t_cfg1 = TrainingConfig(
        seed=7,
        device="cpu",
        batch_size=2,
        epochs=2,
        max_steps=4,
        warmup_steps=1,
        eval_interval=0,
        save_interval=4,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=False,
    )
    m1 = ORBITModel(cfg)
    trainer1 = ORBITTrainer(m1, loader, config=t_cfg1)
    s1 = trainer1.train()
    assert s1.steps_completed == 4
    ckpt = s1.last_checkpoint_path
    assert ckpt is not None

    # Resume for 4 additional steps (max_steps=8)
    t_cfg2 = TrainingConfig(
        seed=7,
        device="cpu",
        batch_size=2,
        epochs=4,
        max_steps=8,
        warmup_steps=1,
        eval_interval=0,
        save_interval=8,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=False,
    )
    m2 = ORBITModel(cfg)
    trainer2 = ORBITTrainer(m2, loader, config=t_cfg2)
    trainer2.resume_from_checkpoint(ckpt)
    assert trainer2.global_step == 4
    s2 = trainer2.train()
    assert s2.steps_completed == 8
