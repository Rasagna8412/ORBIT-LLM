"""Phase 6 tests for dataset splitting, optimizer, scheduler, and smoke training."""

from __future__ import annotations

from pathlib import Path

import torch

from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import (
    ORBITTrainer,
    TokenizedDataset,
    TrainingConfig,
    create_dataloader,
    shift_tokens_for_causal_lm,
    train_val_split_tokens,
)

ROOT = Path(__file__).resolve().parents[1]


def test_shift_tokens_for_causal_lm() -> None:
    seq = torch.tensor([[10, 11, 12, 13, 14]])
    inputs, targets = shift_tokens_for_causal_lm(seq)
    assert torch.equal(inputs, torch.tensor([[10, 11, 12, 13]]))
    assert torch.equal(targets, torch.tensor([[11, 12, 13, 14]]))


def test_smoke_training_updates_weights_and_reduces_loss(tmp_path: Path) -> None:
    corpus_text = (ROOT / "data" / "sample" / "sample_corpus.txt").read_text(encoding="utf-8")
    repeated_texts = [corpus_text] * 6
    tokenizer = ORBITTokenizer.train(repeated_texts, vocab_size=400, min_frequency=2)

    all_ids = []
    for txt in repeated_texts:
        all_ids.extend(tokenizer.encode(txt, add_bos=True, add_eos=True))

    train_ids, val_ids = train_val_split_tokens(all_ids, val_split=0.15)
    assert len(train_ids) > len(val_ids) >= 2

    cfg = ORBITConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        n_heads=2,
        d_model=32,
        context_length=32,
        d_ff=64,
        dropout=0.0,
    )
    model = ORBITModel(cfg)
    initial_weight = model.token_embedding.embedding.weight.detach().clone()

    train_ds = TokenizedDataset(train_ids, context_length=cfg.context_length, stride=16)
    val_ds = TokenizedDataset(val_ids, context_length=cfg.context_length, stride=16)
    train_loader = create_dataloader(train_ds, batch_size=4, shuffle=True, pad_token_id=0)
    val_loader = create_dataloader(val_ds, batch_size=4, shuffle=False, pad_token_id=0)

    train_cfg = TrainingConfig(
        seed=42,
        device="cpu",
        batch_size=4,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        epochs=6,
        max_steps=25,
        warmup_steps=3,
        eval_interval=5,
        save_interval=25,
        log_interval=10,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=False,
    )

    trainer = ORBITTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_cfg,
        tokenizer_metadata=tokenizer.metadata(),
    )
    summary = trainer.train()

    assert summary.steps_completed == 25
    assert summary.final_loss < summary.initial_loss
    assert summary.final_val_loss is not None and summary.final_val_loss > 0
    assert not torch.equal(initial_weight, model.token_embedding.embedding.weight.detach())
    assert summary.last_checkpoint_path is not None
    assert Path(summary.last_checkpoint_path).is_file()
    assert (tmp_path / "logs" / "metrics_smoke_training.jsonl").is_file()
