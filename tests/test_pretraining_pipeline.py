"""Phase 15 tests for pretraining correctness, token-weighted accumulation, resume, and launcher safety."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.training import (
    ORBITTrainer,
    TrainingConfig,
    create_dataloader,
    find_latest_valid_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from orbit.training.dataloader import ResumableSeededSampler
from scripts.pretrain import (
    PretrainingRunConfig,
    _assert_safe_checkpoint_dir,
    launch_pretraining,
    main as pretrain_main,
)


def _tiny_config(vocab_size: int = 64, context_length: int = 8) -> ORBITConfig:
    return ORBITConfig(
        vocab_size=vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=context_length,
        d_ff=32,
        dropout=0.0,
    )


class _PairListDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pairs[idx]


def test_valid_token_weighted_grad_accumulation_matches_exact_full_batch(tmp_path: Path) -> None:
    """Verify imbalanced microbatches with short document tails match exact effective-batch grads."""
    cfg = _tiny_config(vocab_size=64, context_length=8)
    # Full 8-token rows in microbatch 0 (16 valid targets), short 2-token tails in microbatch 1 (4 valid targets)
    pairs = [
        (torch.tensor([4, 5, 6, 7, 8, 9, 10, 11]), torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])),
        (torch.tensor([13, 14, 15, 16, 17, 18, 19, 20]), torch.tensor([14, 15, 16, 17, 18, 19, 20, 21])),
        (torch.tensor([22, 23]), torch.tensor([23, 24])),
        (torch.tensor([25, 26]), torch.tensor([26, 27])),
    ]
    ds = _PairListDataset(pairs)
    accum_loader = create_dataloader(ds, batch_size=2, shuffle=False, pad_token_id=0, ignore_index=-100)
    full_loader = create_dataloader(ds, batch_size=4, shuffle=False, pad_token_id=0, ignore_index=-100)

    torch.manual_seed(123)
    model_ref = ORBITModel(cfg)
    model_acc = ORBITModel(cfg)
    model_acc.load_state_dict(model_ref.state_dict())

    ref_cfg = TrainingConfig(
        seed=123,
        device="cpu",
        batch_size=4,
        gradient_accumulation_steps=1,
        epochs=1,
        max_steps=1,
        warmup_steps=1,
        eval_interval=0,
        save_interval=1,
        checkpoint_dir=str(tmp_path / "ref_ckpts"),
        log_dir=str(tmp_path / "ref_logs"),
        training_stage="smoke_training",
        use_amp=False,
    )
    acc_cfg = TrainingConfig(
        seed=123,
        device="cpu",
        batch_size=2,
        gradient_accumulation_steps=2,
        epochs=1,
        max_steps=1,
        warmup_steps=1,
        eval_interval=0,
        save_interval=1,
        checkpoint_dir=str(tmp_path / "acc_ckpts"),
        log_dir=str(tmp_path / "acc_logs"),
        training_stage="smoke_training",
        use_amp=False,
    )

    ref_trainer = ORBITTrainer(model_ref, full_loader, config=ref_cfg)
    acc_trainer = ORBITTrainer(model_acc, accum_loader, config=acc_cfg)
    s_ref = ref_trainer.train()
    s_acc = acc_trainer.train()
    ref_trainer.close()
    acc_trainer.close()

    assert abs(s_ref.final_loss - s_acc.final_loss) < 1e-6
    for (n1, p1), (_, p2) in zip(model_ref.named_parameters(), model_acc.named_parameters()):
        max_diff = float((p1.detach() - p2.detach()).abs().max().item())
        assert max_diff < 1e-6, f"Gradient accumulation mismatch in {n1}: {max_diff}"


def test_all_ignored_targets_and_evaluate_valid_token_weighting(tmp_path: Path) -> None:
    """Ensure all-ignored batches never yield NaN and evaluate weights strictly by valid tokens."""
    cfg = _tiny_config(vocab_size=64, context_length=8)
    valid_pair = (torch.tensor([4, 5, 6, 7, 8, 9, 10, 11]), torch.tensor([5, 6, 7, 8, 9, 10, 11, 12]))
    short_pair = (torch.tensor([20, 21]), torch.tensor([21, 22]))
    ignored_pair = (torch.tensor([1, 2]), torch.tensor([-100, -100]))

    ds_mixed = _PairListDataset([valid_pair, ignored_pair])
    ds_only_valid = _PairListDataset([valid_pair])
    loader_mixed = create_dataloader(ds_mixed, batch_size=1, shuffle=False, ignore_index=-100)
    loader_valid = create_dataloader(ds_only_valid, batch_size=1, shuffle=False, ignore_index=-100)

    torch.manual_seed(7)
    m1 = ORBITModel(cfg)
    m2 = ORBITModel(cfg)
    m2.load_state_dict(m1.state_dict())

    common = dict(
        seed=7,
        device="cpu",
        batch_size=1,
        gradient_accumulation_steps=2,
        epochs=1,
        max_steps=1,
        warmup_steps=1,
        eval_interval=0,
        save_interval=0,
        use_amp=False,
        training_stage="smoke_training",
    )
    t1 = ORBITTrainer(
        m1,
        loader_mixed,
        val_loader=create_dataloader(
            _PairListDataset([valid_pair, short_pair, ignored_pair]),
            batch_size=1,
            shuffle=False,
        ),
        config=TrainingConfig(checkpoint_dir=str(tmp_path / "c1"), log_dir=str(tmp_path / "l1"), **common),
    )
    t2 = ORBITTrainer(
        m2,
        loader_valid,
        config=TrainingConfig(checkpoint_dir=str(tmp_path / "c2"), log_dir=str(tmp_path / "l2"), **common),
    )
    s1 = t1.train()
    s2 = t2.train()
    assert torch.isfinite(torch.tensor(s1.final_loss))
    assert abs(s1.final_loss - s2.final_loss) < 1e-6
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1.detach(), p2.detach(), atol=1e-6)

    # Exact valid-token-weighted evaluation check vs direct calculation
    val_loss = t1.evaluate()
    bounded_loss = t1.evaluate(max_batches=1)
    assert val_loss is not None and bounded_loss is not None
    m1.eval()
    with torch.no_grad():
        x0, y0 = valid_pair[0].unsqueeze(0), valid_pair[1].unsqueeze(0)
        x1, y1 = short_pair[0].unsqueeze(0), short_pair[1].unsqueeze(0)
        l0 = float(m1(x0, targets=y0).loss.item())
        l1 = float(m1(x1, targets=y1).loss.item())
        expected_weighted = (l0 * 8 + l1 * 2) / 10.0
    assert abs(val_loss - expected_weighted) < 1e-6
    assert abs(bounded_loss - l0) < 1e-6
    t1.close()
    t2.close()


def test_checkpoint_integrity_and_latest_valid_fallback(tmp_path: Path) -> None:
    """Verify training_config persistence and fallback past a corrupted latest checkpoint."""
    cfg = _tiny_config()
    model = ORBITModel(cfg)
    ds = _PairListDataset([(torch.tensor([1, 4, 5, 6]), torch.tensor([4, 5, 6, 2]))] * 4)
    loader = create_dataloader(ds, batch_size=2, shuffle=False)
    ckpt_dir = tmp_path / "pretrain_ckpts"
    t_cfg = TrainingConfig(
        device="cpu",
        batch_size=2,
        epochs=1,
        max_steps=2,
        warmup_steps=1,
        eval_interval=0,
        save_interval=2,
        checkpoint_dir=str(ckpt_dir),
        log_dir=str(tmp_path / "logs"),
        training_stage="pretraining",
        use_amp=False,
    )
    trainer = ORBITTrainer(model, loader, config=t_cfg)
    summary = trainer.train()
    trainer.close()
    assert summary.steps_completed == 2

    step_ckpt = ckpt_dir / "orbit_pretraining_step_2.pt"
    latest_ckpt = ckpt_dir / "orbit_pretraining_latest.pt"
    assert step_ckpt.is_file() and latest_ckpt.is_file()

    payload = verify_checkpoint_integrity(step_ckpt, expected_config=cfg)
    assert payload.experiment_metadata["training_config"]["training_stage"] == "pretraining"
    assert payload.experiment_metadata["epoch_step"] == 2

    # Corrupt latest checkpoint and verify finder safely falls back to step_2.pt
    latest_ckpt.write_bytes(b"corrupted-checkpoint-bytes")
    fallback = find_latest_valid_checkpoint(ckpt_dir, training_stage="pretraining", expected_config=cfg)
    assert fallback == step_ckpt

    # NaN weights inside a syntactically valid payload must fail verification
    save_checkpoint(ckpt_dir / "orbit_pretraining_nan.pt", model=model, training_stage="pretraining")
    nan_raw = torch.load(ckpt_dir / "orbit_pretraining_nan.pt", weights_only=False)
    first_key = next(iter(nan_raw["model_state_dict"]))
    nan_raw["model_state_dict"][first_key] = nan_raw["model_state_dict"][first_key].clone()
    nan_raw["model_state_dict"][first_key].fill_(float("nan"))
    torch.save(nan_raw, ckpt_dir / "orbit_pretraining_nan.pt")
    with pytest.raises(ValueError):
        verify_checkpoint_integrity(ckpt_dir / "orbit_pretraining_nan.pt", expected_config=cfg)


def test_graceful_interruption_and_resumable_sampler_continuity(tmp_path: Path) -> None:
    """Verify mid-run stop callback and mid-window KeyboardInterrupt save valid state cleanly."""
    cfg = _tiny_config()
    pairs = [(torch.tensor([1, i % 50 + 4, (i + 1) % 50 + 4, 2]), torch.tensor([i % 50 + 4, (i + 1) % 50 + 4, 2, -100])) for i in range(16)]
    ds = _PairListDataset(pairs)

    # 1. Clean stop after step 2 via should_stop callback + resume to step 4
    ckpt_dir = tmp_path / "ckpts"
    sampler1 = ResumableSeededSampler(len(ds), seed=42, shuffle=True, start_epoch=0, skip_samples=0)
    loader1 = create_dataloader(ds, batch_size=2, sampler=sampler1)
    m1 = ORBITModel(cfg)
    t_cfg1 = TrainingConfig(
        seed=42,
        device="cpu",
        batch_size=2,
        gradient_accumulation_steps=2,
        epochs=1,
        max_steps=4,
        warmup_steps=1,
        eval_interval=0,
        save_interval=10,
        checkpoint_dir=str(ckpt_dir),
        log_dir=str(tmp_path / "logs"),
        training_stage="pretraining",
        use_amp=False,
    )
    trainer1 = ORBITTrainer(m1, loader1, config=t_cfg1)
    s1 = trainer1.train(should_stop=lambda: trainer1.global_step >= 2)
    trainer1.close()
    assert s1.interrupted is True
    assert s1.steps_completed == 2
    assert (ckpt_dir / "orbit_pretraining_interrupted.pt").is_file()

    latest = find_latest_valid_checkpoint(ckpt_dir, training_stage="pretraining", expected_config=cfg)
    assert latest is not None
    payload = verify_checkpoint_integrity(latest, expected_config=cfg)
    assert payload.step == 2
    skip = int(payload.experiment_metadata["epoch_step"]) * 2 * 2

    sampler2 = ResumableSeededSampler(len(ds), seed=42, shuffle=True, start_epoch=payload.epoch, skip_samples=skip)
    loader2 = create_dataloader(ds, batch_size=2, sampler=sampler2)
    m2 = ORBITModel(cfg)
    trainer2 = ORBITTrainer(m2, loader2, config=t_cfg1)
    trainer2.resume_from_checkpoint(latest)
    s2 = trainer2.train()
    trainer2.close()
    assert s2.interrupted is False
    assert s2.steps_completed == 4

    # 2. Simulate KeyboardInterrupt inside forward mid-accumulation window
    m3 = ORBITModel(cfg)
    ckpt_dir3 = tmp_path / "ckpts_kb"
    loader3 = create_dataloader(ds, batch_size=2, shuffle=False)
    trainer3 = ORBITTrainer(
        m3,
        loader3,
        config=TrainingConfig(
            device="cpu",
            batch_size=2,
            gradient_accumulation_steps=2,
            epochs=1,
            max_steps=4,
            warmup_steps=1,
            eval_interval=0,
            checkpoint_dir=str(ckpt_dir3),
            log_dir=str(tmp_path / "logs_kb"),
            training_stage="pretraining",
            use_amp=False,
        ),
    )
    orig_forward = m3.forward
    calls = {"n": 0}

    def _interrupt_on_4th_microbatch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt("Simulated Ctrl+C mid-window")
        return orig_forward(*args, **kwargs)

    m3.forward = _interrupt_on_4th_microbatch  # type: ignore[method-assign]
    s3 = trainer3.train()
    trainer3.close()
    assert s3.interrupted is True
    assert s3.steps_completed == 1
    assert all(p.grad is None for p in m3.parameters())
    verify_checkpoint_integrity(ckpt_dir3 / "orbit_pretraining_interrupted.pt", expected_config=cfg)


def test_pretrain_launcher_guards_and_preflight_real_data(tmp_path: Path) -> None:
    """Verify protected dir refusal, AST absence of packed dataset usage, and real preflight."""
    src = (ROOT / "scripts" / "pretrain.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    referenced_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "MultiShardMemmapDataset" not in imported_names
    assert "MultiShardMemmapDataset" not in referenced_names
    assert "DocumentMemmapDataset" in imported_names and "DocumentMemmapDataset" in referenced_names

    for forbidden in (
        ROOT / "checkpoints",
        ROOT / "checkpoints" / "tokenizer_production_v1",
        ROOT / "checkpoints" / "tokenizer_smoke",
        ROOT / "data",
    ):
        with pytest.raises(ValueError):
            _assert_safe_checkpoint_dir(forbidden)

    cfg = PretrainingRunConfig.from_json(ROOT / "configs" / "pretraining_config.json")
    cfg.checkpoint_dir = str(tmp_path / "isolated_ckpts")
    cfg.log_dir = str(tmp_path / "isolated_logs")
    res = launch_pretraining(cfg, preflight_only=True)
    assert res["status"] == "preflight_ok"
    ds_info = res["run_config"]["datasets"]
    assert ds_info["training_documents"] == 64966
    assert ds_info["validation_documents"] == 3419
    assert ds_info["training_windows"] == 357006
    assert ds_info["validation_windows"] == 19414
    assert res["run_config"]["dataset_class"] == "DocumentMemmapDataset"
    assert res["run_config"]["packed_sequences_used"] is False


@pytest.mark.gpu
def test_phase15_pretrain_isolated_gpu_bfloat16_dry_run_and_resume(tmp_path: Path) -> None:
    """Exercise real scripts/pretrain.py CLI with isolated checkpoints on RTX 3050 CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch not installed in this CPU environment.")

    ckpt_dir = tmp_path / "ckpts"
    log_dir = tmp_path / "logs"

    rc1 = pretrain_main(
        [
            "--config",
            str(ROOT / "configs" / "pretraining_config.json"),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--log-dir",
            str(log_dir),
            "--max-steps",
            "3",
            "--warmup-steps",
            "2",
            "--eval-interval",
            "3",
            "--max-eval-batches",
            "4",
            "--save-interval",
            "3",
            "--log-interval",
            "1",
        ]
    )
    assert rc1 == 0
    summary1 = json.loads((log_dir / "pretrain_last_summary.json").read_text(encoding="utf-8"))
    assert summary1["steps_completed"] == 3
    assert summary1["amp_enabled"] is True
    assert summary1["amp_dtype"] == "torch.bfloat16"
    assert summary1["peak_gpu_memory_mb"] > 0

    rc2 = pretrain_main(
        [
            "--config",
            str(ROOT / "configs" / "pretraining_config.json"),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--log-dir",
            str(log_dir),
            "--resume",
            "--max-steps",
            "5",
            "--warmup-steps",
            "2",
            "--eval-interval",
            "5",
            "--max-eval-batches",
            "4",
            "--save-interval",
            "5",
            "--log-interval",
            "1",
        ]
    )
    assert rc2 == 0
    summary2 = json.loads((log_dir / "pretrain_last_summary.json").read_text(encoding="utf-8"))
    assert summary2["steps_completed"] == 5
    assert summary2["interrupted"] is False
    assert (ckpt_dir / "orbit_pretraining_step_5.pt").is_file()
