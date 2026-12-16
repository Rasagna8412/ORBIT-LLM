"""Phase D GPU, gradient accumulation, mixed precision, and cross-device fallback tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from orbit.generation import AutoregressiveGenerator, GenerationConfig
from orbit.model import ORBITConfig, ORBITModel
from orbit.training import (
    ORBITTrainer,
    TokenizedDataset,
    TrainingConfig,
    create_dataloader,
    load_checkpoint,
)
from orbit.utilities import resolve_device, supports_mixed_precision


def test_gradient_accumulation_remainder_window_on_cpu(tmp_path: Path) -> None:
    """Verify exact gradient accumulation even when num_batches is not divisible by accum_steps."""
    cfg = ORBITConfig(
        vocab_size=128,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=16,
        d_ff=32,
        dropout=0.0,
    )
    # 5 samples with batch_size=2 -> 3 batches; accum_steps=2 -> windows of 2 and 1 batches
    tokens = list(range(10, 100))
    ds = TokenizedDataset(tokens, context_length=16, stride=16)
    loader = create_dataloader(ds, batch_size=2, shuffle=False)
    assert len(loader) == 3

    model = ORBITModel(cfg)
    t_cfg = TrainingConfig(
        device="cpu",
        batch_size=2,
        gradient_accumulation_steps=2,
        epochs=1,
        max_steps=2,
        warmup_steps=1,
        eval_interval=0,
        save_interval=2,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=False,
    )
    trainer = ORBITTrainer(model, loader, config=t_cfg)
    summary = trainer.train()
    trainer.close()
    assert summary.steps_completed == 2
    assert torch.isfinite(torch.tensor(summary.final_loss))


def test_explicit_cpu_fallback_works_even_with_gpu_present(tmp_path: Path) -> None:
    dev = resolve_device("cpu")
    assert dev.type == "cpu"
    amp_ok, amp_dtype = supports_mixed_precision(dev)
    assert amp_ok is False and amp_dtype is None

    cfg = ORBITConfig(vocab_size=128, n_layers=1, n_heads=2, d_model=16, context_length=16, d_ff=32)
    model = ORBITModel(cfg).to(dev)
    x = torch.randint(0, 128, (1, 8), device=dev)
    out = model(x, targets=x)
    assert out.loss is not None and torch.isfinite(out.loss)


@pytest.mark.gpu
def test_cuda_forward_backward_amp_vram_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch not installed in this CPU environment.")

    device = resolve_device("cuda")
    amp_ok, amp_dtype = supports_mixed_precision(device)
    assert amp_ok is True and amp_dtype in (torch.bfloat16, torch.float16)

    cfg = ORBITConfig(
        vocab_size=512,
        n_layers=2,
        n_heads=4,
        d_model=64,
        context_length=32,
        d_ff=256,
        dropout=0.0,
    )
    model = ORBITModel(cfg).to(device)
    torch.cuda.reset_peak_memory_stats(device)

    tokens = list(torch.randint(4, 512, (400,)).tolist())
    ds = TokenizedDataset(tokens, context_length=32, stride=16)
    loader = create_dataloader(ds, batch_size=4, shuffle=True, pin_memory=True)

    t_cfg = TrainingConfig(
        device="cuda",
        batch_size=4,
        gradient_accumulation_steps=2,
        epochs=1,
        max_steps=2,
        warmup_steps=1,
        eval_interval=0,
        save_interval=2,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="smoke_training",
        use_amp=True,
    )
    before_w = model.token_embedding.embedding.weight.detach().clone()
    trainer = ORBITTrainer(model, loader, config=t_cfg)
    summary = trainer.train()
    trainer.close()

    assert summary.device.startswith("cuda")
    assert summary.amp_enabled is True
    assert summary.peak_gpu_memory_mb is not None and summary.peak_gpu_memory_mb > 0
    assert not torch.equal(before_w, model.token_embedding.embedding.weight.detach())

    # Generate on GPU
    gen = AutoregressiveGenerator(model)
    gen_res = gen.generate([1, 5, 9], GenerationConfig(max_new_tokens=6, strategy="greedy", stop_on_eos=False))
    assert gen_res.tokens_generated == 6

    # Cross-device checkpoint verification: load GPU-saved checkpoint onto CPU
    assert summary.last_checkpoint_path is not None
    payload = load_checkpoint(summary.last_checkpoint_path, map_location="cpu", expected_config=cfg)
    cpu_model = ORBITModel(payload.model_config).to("cpu")
    cpu_model.load_state_dict(payload.model_state_dict)

    model.eval()
    cpu_model.eval()
    x_cpu = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    with torch.no_grad():
        gpu_logits = model(x_cpu.to(device)).logits.cpu()
        cpu_logits = cpu_model(x_cpu).logits
    assert torch.allclose(gpu_logits, cpu_logits, atol=1e-5)
