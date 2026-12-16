"""Verify CUDA GPU execution, ORBIT Transformer forward/backward pass, AMP, and VRAM usage."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.training import (
    ORBITTrainer,
    TokenizedDataset,
    TrainingConfig,
    create_dataloader,
    load_checkpoint,
)
from orbit.utilities import (
    detect_hardware,
    get_memory_stats,
    resolve_device,
    set_seed,
    supports_mixed_precision,
)


def main() -> int:
    profile = detect_hardware()
    print("=" * 72)
    print("ORBIT-LLM — GPU Execution & VRAM Verification")
    print("=" * 72)
    print(f"Python         : {profile.python_version}")
    print(f"PyTorch        : {profile.pytorch_version}")
    print(f"CUDA Available : {profile.cuda_available}")
    print(f"CUDA Version   : {profile.torch_cuda_version}")
    print(f"cuDNN Version  : {profile.cudnn_version}")
    print(f"GPU            : {profile.gpu_name} (CC {profile.gpu_compute_capability})")
    print(f"Total VRAM     : {profile.gpu_total_memory_mb} MB | Free: {profile.gpu_free_memory_mb} MB")

    if not profile.cuda_available:
        print("ERROR: CUDA is not available in this Python environment.")
        return 1

    device = resolve_device("cuda")
    amp_ok, amp_dtype = supports_mixed_precision(device)
    print(f"AMP Support    : {amp_ok} (dtype={amp_dtype})")

    # 1. Raw CUDA tensor check on RTX 3050
    a = torch.randn(512, 512, device=device)
    b = torch.randn(512, 512, device=device)
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    assert c.device.type == "cuda" and torch.isfinite(c).all()
    print("[1] Raw CUDA matrix multiplication verified on GPU.")

    # 2. Small ORBIT model forward pass on GPU
    set_seed(42)
    small_cfg = ORBITConfig.from_json(PROJECT_ROOT / "configs" / "model_config_small.json")
    small_model = ORBITModel(small_cfg).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    x_small = torch.randint(0, small_cfg.vocab_size, (2, 64), device=device)
    y_small = torch.randint(0, small_cfg.vocab_size, (2, 64), device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
        out_small = small_model(x_small, targets=y_small)
    torch.cuda.synchronize()
    small_fwd_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    print(
        f"[2] Small ORBIT forward on GPU OK: loss={out_small.loss.item():.4f}, "
        f"peak_vram={small_fwd_vram} MB"
    )
    del small_model, x_small, y_small, out_small
    torch.cuda.empty_cache()

    # 3. Baseline 13.82M ORBIT-LLM single training step & VRAM measurement on RTX 3050 6GB
    baseline_cfg = ORBITConfig.from_json(PROJECT_ROOT / "configs" / "model_config.json")
    baseline_model = ORBITModel(baseline_cfg).to(device)
    param_count = baseline_model.count_parameters()

    # Synthetic tokens covering multiple batches for 1 optimizer step with grad accumulation
    tokens = list(torch.randint(4, baseline_cfg.vocab_size, (2200,)).tolist())
    ds = TokenizedDataset(tokens, context_length=baseline_cfg.context_length, stride=baseline_cfg.context_length)
    loader = create_dataloader(ds, batch_size=4, shuffle=True, pin_memory=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        t_cfg = TrainingConfig(
            seed=42,
            device="cuda",
            batch_size=4,
            gradient_accumulation_steps=2,
            epochs=1,
            max_steps=1,
            warmup_steps=1,
            eval_interval=0,
            save_interval=1,
            log_interval=1,
            checkpoint_dir=str(Path(tmpdir) / "ckpts"),
            log_dir=str(Path(tmpdir) / "logs"),
            training_stage="smoke_training",
            use_amp=True,
        )
        trainer = ORBITTrainer(baseline_model, train_loader=loader, config=t_cfg)
        before_w = baseline_model.token_embedding.embedding.weight.detach().clone().cpu()
        t0 = time.perf_counter()
        summary = trainer.train()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        trainer.close()

        after_w = baseline_model.token_embedding.embedding.weight.detach().clone().cpu()
        assert not torch.equal(before_w, after_w), "Weights did not update on GPU training step!"
        mem_stats = get_memory_stats(device)

        # Verify checkpoint saved from GPU loads cleanly onto CPU
        assert summary.last_checkpoint_path is not None
        payload = load_checkpoint(summary.last_checkpoint_path, map_location="cpu", expected_config=baseline_cfg)
        cpu_model = ORBITModel(payload.model_config)
        cpu_model.load_state_dict(payload.model_state_dict)
        print(
            f"[3] Baseline {param_count:,}-param GPU training step OK in {elapsed:.3f}s | "
            f"loss={summary.final_loss:.4f} | amp={summary.amp_enabled} ({summary.amp_dtype}) | "
            f"peak_vram={summary.peak_gpu_memory_mb} MB"
        )
        print("[4] Cross-device checkpoint GPU -> CPU load verified.")
        print("Memory stats:", json.dumps(mem_stats, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
