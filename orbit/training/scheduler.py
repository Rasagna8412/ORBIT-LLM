"""Learning-rate schedulers with linear warmup."""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    warmup_steps: int = 10,
    total_steps: int = 100,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Create a warmup + decay LR scheduler compatible with checkpoint state saving."""
    sched_kind = scheduler_type.lower()
    if sched_kind not in {"cosine", "linear", "constant"}:
        raise ValueError(f"Unsupported scheduler_type: {scheduler_type!r}")
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))
    min_lr_ratio = max(0.0, min(1.0, min_lr_ratio))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if sched_kind == "constant":
            return 1.0
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
        if sched_kind == "linear":
            return max(min_lr_ratio, 1.0 - (1.0 - min_lr_ratio) * progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)
