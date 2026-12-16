"""Training and validation metrics tracking with JSONL logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from orbit.training.loss import compute_perplexity


@dataclass
class StepMetric:
    step: int
    epoch: int
    train_loss: float
    train_perplexity: float
    learning_rate: float
    grad_norm: float
    tokens_per_second: float
    val_loss: Optional[float] = None
    val_perplexity: Optional[float] = None
    gpu_memory_allocated_mb: Optional[float] = None
    gpu_memory_peak_mb: Optional[float] = None
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrainingMetricsTracker:
    """Stores step-level metrics and appends JSONL records to disk."""

    def __init__(self, log_file: Optional[str | Path] = None) -> None:
        self.history: List[StepMetric] = []
        self.log_file = Path(log_file) if log_file is not None else None
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        learning_rate: float,
        grad_norm: float,
        tokens_per_second: float,
        val_loss: Optional[float] = None,
        gpu_memory_allocated_mb: Optional[float] = None,
        gpu_memory_peak_mb: Optional[float] = None,
    ) -> StepMetric:
        metric = StepMetric(
            step=step,
            epoch=epoch,
            train_loss=round(float(train_loss), 6),
            train_perplexity=round(compute_perplexity(train_loss), 4),
            learning_rate=float(learning_rate),
            grad_norm=round(float(grad_norm), 6),
            tokens_per_second=round(float(tokens_per_second), 2),
            val_loss=round(float(val_loss), 6) if val_loss is not None else None,
            val_perplexity=round(compute_perplexity(val_loss), 4) if val_loss is not None else None,
            gpu_memory_allocated_mb=(
                round(float(gpu_memory_allocated_mb), 2) if gpu_memory_allocated_mb is not None else None
            ),
            gpu_memory_peak_mb=(
                round(float(gpu_memory_peak_mb), 2) if gpu_memory_peak_mb is not None else None
            ),
            timestamp=time.time(),
        )
        self.history.append(metric)
        if self.log_file is not None:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metric.to_dict()) + "\n")
        return metric
