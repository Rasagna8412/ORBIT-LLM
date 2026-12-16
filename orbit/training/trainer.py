"""Training loop, validation evaluation, AMP support, and checkpoint resumption."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from orbit.model.orbit_model import ORBITModel
from orbit.training.checkpoint import TRAINING_STAGES, load_checkpoint, save_checkpoint
from orbit.training.metrics import TrainingMetricsTracker
from orbit.training.optimizer import configure_adamw
from orbit.training.scheduler import build_lr_scheduler
from orbit.utilities.device import resolve_device, supports_mixed_precision
from orbit.utilities.logging import close_file_handlers, get_logger
from orbit.utilities.reproducibility import set_seed


@dataclass
class TrainingConfig:
    """Configuration controlling ORBIT-LLM training runs."""

    seed: int = 42
    device: str = "auto"
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    epochs: int = 2
    max_steps: int = 20
    warmup_steps: int = 4
    scheduler: str = "cosine"
    use_amp: bool = True
    val_split: float = 0.1
    eval_interval: int = 5
    save_interval: int = 10
    log_interval: int = 1
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    training_stage: str = "smoke_training"

    def __post_init__(self) -> None:
        if self.training_stage not in TRAINING_STAGES:
            raise ValueError(f"Unsupported training_stage: {self.training_stage!r}")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be > 0")

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainingConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if "betas" in raw and isinstance(raw["betas"], list):
            raw["betas"] = tuple(raw["betas"])
        valid = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in valid})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingSummary:
    """Summary returned after a training run completes."""

    training_stage: str
    device: str
    amp_enabled: bool
    steps_completed: int
    epochs_completed: int
    initial_loss: float
    final_loss: float
    final_val_loss: Optional[float]
    last_checkpoint_path: Optional[str]
    history: List[Dict[str, Any]]


class ORBITTrainer:
    """Executes reproducible training, evaluation, and checkpoint resumption."""

    def __init__(
        self,
        model: ORBITModel,
        train_loader: DataLoader[Any],
        val_loader: Optional[DataLoader[Any]] = None,
        config: Optional[TrainingConfig] = None,
        tokenizer_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or TrainingConfig()
        set_seed(self.config.seed)

        self.device = resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer_metadata = dict(tokenizer_metadata or {})

        amp_supported, amp_dtype = supports_mixed_precision(self.device)
        self.amp_enabled = bool(self.config.use_amp and amp_supported)
        self.amp_dtype = amp_dtype
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=(self.amp_enabled and amp_dtype == torch.float16))
            if self.device.type == "cuda"
            else None
        )

        self.optimizer = configure_adamw(
            self.model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=self.config.betas,
            eps=self.config.eps,
        )

        estimated_total = self.config.max_steps if self.config.max_steps > 0 else (
            max(1, len(self.train_loader)) * max(1, self.config.epochs)
        )
        min_lr_ratio = (
            self.config.min_learning_rate / self.config.learning_rate
            if self.config.learning_rate > 0
            else 0.1
        )
        self.scheduler = build_lr_scheduler(
            self.optimizer,
            scheduler_type=self.config.scheduler,
            warmup_steps=self.config.warmup_steps,
            total_steps=estimated_total,
            min_lr_ratio=min_lr_ratio,
        )

        self.global_step = 0
        self.current_epoch = 0
        self.last_checkpoint_path: Optional[str] = None

        log_path = Path(self.config.log_dir) / f"train_{self.config.training_stage}.log"
        jsonl_path = Path(self.config.log_dir) / f"metrics_{self.config.training_stage}.jsonl"
        self.logger = get_logger("orbit.trainer", log_file=log_path)
        self.metrics = TrainingMetricsTracker(log_file=jsonl_path)

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Restore model, optimizer, scheduler, step, and epoch from an ORBIT checkpoint."""
        payload = load_checkpoint(
            checkpoint_path,
            map_location=self.device,
            expected_config=self.model.config,
        )
        self.model.load_state_dict(payload.model_state_dict)
        if payload.optimizer_state_dict is not None:
            self.optimizer.load_state_dict(payload.optimizer_state_dict)
        if payload.scheduler_state_dict is not None:
            self.scheduler.load_state_dict(payload.scheduler_state_dict)
        self.global_step = payload.step
        self.current_epoch = payload.epoch
        self.logger.info(
            f"Resumed training from '{checkpoint_path}' at step={self.global_step}, "
            f"epoch={self.current_epoch}, stage={payload.training_stage}"
        )

    @torch.no_grad()
    def evaluate(self) -> Optional[float]:
        """Compute mean cross-entropy loss across val_loader."""
        if self.val_loader is None or len(self.val_loader) == 0:
            return None

        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        batches = 0

        for batch in self.val_loader:
            inputs, targets, attn_mask = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            attn_mask = attn_mask.to(self.device)

            if self.amp_enabled and self.amp_dtype is not None:
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    out = self.model(inputs, targets=targets, attention_mask=attn_mask)
            else:
                out = self.model(inputs, targets=targets, attention_mask=attn_mask)

            if out.loss is not None:
                total_loss += float(out.loss.item())
                batches += 1

        if was_training:
            self.model.train()
        return (total_loss / batches) if batches > 0 else None

    def save(self, tag: Optional[str] = None) -> Path:
        """Persist a training checkpoint to checkpoint_dir."""
        ckpt_dir = Path(self.config.checkpoint_dir)
        filename = f"orbit_{self.config.training_stage}_{tag or f'step_{self.global_step}'}.pt"
        ckpt_path = save_checkpoint(
            path=ckpt_dir / filename,
            model=self.model,
            tokenizer_metadata=self.tokenizer_metadata,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.global_step,
            epoch=self.current_epoch,
            seed=self.config.seed,
            training_stage=self.config.training_stage,
            experiment_metadata={
                "history_len": len(self.metrics.history),
                "last_train_loss": self.metrics.history[-1].train_loss if self.metrics.history else None,
            },
        )
        self.last_checkpoint_path = str(ckpt_path)
        return ckpt_path

    def train(self) -> TrainingSummary:
        """Run the configured training loop."""
        if len(self.train_loader) == 0:
            raise ValueError("train_loader has 0 batches; cannot run training.")

        self.model.train()
        initial_loss: Optional[float] = None
        final_loss = float("nan")
        final_val_loss: Optional[float] = None
        max_steps = self.config.max_steps
        accum_steps = self.config.gradient_accumulation_steps

        self.logger.info(
            f"Starting {self.config.training_stage} on {self.device} "
            f"(AMP={self.amp_enabled}, epochs={self.config.epochs}, max_steps={max_steps})"
        )

        stop_requested = False
        start_epoch = self.current_epoch
        for epoch in range(start_epoch, start_epoch + max(1, self.config.epochs)):
            self.current_epoch = epoch
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_tokens = 0
            step_start = time.perf_counter()

            for batch_idx, (inputs, targets, attn_mask) in enumerate(self.train_loader):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                attn_mask = attn_mask.to(self.device)
                accum_tokens += int(inputs.numel())

                if self.amp_enabled and self.amp_dtype is not None:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                        out = self.model(inputs, targets=targets, attention_mask=attn_mask)
                        raw_loss = out.loss
                else:
                    out = self.model(inputs, targets=targets, attention_mask=attn_mask)
                    raw_loss = out.loss

                assert raw_loss is not None
                if not torch.isfinite(raw_loss):
                    raise FloatingPointError(f"Non-finite training loss encountered: {raw_loss.item()}")

                loss = raw_loss / accum_steps
                accum_loss += float(raw_loss.item())

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or (
                    batch_idx + 1 == len(self.train_loader)
                )
                if not is_step_boundary:
                    continue

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    ).item()
                )

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                step_loss = accum_loss / max(1, min(accum_steps, batch_idx + 1))
                if initial_loss is None:
                    initial_loss = step_loss
                final_loss = step_loss

                elapsed = max(time.perf_counter() - step_start, 1e-9)
                tps = accum_tokens / elapsed
                lr = float(self.optimizer.param_groups[0]["lr"])

                val_loss: Optional[float] = None
                if self.config.eval_interval > 0 and self.global_step % self.config.eval_interval == 0:
                    val_loss = self.evaluate()
                    if val_loss is not None:
                        final_val_loss = val_loss

                self.metrics.record(
                    step=self.global_step,
                    epoch=epoch + 1,
                    train_loss=step_loss,
                    learning_rate=lr,
                    grad_norm=grad_norm,
                    tokens_per_second=tps,
                    val_loss=val_loss,
                )

                if self.config.log_interval > 0 and self.global_step % self.config.log_interval == 0:
                    val_str = f" | val_loss={val_loss:.4f}" if val_loss is not None else ""
                    self.logger.info(
                        f"step={self.global_step} | epoch={epoch + 1} | loss={step_loss:.4f} "
                        f"| lr={lr:.6f} | grad_norm={grad_norm:.3f} | tok/s={tps:.1f}{val_str}"
                    )

                if self.config.save_interval > 0 and self.global_step % self.config.save_interval == 0:
                    self.save()

                accum_loss = 0.0
                accum_tokens = 0
                step_start = time.perf_counter()

                if max_steps > 0 and self.global_step >= max_steps:
                    stop_requested = True
                    break

            if stop_requested:
                break

        if final_val_loss is None and self.val_loader is not None:
            final_val_loss = self.evaluate()

        self.save(tag="latest")

        return TrainingSummary(
            training_stage=self.config.training_stage,
            device=str(self.device),
            amp_enabled=self.amp_enabled,
            steps_completed=self.global_step,
            epochs_completed=self.current_epoch + 1,
            initial_loss=initial_loss if initial_loss is not None else float("nan"),
            final_loss=final_loss,
            final_val_loss=final_val_loss,
            last_checkpoint_path=self.last_checkpoint_path,
            history=[m.to_dict() for m in self.metrics.history],
        )

    def close(self) -> None:
        """Release open file log handlers."""
        close_file_handlers(self.logger)
