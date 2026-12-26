"""Training loop, validation evaluation, AMP support, and checkpoint resumption."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from orbit.model.orbit_model import ORBITModel
from orbit.training.checkpoint import (
    TRAINING_STAGES,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from orbit.training.loss import compute_perplexity
from orbit.training.metrics import TrainingMetricsTracker
from orbit.training.optimizer import configure_adamw
from orbit.training.scheduler import build_lr_scheduler
from orbit.utilities.device import resolve_device, supports_mixed_precision
from orbit.utilities.logging import close_file_handlers, get_logger
from orbit.utilities.reproducibility import set_seed

_AMP_DTYPE_ALIASES = {
    "auto": "auto",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
    "none": "none",
}


def _resolve_amp_settings(
    device: torch.device,
    use_amp: bool,
    requested_dtype: str,
) -> Tuple[bool, Optional[torch.dtype]]:
    """Resolve AMP enablement and torch.dtype for the target execution device."""
    norm = _AMP_DTYPE_ALIASES.get((requested_dtype or "auto").strip().lower())
    if norm is None:
        raise ValueError(f"Unsupported amp_dtype: {requested_dtype!r}")
    if not use_amp or device.type != "cuda" or norm in ("none", "float32"):
        return False, None
    if norm == "auto":
        return supports_mixed_precision(device)
    if norm == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "amp_dtype='bfloat16' requested, but this CUDA device/PyTorch runtime does not support bfloat16."
            )
        return True, torch.bfloat16
    props = torch.cuda.get_device_properties(device.index or 0)
    if props.major < 7:
        raise RuntimeError(
            f"amp_dtype='float16' requires compute capability >= 7.0, got {props.major}.{props.minor}."
        )
    return True, torch.float16


def _iter_accumulation_windows(
    data_iter: Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    accum_steps: int,
) -> Iterator[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Yield consecutive gradient-accumulation windows of up to ``accum_steps`` microbatches."""
    window: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for batch in data_iter:
        window.append(batch)
        if len(window) == accum_steps:
            yield window
            window = []
    if window:
        yield window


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
    amp_dtype: str = "auto"
    num_workers: int = 0
    pin_memory: Optional[bool] = None
    val_split: float = 0.1
    eval_interval: int = 5
    max_eval_batches: Optional[int] = None
    final_full_eval: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    start_epoch: int = 0
    save_interval: int = 10
    log_interval: int = 1
    ignore_index: int = -100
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
        if self.max_eval_batches is not None and self.max_eval_batches <= 0:
            raise ValueError("max_eval_batches must be > 0 when specified")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if self.early_stopping_min_delta < 0.0:
            raise ValueError("early_stopping_min_delta must be >= 0.0")
        if self.start_epoch < 0:
            raise ValueError("start_epoch must be >= 0")
        norm_dtype = _AMP_DTYPE_ALIASES.get((self.amp_dtype or "auto").strip().lower())
        if norm_dtype is None:
            raise ValueError(f"Unsupported amp_dtype: {self.amp_dtype!r}")
        self.amp_dtype = norm_dtype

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
    amp_dtype: Optional[str] = None
    peak_gpu_memory_mb: Optional[float] = None
    interrupted: bool = False
    best_val_loss: Optional[float] = None
    best_checkpoint_path: Optional[str] = None
    stopped_early: bool = False
    stop_reason: Optional[str] = None


class ORBITTrainer:
    """Executes reproducible training, evaluation, and checkpoint resumption."""

    def __init__(
        self,
        model: ORBITModel,
        train_loader: DataLoader[Any],
        val_loader: Optional[DataLoader[Any]] = None,
        config: Optional[TrainingConfig] = None,
        tokenizer_metadata: Optional[Dict[str, Any]] = None,
        source_checkpoint_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or TrainingConfig()
        set_seed(self.config.seed)

        self.device = resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer_metadata = dict(tokenizer_metadata or {})
        self.source_checkpoint_metadata = dict(source_checkpoint_metadata or {})

        amp_enabled, amp_dtype = _resolve_amp_settings(
            self.device,
            use_amp=self.config.use_amp,
            requested_dtype=self.config.amp_dtype,
        )
        self.amp_enabled = amp_enabled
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

        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / max(1, self.config.gradient_accumulation_steps)))
        estimated_total = (
            self.config.max_steps
            if self.config.max_steps > 0
            else steps_per_epoch * max(1, self.config.epochs)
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
        self.current_epoch = self.config.start_epoch
        self.epoch_step = 0
        self.last_checkpoint_path: Optional[str] = None
        self.best_val_loss: Optional[float] = None
        self.best_checkpoint_path: Optional[str] = None
        self._patience_best_val_loss: Optional[float] = None
        self.no_improve_evals = 0

        log_path = Path(self.config.log_dir) / f"train_{self.config.training_stage}.log"
        jsonl_path = Path(self.config.log_dir) / f"metrics_{self.config.training_stage}.jsonl"
        self.logger = get_logger("orbit.trainer", log_file=log_path)
        self.metrics = TrainingMetricsTracker(log_file=jsonl_path)

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Restore model, optimizer, scheduler, step, and epoch from a verified ORBIT checkpoint."""
        verify_checkpoint_integrity(
            checkpoint_path,
            expected_config=self.model.config,
        )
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
        scaler_state = payload.experiment_metadata.get("scaler_state_dict")
        if self.scaler is not None and self.scaler.is_enabled() and isinstance(scaler_state, dict):
            self.scaler.load_state_dict(scaler_state)
        self.global_step = payload.step
        self.current_epoch = payload.epoch
        self.epoch_step = int(payload.experiment_metadata.get("epoch_step", 0))
        if payload.experiment_metadata.get("best_val_loss") is not None:
            self.best_val_loss = float(payload.experiment_metadata["best_val_loss"])
        if payload.experiment_metadata.get("patience_best_val_loss") is not None:
            self._patience_best_val_loss = float(payload.experiment_metadata["patience_best_val_loss"])
        elif self.best_val_loss is not None:
            self._patience_best_val_loss = self.best_val_loss
        if payload.experiment_metadata.get("best_checkpoint_path"):
            self.best_checkpoint_path = str(payload.experiment_metadata["best_checkpoint_path"])
        self.no_improve_evals = int(payload.experiment_metadata.get("no_improve_evals", 0))
        self.logger.info(
            f"Resumed training from '{checkpoint_path}' at step={self.global_step}, "
            f"epoch={self.current_epoch}, epoch_step={self.epoch_step}, stage={payload.training_stage}"
        )

    @torch.no_grad()
    def evaluate_with_status(self, max_batches: Optional[int] = None) -> Tuple[Optional[float], bool]:
        """Evaluate cross-entropy loss across val_loader and report whether the full val set ran."""
        if self.val_loader is None or len(self.val_loader) == 0:
            return None, False

        total_val_batches = len(self.val_loader)
        if max_batches is not None:
            batch_limit = None if max_batches <= 0 else max_batches
        else:
            batch_limit = self.config.max_eval_batches

        ignore_idx = self.config.ignore_index
        was_training = self.model.training
        self.model.eval()
        total_weighted_loss = 0.0
        total_valid_tokens = 0
        batches_seen = 0
        reached_end = True

        try:
            for batch_idx, (inputs, targets, attn_mask) in enumerate(self.val_loader):
                if batch_limit is not None and batch_idx >= batch_limit:
                    reached_end = False
                    break
                batches_seen += 1
                valid_tokens = int((targets != ignore_idx).sum().item())
                if valid_tokens <= 0:
                    continue

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                attn_mask = attn_mask.to(self.device)

                if self.amp_enabled and self.amp_dtype is not None:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                        out = self.model(
                            inputs,
                            targets=targets,
                            attention_mask=attn_mask,
                            ignore_index=ignore_idx,
                        )
                else:
                    out = self.model(
                        inputs,
                        targets=targets,
                        attention_mask=attn_mask,
                        ignore_index=ignore_idx,
                    )

                if out.loss is not None:
                    if not torch.isfinite(out.loss):
                        raise FloatingPointError(
                            f"Non-finite validation loss encountered: {out.loss.item()}"
                        )
                    total_weighted_loss += float(out.loss.item()) * valid_tokens
                    total_valid_tokens += valid_tokens
        finally:
            if was_training:
                self.model.train()

        is_complete = reached_end and (batches_seen == total_val_batches) and (total_valid_tokens > 0)
        val_loss = (total_weighted_loss / total_valid_tokens) if total_valid_tokens > 0 else None
        return val_loss, is_complete

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None) -> Optional[float]:
        """Compute exact valid-token-weighted cross-entropy loss across val_loader."""
        val_loss, _ = self.evaluate_with_status(max_batches=max_batches)
        return val_loss

    def _process_validation_result(self, val_loss: float, is_complete: bool) -> Optional[str]:
        """Update best checkpoint and early-stopping state only on complete validation passes."""
        if not is_complete:
            self.logger.warning(
                f"Incomplete validation pass at step={self.global_step}; "
                "skipping best-checkpoint update and early-stopping check."
            )
            return None

        if self.best_val_loss is None or val_loss < self.best_val_loss:
            prev_best = self.best_val_loss
            self.best_val_loss = val_loss
            best_path = self.save(tag="best")
            self.best_checkpoint_path = str(best_path)
            prev_str = f"{prev_best:.4f}" if prev_best is not None else "None"
            self.logger.info(
                f"New best validation loss at step={self.global_step}: {val_loss:.4f} (prev={prev_str}) -> {best_path}"
            )

        if self._patience_best_val_loss is None or val_loss < (
            self._patience_best_val_loss - self.config.early_stopping_min_delta
        ):
            self._patience_best_val_loss = val_loss
            self.no_improve_evals = 0
        else:
            self.no_improve_evals += 1
            if (
                self.config.early_stopping_patience > 0
                and self.no_improve_evals >= self.config.early_stopping_patience
            ):
                return (
                    f"Early stopping at step={self.global_step}: full validation loss failed to improve "
                    f"by > {self.config.early_stopping_min_delta} for {self.no_improve_evals} consecutive "
                    f"full evaluations (best_val_loss={self.best_val_loss:.6f})."
                )
        return None

    def save(self, tag: Optional[str] = None) -> Path:
        """Persist an atomic training checkpoint to checkpoint_dir."""
        ckpt_dir = Path(self.config.checkpoint_dir)
        filename = f"orbit_{self.config.training_stage}_{tag or f'step_{self.global_step}'}.pt"
        exp_meta: Dict[str, Any] = {
            "epoch_step": self.epoch_step,
            "history_len": len(self.metrics.history),
            "last_train_loss": self.metrics.history[-1].train_loss if self.metrics.history else None,
            "training_config": self.config.to_dict(),
            "best_val_loss": self.best_val_loss,
            "patience_best_val_loss": self._patience_best_val_loss,
            "best_checkpoint_path": self.best_checkpoint_path,
            "no_improve_evals": self.no_improve_evals,
        }
        if self.source_checkpoint_metadata:
            exp_meta["source_checkpoint"] = self.source_checkpoint_metadata
        if self.scaler is not None and self.scaler.is_enabled():
            exp_meta["scaler_state_dict"] = self.scaler.state_dict()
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
            experiment_metadata=exp_meta,
        )
        if tag != "best":
            self.last_checkpoint_path = str(ckpt_path)
        return ckpt_path

    def train(self, should_stop: Optional[Callable[[], bool]] = None) -> TrainingSummary:
        """Run the configured training loop with token-weighted accumulation and interrupt safety."""
        if len(self.train_loader) == 0:
            raise ValueError("train_loader has 0 batches; cannot run training.")

        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        non_blocking = self.device.type == "cuda"
        ignore_idx = self.config.ignore_index
        initial_loss: Optional[float] = None
        final_loss = float("nan")
        final_val_loss: Optional[float] = None
        max_steps = self.config.max_steps
        accum_steps = self.config.gradient_accumulation_steps

        self.logger.info(
            f"Starting {self.config.training_stage} on {self.device} "
            f"(AMP={self.amp_enabled}, dtype={self.amp_dtype}, epochs={self.config.epochs}, max_steps={max_steps})"
        )

        stop_requested = False
        interrupted = False
        stopped_early = False
        stop_reason: Optional[str] = None
        last_eval_step: Optional[int] = None
        last_eval_was_full = False
        start_epoch = self.current_epoch
        try:
            for epoch in range(start_epoch, start_epoch + max(1, self.config.epochs)):
                if epoch > start_epoch:
                    self.epoch_step = 0
                self.current_epoch = epoch
                self.optimizer.zero_grad(set_to_none=True)

                for window_batches in _iter_accumulation_windows(iter(self.train_loader), accum_steps):
                    if should_stop is not None and should_stop():
                        interrupted = True
                        stop_requested = True
                        break

                    step_start = time.perf_counter()
                    valid_counts = [
                        int((targets != ignore_idx).sum().item())
                        for _, targets, _ in window_batches
                    ]
                    total_valid_tokens = sum(valid_counts)
                    if total_valid_tokens <= 0:
                        self.logger.warning(
                            f"Skipping accumulation window at epoch={epoch + 1} with 0 valid prediction tokens."
                        )
                        continue

                    weighted_loss_sum = 0.0
                    for (inputs, targets, attn_mask), valid_count in zip(window_batches, valid_counts):
                        if valid_count <= 0:
                            continue
                        if should_stop is not None and should_stop():
                            raise KeyboardInterrupt("External stop requested mid-accumulation window")

                        inputs = inputs.to(self.device, non_blocking=non_blocking)
                        targets = targets.to(self.device, non_blocking=non_blocking)
                        attn_mask = attn_mask.to(self.device, non_blocking=non_blocking)

                        if self.amp_enabled and self.amp_dtype is not None:
                            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                                out = self.model(
                                    inputs,
                                    targets=targets,
                                    attention_mask=attn_mask,
                                    ignore_index=ignore_idx,
                                )
                                raw_loss = out.loss
                        else:
                            out = self.model(
                                inputs,
                                targets=targets,
                                attention_mask=attn_mask,
                                ignore_index=ignore_idx,
                            )
                            raw_loss = out.loss

                        assert raw_loss is not None
                        if not torch.isfinite(raw_loss):
                            raise FloatingPointError(
                                f"Non-finite training loss encountered: {raw_loss.item()}"
                            )

                        token_weight = float(valid_count) / float(total_valid_tokens)
                        loss = raw_loss * token_weight
                        weighted_loss_sum += float(raw_loss.item()) * valid_count

                        if self.scaler is not None and self.scaler.is_enabled():
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()

                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.unscale_(self.optimizer)

                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.max_grad_norm
                        ).item()
                    )
                    if not math.isfinite(grad_norm) and not (
                        self.scaler is not None and self.scaler.is_enabled()
                    ):
                        raise FloatingPointError(
                            f"Non-finite gradient norm encountered at step={self.global_step + 1}: {grad_norm}"
                        )

                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    self.epoch_step += 1

                    step_loss = weighted_loss_sum / float(total_valid_tokens)
                    if initial_loss is None:
                        initial_loss = step_loss
                    final_loss = step_loss

                    elapsed = max(time.perf_counter() - step_start, 1e-9)
                    tps = float(total_valid_tokens) / elapsed
                    lr = float(self.optimizer.param_groups[0]["lr"])

                    gpu_alloc_mb: Optional[float] = None
                    gpu_peak_mb: Optional[float] = None
                    if self.device.type == "cuda":
                        idx = self.device.index or 0
                        gpu_alloc_mb = torch.cuda.memory_allocated(idx) / (1024**2)
                        gpu_peak_mb = torch.cuda.max_memory_allocated(idx) / (1024**2)

                    val_loss: Optional[float] = None
                    val_is_complete = False
                    is_periodic_eval = (
                        self.val_loader is not None
                        and self.config.eval_interval > 0
                        and self.global_step % self.config.eval_interval == 0
                    )
                    is_target_max_step = max_steps > 0 and self.global_step >= max_steps
                    if self.val_loader is not None and self.config.final_full_eval and is_target_max_step:
                        val_loss, val_is_complete = self.evaluate_with_status(max_batches=0)
                    elif is_periodic_eval:
                        val_loss, val_is_complete = self.evaluate_with_status()

                    early_stop_msg: Optional[str] = None
                    if val_loss is not None:
                        final_val_loss = val_loss
                        last_eval_step = self.global_step
                        last_eval_was_full = val_is_complete
                        early_stop_msg = self._process_validation_result(val_loss, val_is_complete)

                    self.metrics.record(
                        step=self.global_step,
                        epoch=epoch + 1,
                        train_loss=step_loss,
                        learning_rate=lr,
                        grad_norm=grad_norm,
                        tokens_per_second=tps,
                        val_loss=val_loss,
                        gpu_memory_allocated_mb=gpu_alloc_mb,
                        gpu_memory_peak_mb=gpu_peak_mb,
                    )

                    if self.config.log_interval > 0 and self.global_step % self.config.log_interval == 0:
                        val_str = f" | val_loss={val_loss:.4f}" if val_loss is not None else ""
                        vram_str = f" | vram_peak={gpu_peak_mb:.1f}MB" if gpu_peak_mb is not None else ""
                        self.logger.info(
                            f"step={self.global_step} | epoch={epoch + 1} | loss={step_loss:.4f} "
                            f"| lr={lr:.6f} | grad_norm={grad_norm:.3f} | tok/s={tps:.1f}{val_str}{vram_str}"
                        )

                    if self.config.save_interval > 0 and self.global_step % self.config.save_interval == 0:
                        self.save()

                    if early_stop_msg is not None:
                        stopped_early = True
                        stop_reason = early_stop_msg
                        self.logger.warning(early_stop_msg)
                        stop_requested = True
                        break

                    if is_target_max_step:
                        stop_requested = True
                        break
                    if should_stop is not None and should_stop():
                        interrupted = True
                        stop_requested = True
                        break

                if stop_requested:
                    break
        except KeyboardInterrupt:
            interrupted = True
            self.optimizer.zero_grad(set_to_none=True)
            self.logger.warning(
                f"Training interrupted; discarding partial gradients and saving checkpoint at step={self.global_step}."
            )

        if interrupted:
            self.optimizer.zero_grad(set_to_none=True)
            self.save(tag="interrupted")
            self.save(tag="latest")
        elif stopped_early:
            if self.best_checkpoint_path is None and self.val_loader is not None and final_val_loss is not None:
                best_path = self.save(tag="best")
                self.best_checkpoint_path = str(best_path)
            self.save(tag="latest")
        else:
            if self.val_loader is not None and (
                (self.config.final_full_eval and (last_eval_step != self.global_step or not last_eval_was_full))
                or (final_val_loss is None)
            ):
                eval_limit = 0 if self.config.final_full_eval else None
                final_eval_val, final_eval_complete = self.evaluate_with_status(max_batches=eval_limit)
                if final_eval_val is not None:
                    final_val_loss = final_eval_val
                    self._process_validation_result(final_eval_val, final_eval_complete)
                    if self.metrics.history and self.metrics.history[-1].step == self.global_step:
                        self.metrics.history[-1].val_loss = round(float(final_eval_val), 6)
                        self.metrics.history[-1].val_perplexity = round(compute_perplexity(final_eval_val), 4)
                    self.logger.info(
                        f"Final validation at step={self.global_step}: val_loss={final_eval_val:.4f} "
                        f"(complete={final_eval_complete})"
                    )
            self.save(tag="latest")

        peak_vram_mb: Optional[float] = None
        if self.device.type == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 2)

        return TrainingSummary(
            training_stage=self.config.training_stage,
            device=str(self.device),
            amp_enabled=self.amp_enabled,
            amp_dtype=str(self.amp_dtype) if self.amp_dtype is not None else None,
            steps_completed=self.global_step,
            epochs_completed=self.current_epoch + 1,
            initial_loss=initial_loss if initial_loss is not None else float("nan"),
            final_loss=final_loss,
            final_val_loss=final_val_loss,
            last_checkpoint_path=self.last_checkpoint_path,
            history=[m.to_dict() for m in self.metrics.history],
            peak_gpu_memory_mb=peak_vram_mb,
            interrupted=interrupted,
            best_val_loss=self.best_val_loss,
            best_checkpoint_path=self.best_checkpoint_path,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
        )

    def close(self) -> None:
        """Release open file log handlers."""
        close_file_handlers(self.logger)
