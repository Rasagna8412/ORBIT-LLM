"""Dedicated Phase 15 multilingual pretraining launcher for ORBIT-LLM v0.1.

Exclusively loads document-aligned memmap shards via ``DocumentMemmapDataset``
to preserve strict document-boundary isolation under ORBIT's 2D causal/padding
attention mask. Never uses ``MultiShardMemmapDataset`` or packed sequences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.storage import DocumentMemmapDataset
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import ORBITTrainer, TrainingConfig, create_dataloader
from orbit.training.checkpoint import find_latest_valid_checkpoint, verify_checkpoint_integrity
from orbit.training.dataloader import ResumableSeededSampler
from orbit.utilities import detect_hardware, get_memory_stats, resolve_device, set_seed


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


@dataclass
class PretrainingRunConfig:
    """Resolved pretraining launcher configuration loaded from JSON + CLI overrides."""

    seed: int = 42
    device: str = "auto"
    model_config_path: str = "configs/model_config.json"
    tokenizer_dir: str = "checkpoints/tokenizer_production_v1"
    train_data_dir: str = "data/tokenized/training"
    val_data_dir: str = "data/tokenized/validation"
    checkpoint_dir: str = "checkpoints/pretraining_v1"
    log_dir: str = "logs/pretraining_v1"
    training_stage: str = "pretraining"
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    context_length: int = 256
    stride: int = 256
    shuffle: bool = True
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    epochs: int = 1
    max_steps: int = 5000
    warmup_steps: int = 250
    scheduler: str = "cosine"
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    num_workers: int = 0
    pin_memory: bool = True
    ignore_index: int = -100
    eval_interval: int = 250
    max_eval_batches: Optional[int] = 128
    final_full_eval: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    start_epoch: int = 0
    init_from_weights: Optional[str] = None
    save_interval: int = 250
    log_interval: int = 10

    @classmethod
    def from_json(cls, path: str | Path) -> "PretrainingRunConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "betas" in raw and isinstance(raw["betas"], list):
            raw["betas"] = (float(raw["betas"][0]), float(raw["betas"][1]))
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in valid})

    def to_training_config(
        self,
        resolved_ckpt_dir: Path,
        resolved_log_dir: Path,
        epochs_override: Optional[int] = None,
    ) -> TrainingConfig:
        return TrainingConfig(
            seed=self.seed,
            device=self.device,
            batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            min_learning_rate=self.min_learning_rate,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            max_grad_norm=self.max_grad_norm,
            epochs=epochs_override if epochs_override is not None else self.epochs,
            max_steps=self.max_steps,
            warmup_steps=self.warmup_steps,
            scheduler=self.scheduler,
            use_amp=self.use_amp,
            amp_dtype=self.amp_dtype,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            val_split=0.0,
            eval_interval=self.eval_interval,
            max_eval_batches=self.max_eval_batches,
            final_full_eval=self.final_full_eval,
            early_stopping_patience=self.early_stopping_patience,
            early_stopping_min_delta=self.early_stopping_min_delta,
            start_epoch=self.start_epoch,
            save_interval=self.save_interval,
            log_interval=self.log_interval,
            ignore_index=self.ignore_index,
            checkpoint_dir=str(resolved_ckpt_dir),
            log_dir=str(resolved_log_dir),
            training_stage=self.training_stage,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _assert_safe_checkpoint_dir(
    ckpt_dir: Path,
    protected_source_dir: Optional[Path] = None,
) -> None:
    """Prevent pretraining runs from overwriting baseline/tokenizer, Phase 17, or source directories."""
    resolved = ckpt_dir.resolve()
    protected_exact = {
        (PROJECT_ROOT / "checkpoints").resolve(),
        (PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1").resolve(),
        (PROJECT_ROOT / "checkpoints" / "tokenizer_smoke").resolve(),
        (PROJECT_ROOT / "configs").resolve(),
        (PROJECT_ROOT / "data").resolve(),
        Path(r"C:\orbit_runs\pretraining_v1").resolve(),
    }
    if protected_source_dir is not None:
        protected_exact.add(protected_source_dir.resolve())
    protected_parents = [
        (PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1").resolve(),
        (PROJECT_ROOT / "checkpoints" / "tokenizer_smoke").resolve(),
        (PROJECT_ROOT / "configs").resolve(),
        (PROJECT_ROOT / "data").resolve(),
        Path(r"C:\orbit_runs\pretraining_v1").resolve(),
    ]
    if resolved in protected_exact or any(parent in resolved.parents for parent in protected_parents):
        raise ValueError(
            f"Refusing protected checkpoint directory '{resolved}'. "
            "Use a dedicated pretraining subdirectory (e.g. 'C:\\orbit_runs\\pretraining_v2') or temporary directory."
        )


def _validate_memmap_metadata(
    data_dir: Path,
    expected_vocab_size: int,
    expected_pad_id: int,
    expected_bos_id: int,
    expected_eos_id: int,
) -> List[Dict[str, Any]]:
    """Verify binary memmap shards and .idx.npy document boundaries before training."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Tokenized shard directory not found: {data_dir}")
    bins = sorted(data_dir.glob("*.bin"))
    if not bins:
        raise FileNotFoundError(f"No .bin shards found in {data_dir}")
    metas: List[Dict[str, Any]] = []
    for bp in bins:
        meta_path = bp.with_suffix(".meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing memmap metadata file: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        idx_name = meta.get("idx_file") or f"{bp.stem}.idx.npy"
        idx_path = bp.parent / idx_name
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing document index file '{idx_path}' required by DocumentMemmapDataset")
        if int(meta["vocab_size"]) != expected_vocab_size:
            raise ValueError(
                f"Shard '{bp.name}' vocab_size={meta['vocab_size']} mismatches model vocab_size={expected_vocab_size}"
            )
        if "pad_token_id" in meta and int(meta["pad_token_id"]) != expected_pad_id:
            raise ValueError(f"Shard '{bp.name}' pad_token_id mismatch: {meta['pad_token_id']} != {expected_pad_id}")
        if "bos_token_id" in meta and int(meta["bos_token_id"]) != expected_bos_id:
            raise ValueError(f"Shard '{bp.name}' bos_token_id mismatch: {meta['bos_token_id']} != {expected_bos_id}")
        if "eos_token_id" in meta and int(meta["eos_token_id"]) != expected_eos_id:
            raise ValueError(f"Shard '{bp.name}' eos_token_id mismatch: {meta['eos_token_id']} != {expected_eos_id}")
        metas.append(meta)
    return metas


def launch_pretraining(
    cfg: PretrainingRunConfig,
    resume: bool = False,
    resume_from: Optional[str | Path] = None,
    preflight_only: bool = False,
    init_weights_explicit: bool = False,
) -> Dict[str, Any]:
    """Execute compatibility checks and launch ORBIT-LLM document-aligned pretraining."""
    if resume_from is not None and init_weights_explicit:
        raise ValueError("Cannot combine explicit --resume-from and --init-from-weights.")
    if cfg.start_epoch < 0:
        raise ValueError(f"start_epoch must be >= 0, got {cfg.start_epoch}")

    model_cfg_path = _resolve_path(cfg.model_config_path)
    tokenizer_dir = _resolve_path(cfg.tokenizer_dir)
    train_data_dir = _resolve_path(cfg.train_data_dir)
    val_data_dir = _resolve_path(cfg.val_data_dir)
    ckpt_dir = _resolve_path(cfg.checkpoint_dir)
    log_dir = _resolve_path(cfg.log_dir)

    init_weights_path: Optional[Path] = (
        _resolve_path(cfg.init_from_weights) if cfg.init_from_weights else None
    )
    _assert_safe_checkpoint_dir(
        ckpt_dir,
        protected_source_dir=(init_weights_path.parent if init_weights_path is not None else None),
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    if not preflight_only:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    hw = detect_hardware()

    model_cfg = ORBITConfig.from_json(model_cfg_path)
    if cfg.context_length != model_cfg.context_length:
        raise ValueError(
            f"Config context_length ({cfg.context_length}) must match model_config ({model_cfg.context_length}) "
            "to preserve architecture without silent resizing."
        )

    tokenizer = ORBITTokenizer.load(tokenizer_dir)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) != model vocab_size ({model_cfg.vocab_size})"
        )
    if (
        tokenizer.pad_token_id != model_cfg.pad_token_id
        or tokenizer.bos_token_id != model_cfg.bos_token_id
        or tokenizer.eos_token_id != model_cfg.eos_token_id
        or tokenizer.unk_token_id != model_cfg.unk_token_id
    ):
        raise ValueError("Special token IDs between production tokenizer and model_config do not match.")

    train_metas = _validate_memmap_metadata(
        train_data_dir,
        expected_vocab_size=model_cfg.vocab_size,
        expected_pad_id=model_cfg.pad_token_id,
        expected_bos_id=model_cfg.bos_token_id,
        expected_eos_id=model_cfg.eos_token_id,
    )
    val_metas = _validate_memmap_metadata(
        val_data_dir,
        expected_vocab_size=model_cfg.vocab_size,
        expected_pad_id=model_cfg.pad_token_id,
        expected_bos_id=model_cfg.bos_token_id,
        expected_eos_id=model_cfg.eos_token_id,
    )

    resume_ckpt_path: Optional[Path] = None
    resume_payload = None
    if resume_from is not None:
        cand = _resolve_path(resume_from)
        resume_payload = verify_checkpoint_integrity(cand, expected_config=model_cfg)
        resume_ckpt_path = cand
    elif resume:
        found = find_latest_valid_checkpoint(
            ckpt_dir,
            training_stage=cfg.training_stage,
            expected_config=model_cfg,
        )
        if found is not None:
            resume_payload = verify_checkpoint_integrity(found, expected_config=model_cfg)
            resume_ckpt_path = found

    init_weights_payload = None
    source_ckpt_metadata: Optional[Dict[str, Any]] = None
    if resume_ckpt_path is None and init_weights_path is not None:
        init_weights_payload = verify_checkpoint_integrity(init_weights_path, expected_config=model_cfg)
        src_tok_vocab = init_weights_payload.tokenizer_metadata.get("vocab_size")
        if src_tok_vocab is not None and int(src_tok_vocab) != tokenizer.vocab_size:
            raise ValueError(
                f"Source checkpoint tokenizer vocab_size ({src_tok_vocab}) != target tokenizer ({tokenizer.vocab_size})"
            )
        source_ckpt_metadata = {
            "mode": "init_from_weights_only",
            "source_path": str(init_weights_path),
            "source_sha256": _sha256_file(init_weights_path),
            "source_step": init_weights_payload.step,
            "source_epoch": init_weights_payload.epoch,
            "source_training_stage": init_weights_payload.training_stage,
            "source_parameter_count": init_weights_payload.experiment_metadata.get("parameter_count"),
            "source_last_train_loss": init_weights_payload.experiment_metadata.get("last_train_loss"),
            "source_tokenizer_metadata": dict(init_weights_payload.tokenizer_metadata),
            "stage2_start_epoch": cfg.start_epoch,
            "old_optimizer_loaded": False,
            "old_scheduler_loaded": False,
        }
    elif resume_payload is not None and isinstance(
        resume_payload.experiment_metadata.get("source_checkpoint"), dict
    ):
        source_ckpt_metadata = dict(resume_payload.experiment_metadata["source_checkpoint"])

    train_ds: Optional[DocumentMemmapDataset] = None
    val_ds: Optional[DocumentMemmapDataset] = None
    trainer: Optional[ORBITTrainer] = None

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: Any) -> None:
        if stop_event.is_set():
            raise KeyboardInterrupt(f"Repeated signal {signum}; aborting immediately")
        stop_event.set()
        print(
            f"\n[pretrain] Signal {signum} received; saving clean checkpoint at step boundary...",
            flush=True,
        )

    try:
        train_ds = DocumentMemmapDataset(
            train_data_dir,
            context_length=cfg.context_length,
            stride=cfg.stride,
        )
        val_ds = DocumentMemmapDataset(
            val_data_dir,
            context_length=cfg.context_length,
            stride=cfg.context_length,
        )

        start_epoch = cfg.start_epoch
        skip_samples = 0
        epoch_wrapped_on_resume = False
        remaining_epochs: Optional[int] = None
        if resume_payload is not None:
            start_epoch = resume_payload.epoch
            prev_epoch_step = int(resume_payload.experiment_metadata.get("epoch_step", 0))
            samples_per_step = cfg.batch_size * cfg.gradient_accumulation_steps
            skip_samples = prev_epoch_step * samples_per_step
            if skip_samples >= len(train_ds):
                start_epoch += 1
                skip_samples = 0
                epoch_wrapped_on_resume = True
            target_end_epoch = cfg.start_epoch + max(1, cfg.epochs)
            if start_epoch < target_end_epoch:
                remaining_epochs = max(1, target_end_epoch - start_epoch)

        train_sampler = ResumableSeededSampler(
            data_source_len=len(train_ds),
            seed=cfg.seed,
            shuffle=cfg.shuffle,
            start_epoch=start_epoch,
            skip_samples=skip_samples,
        )

        train_loader = create_dataloader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            sampler=train_sampler,
            pad_token_id=model_cfg.pad_token_id,
            ignore_index=cfg.ignore_index,
            num_workers=cfg.num_workers,
            pin_memory=(cfg.pin_memory and device.type == "cuda"),
        )
        val_loader = create_dataloader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            pad_token_id=model_cfg.pad_token_id,
            ignore_index=cfg.ignore_index,
            num_workers=cfg.num_workers,
            pin_memory=(cfg.pin_memory and device.type == "cuda"),
        )

        set_seed(cfg.seed)
        model = ORBITModel(model_cfg)
        if init_weights_payload is not None:
            model.load_state_dict(init_weights_payload.model_state_dict)
        param_summary = model.parameter_summary()

        trainer_cfg = cfg.to_training_config(
            resolved_ckpt_dir=ckpt_dir,
            resolved_log_dir=log_dir,
            epochs_override=remaining_epochs,
        )
        run_snapshot = {
            "phase": "phase_22_stage2_pretraining" if init_weights_path is not None else "phase_15_pretraining",
            "dataset_class": "DocumentMemmapDataset",
            "packed_sequences_used": False,
            "resolved_device": str(device),
            "hardware": hw.to_dict(),
            "model_config": model_cfg.to_dict(),
            "parameter_summary": param_summary,
            "tokenizer_metadata": tokenizer.metadata(),
            "training_config": trainer_cfg.to_dict(),
            "launcher_config": cfg.to_dict(),
            "source_checkpoint_provenance": source_ckpt_metadata,
            "effective_start_epoch": start_epoch,
            "datasets": {
                "training_dir": str(train_data_dir),
                "training_shards": len(train_metas),
                "training_documents": train_ds.total_documents,
                "training_tokens": train_ds.total_tokens,
                "training_windows": len(train_ds),
                "validation_dir": str(val_data_dir),
                "validation_shards": len(val_metas),
                "validation_documents": val_ds.total_documents,
                "validation_tokens": val_ds.total_tokens,
                "validation_windows": len(val_ds),
            },
            "resume_checkpoint": str(resume_ckpt_path) if resume_ckpt_path is not None else None,
            "preflight_only": preflight_only,
            "started_at": time.time(),
        }
        (log_dir / "pretrain_run_config.json").write_text(
            json.dumps(run_snapshot, indent=2),
            encoding="utf-8",
        )

        if preflight_only:
            return {
                "status": "preflight_ok",
                "run_config": run_snapshot,
            }

        trainer = ORBITTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trainer_cfg,
            tokenizer_metadata=tokenizer.metadata(),
            source_checkpoint_metadata=source_ckpt_metadata,
        )
        if resume_ckpt_path is not None:
            trainer.resume_from_checkpoint(resume_ckpt_path)
            if epoch_wrapped_on_resume:
                trainer.current_epoch = start_epoch
                trainer.epoch_step = 0
            if trainer_cfg.max_steps > 0 and trainer.global_step >= trainer_cfg.max_steps:
                trainer.logger.info(
                    f"Checkpoint already at step={trainer.global_step} >= max_steps={trainer_cfg.max_steps}; exiting."
                )
                return {
                    "status": "already_at_max_steps",
                    "steps_completed": trainer.global_step,
                    "interrupted": False,
                    "last_checkpoint_path": str(resume_ckpt_path),
                    "memory_after": get_memory_stats(device),
                }

        if is_main_thread:
            signal.signal(signal.SIGINT, _handle_signal)
            if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, _handle_signal)

        t0 = time.perf_counter()
        summary = trainer.train(should_stop=stop_event.is_set)
        elapsed_sec = round(time.perf_counter() - t0, 3)

        final_report = {
            "status": (
                "interrupted"
                if summary.interrupted
                else ("early_stopped" if summary.stopped_early else "completed")
            ),
            "training_stage": summary.training_stage,
            "device": summary.device,
            "amp_enabled": summary.amp_enabled,
            "amp_dtype": summary.amp_dtype,
            "steps_completed": summary.steps_completed,
            "epochs_completed": summary.epochs_completed,
            "start_epoch": start_epoch,
            "initial_loss": summary.initial_loss,
            "final_loss": summary.final_loss,
            "final_val_loss": summary.final_val_loss,
            "best_val_loss": summary.best_val_loss,
            "best_checkpoint_path": summary.best_checkpoint_path,
            "stopped_early": summary.stopped_early,
            "stop_reason": summary.stop_reason,
            "interrupted": summary.interrupted,
            "last_checkpoint_path": summary.last_checkpoint_path,
            "peak_gpu_memory_mb": summary.peak_gpu_memory_mb,
            "elapsed_seconds": elapsed_sec,
            "source_checkpoint_provenance": source_ckpt_metadata,
            "memory_after": get_memory_stats(device),
        }
        (log_dir / "pretrain_last_summary.json").write_text(
            json.dumps(final_report, indent=2),
            encoding="utf-8",
        )
        return final_report
    finally:
        if is_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if trainer is not None:
            trainer.close()
        if train_ds is not None:
            train_ds.close()
        if val_ds is not None:
            val_ds.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ORBIT-LLM Phase 15 dedicated document-aligned pretraining launcher."
    )
    parser.add_argument("--config", default="configs/pretraining_config.json", help="Pretraining JSON config path.")
    parser.add_argument("--model-config", default=None, help="Override model_config.json path.")
    parser.add_argument("--tokenizer-dir", default=None, help="Override production tokenizer directory.")
    parser.add_argument("--train-data-dir", default=None, help="Override tokenized training shard directory.")
    parser.add_argument("--val-data-dir", default=None, help="Override tokenized validation shard directory.")
    parser.add_argument("--checkpoint-dir", default=None, help="Output directory for pretraining checkpoints.")
    parser.add_argument("--log-dir", default=None, help="Output directory for logs and JSONL metrics.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--min-learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Cap validation batches per eval (use 0 for full validation set).",
    )
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp-dtype", default=None, help="AMP dtype: bfloat16, float16, auto, or float32.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable seeded training window shuffling.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--init-from-weights", default=None, help="Load model weights only with fresh optimizer/scheduler.")
    parser.add_argument("--start-epoch", type=int, default=None, help="Initial epoch index (for Stage-2 deterministic sampler).")
    parser.add_argument("--final-full-eval", action="store_true", help="Force full validation pass on the final training step.")
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Consecutive full evals without improvement before stopping (0=off).")
    parser.add_argument("--early-stopping-min-delta", type=float, default=None, help="Minimum validation loss decrease to reset early stopping.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest valid checkpoint in checkpoint_dir.")
    parser.add_argument("--resume-from", default=None, help="Resume from explicit checkpoint file path.")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run tokenizer/memmap/config/hardware checks and exit without training.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = PretrainingRunConfig.from_json(_resolve_path(args.config))

    overrides = {
        "model_config_path": args.model_config,
        "tokenizer_dir": args.tokenizer_dir,
        "train_data_dir": args.train_data_dir,
        "val_data_dir": args.val_data_dir,
        "checkpoint_dir": args.checkpoint_dir,
        "log_dir": args.log_dir,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "context_length": args.context_length,
        "learning_rate": args.learning_rate,
        "min_learning_rate": args.min_learning_rate,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "eval_interval": args.eval_interval,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
        "seed": args.seed,
        "device": args.device,
        "amp_dtype": args.amp_dtype,
        "num_workers": args.num_workers,
        "init_from_weights": args.init_from_weights,
        "start_epoch": args.start_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)

    if args.max_eval_batches is not None:
        cfg.max_eval_batches = None if args.max_eval_batches <= 0 else args.max_eval_batches
    if args.final_full_eval:
        cfg.final_full_eval = True
    if args.no_amp:
        cfg.use_amp = False
    if args.no_shuffle:
        cfg.shuffle = False
    if args.no_pin_memory:
        cfg.pin_memory = False

    result = launch_pretraining(
        cfg,
        resume=args.resume,
        resume_from=args.resume_from,
        preflight_only=args.preflight_only,
        init_weights_explicit=(args.init_from_weights is not None),
    )
    print(json.dumps(result, indent=2))
    if result.get("interrupted"):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
