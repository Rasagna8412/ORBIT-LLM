"""Dedicated Supervised Fine-Tuning (SFT) launcher for ORBIT-LLM.

Uses unpacked ``SFTDataset`` batches with assistant-only loss masking
(``ignore_index = -100`` on prompt, header, BOS, and padding tokens) while
preserving the exact unmodified decoder-only Transformer and 8K tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import (
    ORBITTrainer,
    SFTChatFormat,
    SFTDataset,
    TrainingConfig,
    create_sft_dataloader,
    evaluate_sft_by_language,
)
from orbit.training.checkpoint import find_latest_valid_checkpoint, verify_checkpoint_integrity
from orbit.training.dataloader import ResumableSeededSampler
from orbit.utilities import detect_hardware, get_memory_stats, resolve_device, set_seed


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


@dataclass
class SFTRunConfig:
    """Resolved SFT launcher configuration loaded from JSON + CLI overrides."""

    seed: int = 42
    device: str = "auto"
    model_config_path: str = "configs/model_config.json"
    tokenizer_dir: str = "checkpoints/tokenizer_production_v1"
    train_jsonl: str = r"C:\orbit_runs\sft_v1\processed\train.jsonl"
    val_jsonl: str = r"C:\orbit_runs\sft_v1\processed\val.jsonl"
    init_from_weights: Optional[str] = r"C:\orbit_runs\pretraining_v2\orbit_pretraining_best.pt"
    checkpoint_dir: str = r"C:\orbit_runs\sft_v1\checkpoints"
    log_dir: str = r"C:\orbit_runs\sft_v1\logs"
    training_stage: str = "instruction_tuning"
    chat_format: Dict[str, str] = field(
        default_factory=lambda: {
            "name": "compact_role",
            "user_prefix": "U: ",
            "assistant_prefix": "\nA:",
            "assistant_response_prefix": " ",
            "turn_separator": "\n",
        }
    )
    truncation_policy: str = "drop_trailing_turns"
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    context_length: int = 256
    shuffle: bool = True
    learning_rate: float = 3e-5
    min_learning_rate: float = 3e-6
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    epochs: int = 3
    max_steps: int = 2025
    warmup_steps: int = 150
    scheduler: str = "cosine"
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    num_workers: int = 0
    pin_memory: bool = False
    ignore_index: int = -100
    eval_interval: int = 225
    max_eval_batches: Optional[int] = None
    final_full_eval: bool = True
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.0
    save_interval: int = 675
    log_interval: int = 10

    @classmethod
    def from_json(cls, path: str | Path) -> "SFTRunConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if "betas" in raw and isinstance(raw["betas"], list):
            raw["betas"] = (float(raw["betas"][0]), float(raw["betas"][1]))
        if raw.get("max_eval_batches") == 0:
            raw["max_eval_batches"] = None
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in valid})

    def to_chat_format(self) -> SFTChatFormat:
        cf = self.chat_format or {}
        ap = str(cf.get("assistant_prefix", "\nA:"))
        default_resp_pref = "" if ap.endswith((" ", "\n", "\t")) else " "
        resp_pref = str(cf.get("assistant_response_prefix", default_resp_pref))
        return SFTChatFormat(
            name=str(cf.get("name", "compact_role")),
            user_prefix=str(cf.get("user_prefix", "U: ")),
            assistant_prefix=ap,
            assistant_response_prefix=resp_pref,
            turn_separator=str(cf.get("turn_separator", "\n")),
        )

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
            start_epoch=0,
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


def _assert_safe_sft_checkpoint_dir(ckpt_dir: Path, source_dir: Optional[Path] = None) -> None:
    """Prevent SFT runs from overwriting pretraining, tokenizer, config, or source directories."""
    resolved = ckpt_dir.resolve()
    protected = {
        (PROJECT_ROOT / "checkpoints").resolve(),
        (PROJECT_ROOT / "checkpoints" / "tokenizer_production_v1").resolve(),
        (PROJECT_ROOT / "checkpoints" / "tokenizer_smoke").resolve(),
        (PROJECT_ROOT / "configs").resolve(),
        (PROJECT_ROOT / "data").resolve(),
        Path(r"C:\orbit_runs\pretraining_v1").resolve(),
        Path(r"C:\orbit_runs\pretraining_v2").resolve(),
    }
    if source_dir is not None:
        protected.add(source_dir.resolve())
    if resolved in protected or any(p in resolved.parents for p in protected):
        raise ValueError(
            f"Refusing protected SFT checkpoint directory '{resolved}'. "
            "Use an isolated directory (e.g. C:\\orbit_runs\\sft_v1\\checkpoints)."
        )


def launch_sft(
    cfg: SFTRunConfig,
    resume: bool = False,
    resume_from: Optional[str | Path] = None,
    preflight_only: bool = False,
    init_weights_explicit: bool = False,
) -> Dict[str, Any]:
    """Validate SFT setup and optionally run instruction-tuning via ORBITTrainer."""
    if resume_from is not None and init_weights_explicit:
        raise ValueError("Cannot combine explicit --resume-from and --init-from-weights.")
    if cfg.training_stage not in {"fine_tuning", "instruction_tuning"}:
        raise ValueError(f"SFT training_stage must be 'instruction_tuning' or 'fine_tuning', got {cfg.training_stage!r}")

    model_cfg_path = _resolve_path(cfg.model_config_path)
    tokenizer_dir = _resolve_path(cfg.tokenizer_dir)
    train_jsonl = _resolve_path(cfg.train_jsonl)
    val_jsonl = _resolve_path(cfg.val_jsonl)
    ckpt_dir = _resolve_path(cfg.checkpoint_dir)
    log_dir = _resolve_path(cfg.log_dir)
    init_weights_path: Optional[Path] = _resolve_path(cfg.init_from_weights) if cfg.init_from_weights else None

    _assert_safe_sft_checkpoint_dir(
        ckpt_dir,
        source_dir=(init_weights_path.parent if init_weights_path is not None else None),
    )

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    hw = detect_hardware()

    model_cfg = ORBITConfig.from_json(model_cfg_path)
    if cfg.context_length != model_cfg.context_length:
        raise ValueError(
            f"SFT context_length ({cfg.context_length}) must match model_config ({model_cfg.context_length})."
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
    ):
        raise ValueError("Special token IDs between production tokenizer and model_config do not match.")

    chat_fmt = cfg.to_chat_format()
    train_ds = SFTDataset(
        train_jsonl,
        tokenizer=tokenizer,
        context_length=cfg.context_length,
        chat_format=chat_fmt,
        ignore_index=cfg.ignore_index,
        truncation_policy=cfg.truncation_policy,
    )
    val_ds = SFTDataset(
        val_jsonl,
        tokenizer=tokenizer,
        context_length=cfg.context_length,
        chat_format=chat_fmt,
        ignore_index=cfg.ignore_index,
        truncation_policy=cfg.truncation_policy,
    )
    if len(train_ds) == 0:
        raise ValueError(f"SFT training dataset '{train_jsonl}' produced 0 valid examples.")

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
        source_ckpt_metadata = {
            "mode": "sft_init_from_weights",
            "source_path": str(init_weights_path),
            "source_sha256": _sha256_file(init_weights_path),
            "source_step": init_weights_payload.step,
            "source_epoch": init_weights_payload.epoch,
            "source_training_stage": init_weights_payload.training_stage,
        }
    elif resume_payload is not None and isinstance(
        resume_payload.experiment_metadata.get("source_checkpoint"), dict
    ):
        source_ckpt_metadata = dict(resume_payload.experiment_metadata["source_checkpoint"])

    run_snapshot = {
        "phase": "phase28_sft_launcher",
        "dataset_class": "SFTDataset",
        "packed_sequences_used": False,
        "resolved_device": str(device),
        "hardware": hw.to_dict(),
        "model_config": model_cfg.to_dict(),
        "tokenizer_metadata": tokenizer.metadata(),
        "chat_format": chat_fmt.to_dict(),
        "sft_config": cfg.to_dict(),
        "source_checkpoint_provenance": source_ckpt_metadata,
        "datasets": {
            "train_jsonl": str(train_jsonl),
            "train_examples": len(train_ds),
            "train_skipped": train_ds.skipped_count,
            "train_supervised_tokens": train_ds.total_supervised_tokens,
            "train_eos_targets": train_ds.total_eos_targets,
            "train_by_language": {lg: len(idxs) for lg, idxs in sorted(train_ds.language_indices().items())},
            "val_jsonl": str(val_jsonl),
            "val_examples": len(val_ds),
            "val_skipped": val_ds.skipped_count,
            "val_supervised_tokens": val_ds.total_supervised_tokens,
            "val_eos_targets": val_ds.total_eos_targets,
            "val_by_language": {lg: len(idxs) for lg, idxs in sorted(val_ds.language_indices().items())},
        },
        "resume_checkpoint": str(resume_ckpt_path) if resume_ckpt_path is not None else None,
        "preflight_only": preflight_only,
    }

    if preflight_only:
        return {"status": "preflight_ok", "run_config": run_snapshot}

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "sft_run_config.json").write_text(json.dumps(run_snapshot, indent=2), encoding="utf-8")

    start_epoch = 0
    skip_samples = 0
    remaining_epochs: Optional[int] = None
    if resume_payload is not None:
        start_epoch = resume_payload.epoch
        prev_epoch_step = int(resume_payload.experiment_metadata.get("epoch_step", 0))
        skip_samples = prev_epoch_step * cfg.batch_size * cfg.gradient_accumulation_steps
        if skip_samples >= len(train_ds):
            start_epoch += 1
            skip_samples = 0
        if start_epoch < max(1, cfg.epochs):
            remaining_epochs = max(1, cfg.epochs - start_epoch)

    train_sampler = ResumableSeededSampler(
        data_source_len=len(train_ds),
        seed=cfg.seed,
        shuffle=cfg.shuffle,
        start_epoch=start_epoch,
        skip_samples=skip_samples,
    )
    train_loader = create_sft_dataloader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=train_sampler,
        pad_token_id=model_cfg.pad_token_id,
        ignore_index=cfg.ignore_index,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
    )
    val_loader = create_sft_dataloader(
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

    trainer_cfg = cfg.to_training_config(
        resolved_ckpt_dir=ckpt_dir,
        resolved_log_dir=log_dir,
        epochs_override=remaining_epochs,
    )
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

    stop_event = threading.Event()
    is_main = threading.current_thread() is threading.main_thread()
    prev_int = signal.getsignal(signal.SIGINT)
    if is_main:
        signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    try:
        t0 = time.perf_counter()
        summary = trainer.train(should_stop=stop_event.is_set)
        elapsed_sec = round(time.perf_counter() - t0, 3)
        per_lang_val = evaluate_sft_by_language(
            model=trainer.model,
            dataset=val_ds,
            batch_size=cfg.batch_size,
            device=trainer.device,
            ignore_index=cfg.ignore_index,
        )
        final_report = {
            "status": "interrupted" if summary.interrupted else ("early_stopped" if summary.stopped_early else "completed"),
            "training_stage": summary.training_stage,
            "steps_completed": summary.steps_completed,
            "epochs_completed": summary.epochs_completed,
            "initial_loss": summary.initial_loss,
            "final_loss": summary.final_loss,
            "final_val_loss": summary.final_val_loss,
            "best_val_loss": summary.best_val_loss,
            "best_checkpoint_path": summary.best_checkpoint_path,
            "last_checkpoint_path": summary.last_checkpoint_path,
            "per_language_val": per_lang_val,
            "peak_gpu_memory_mb": summary.peak_gpu_memory_mb,
            "elapsed_seconds": elapsed_sec,
            "memory_after": get_memory_stats(device),
        }
        (log_dir / "sft_last_summary.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
        return final_report
    finally:
        if is_main:
            signal.signal(signal.SIGINT, prev_int)
        trainer.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ORBIT-LLM Supervised Fine-Tuning (SFT) launcher.")
    p.add_argument("--config", default="configs/sft_config.json", help="Path to sft_config.json.")
    p.add_argument("--train-jsonl", default=None)
    p.add_argument("--val-jsonl", default=None)
    p.add_argument("--init-from-weights", default=None)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--amp-dtype", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from", default=None)
    p.add_argument("--preflight-only", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = SFTRunConfig.from_json(_resolve_path(args.config))
    for field_name, arg_val in [
        ("train_jsonl", args.train_jsonl),
        ("val_jsonl", args.val_jsonl),
        ("init_from_weights", args.init_from_weights),
        ("checkpoint_dir", args.checkpoint_dir),
        ("log_dir", args.log_dir),
        ("batch_size", args.batch_size),
        ("gradient_accumulation_steps", args.grad_accum),
        ("learning_rate", args.learning_rate),
        ("epochs", args.epochs),
        ("max_steps", args.max_steps),
        ("warmup_steps", args.warmup_steps),
        ("device", args.device),
        ("amp_dtype", args.amp_dtype),
    ]:
        if arg_val is not None:
            setattr(cfg, field_name, arg_val)
    if args.no_amp:
        cfg.use_amp = False

    res = launch_sft(
        cfg,
        resume=args.resume,
        resume_from=args.resume_from,
        preflight_only=args.preflight_only,
        init_weights_explicit=(args.init_from_weights is not None),
    )
    print(json.dumps(res, indent=2))
    return 130 if res.get("status") == "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())
