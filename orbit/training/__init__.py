"""Training infrastructure package for ORBIT-LLM."""

from orbit.training.checkpoint import (
    ORBIT_CHECKPOINT_FORMAT,
    TRAINING_STAGES,
    CheckpointPayload,
    find_latest_valid_checkpoint,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from orbit.training.dataloader import collate_lm_batch, create_dataloader
from orbit.training.dataset import TextCorpusDataset, TokenizedDataset, train_val_split_tokens
from orbit.training.loss import (
    compute_cross_entropy_loss,
    compute_perplexity,
    shift_tokens_for_causal_lm,
)
from orbit.training.metrics import TrainingMetricsTracker
from orbit.training.optimizer import configure_adamw
from orbit.training.scheduler import build_lr_scheduler
from orbit.training.sft_dataset import (
    COMPACT_ROLE_FORMAT,
    SFTChatFormat,
    SFTDataset,
    collate_sft_batch,
    create_sft_dataloader,
    encode_inference_turns,
    encode_sft_turns,
    evaluate_sft_by_language,
    group_aware_sft_split,
    normalize_sft_turns,
)
from orbit.training.trainer import ORBITTrainer, TrainingConfig, TrainingSummary

__all__ = [
    "CheckpointPayload",
    "ORBITTrainer",
    "ORBIT_CHECKPOINT_FORMAT",
    "TRAINING_STAGES",
    "TextCorpusDataset",
    "TokenizedDataset",
    "TrainingConfig",
    "TrainingMetricsTracker",
    "TrainingSummary",
    "build_lr_scheduler",
    "collate_lm_batch",
    "compute_cross_entropy_loss",
    "compute_perplexity",
    "configure_adamw",
    "create_dataloader",
    "find_latest_valid_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
    "shift_tokens_for_causal_lm",
    "COMPACT_ROLE_FORMAT",
    "SFTChatFormat",
    "SFTDataset",
    "collate_sft_batch",
    "create_sft_dataloader",
    "encode_inference_turns",
    "encode_sft_turns",
    "evaluate_sft_by_language",
    "group_aware_sft_split",
    "normalize_sft_turns",
    "train_val_split_tokens",
    "verify_checkpoint_integrity",
]
