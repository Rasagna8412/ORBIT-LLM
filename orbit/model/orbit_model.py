"""ORBIT-LLM decoder-only autoregressive Transformer model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit.model.embeddings import TokenEmbedding
from orbit.model.initialization import initialize_orbit_weights
from orbit.model.normalization import build_norm
from orbit.model.positional_encoding import build_positional_encoding
from orbit.model.transformer_block import TransformerBlock
from orbit.utilities.validation import validate_model_config


@dataclass
class ORBITConfig:
    """Configuration for the ORBIT decoder-only Transformer."""

    model_name: str = "ORBIT-LLM"
    version: str = "0.1"
    vocab_size: int = 8000
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    context_length: int = 256
    d_ff: int = 1536
    dropout: float = 0.1
    activation: str = "gelu"
    normalization: str = "layernorm"
    norm_eps: float = 1e-5
    positional_encoding: str = "learned"
    bias: bool = True
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    pad_token_id: Optional[int] = 0
    bos_token_id: Optional[int] = 1
    eos_token_id: Optional[int] = 2
    unk_token_id: Optional[int] = 3

    def __post_init__(self) -> None:
        validate_model_config(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ORBITConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "ORBITConfig":
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class ModelOutput:
    """Structured output returned by ORBITModel.forward()."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    attention_weights: Optional[List[torch.Tensor]] = None


class ORBITModel(nn.Module):
    """Independently implemented decoder-only Transformer language model."""

    def __init__(self, config: ORBITConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model)
        self.positional_encoding = build_positional_encoding(
            kind=config.positional_encoding,
            context_length=config.context_length,
            d_model=config.d_model,
        )
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    context_length=config.context_length,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                    normalization=config.normalization,
                    norm_eps=config.norm_eps,
                    bias=config.bias,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = build_norm(
            kind=config.normalization,
            d_model=config.d_model,
            eps=config.norm_eps,
            bias=config.bias,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.embedding.weight

        initialize_orbit_weights(
            self,
            n_layers=config.n_layers,
            init_std=config.init_std,
            tie_word_embeddings=config.tie_word_embeddings,
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count exact unique parameters (respecting weight tying)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def parameter_summary(self) -> Dict[str, Any]:
        """Return a breakdown of unique parameter counts by component."""
        def _unique_count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters())

        tok_params = _unique_count(self.token_embedding)
        pos_params = _unique_count(self.positional_encoding)
        blocks_params = _unique_count(self.blocks)
        norm_params = _unique_count(self.final_norm)
        lm_head_params = 0 if self.config.tie_word_embeddings else _unique_count(self.lm_head)
        total = self.count_parameters(trainable_only=False)
        trainable = self.count_parameters(trainable_only=True)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "tied_word_embeddings": self.config.tie_word_embeddings,
            "breakdown": {
                "token_embedding": tok_params,
                "positional_encoding": pos_params,
                "transformer_blocks": blocks_params,
                "final_norm": norm_params,
                "lm_head_untied": lm_head_params,
            },
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        return_attention_weights: bool = False,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected input_ids with shape (batch_size, seq_len), got {tuple(input_ids.shape)}"
            )

        bsz, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("input_ids sequence length must be > 0.")
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds configured context_length ({self.config.context_length})."
            )

        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.positional_encoding(seq_len, device=input_ids.device)
        x = self.emb_dropout(tok_emb + pos_emb)

        collected_attn: Optional[List[torch.Tensor]] = [] if return_attention_weights else None
        for block in self.blocks:
            x, attn_w = block(
                x,
                attention_mask=attention_mask,
                return_attention_weights=return_attention_weights,
            )
            if collected_attn is not None and attn_w is not None:
                collected_attn.append(attn_w)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if targets.shape != (bsz, seq_len):
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match input_ids shape {(bsz, seq_len)}"
                )
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1).long(),
                ignore_index=ignore_index,
            )

        return ModelOutput(logits=logits, loss=loss, attention_weights=collected_attn)
