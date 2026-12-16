"""Autoregressive token generation loop for ORBITModel."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch

from orbit.generation.sampler import VALID_STRATEGIES, sample_next_token
from orbit.model.orbit_model import ORBITModel


@dataclass
class GenerationConfig:
    """Parameters controlling autoregressive generation."""

    max_new_tokens: int = 64
    strategy: str = "top_p"
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    seed: Optional[int] = None
    stop_on_eos: bool = True
    truncate_prompt: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if self.strategy.lower() not in VALID_STRATEGIES:
            raise ValueError(f"Invalid strategy: {self.strategy!r}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    """Output and timing telemetry from a generation run."""

    full_sequence: List[int]
    generated_ids: List[int]
    prompt_length: int
    tokens_generated: int
    stopped_on_eos: bool
    elapsed_seconds: float
    tokens_per_second: float


class AutoregressiveGenerator:
    """Runs step-by-step autoregressive next-token generation on ORBITModel."""

    def __init__(self, model: ORBITModel) -> None:
        self.model = model

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int] | torch.Tensor,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        cfg = config or GenerationConfig()
        device = next(self.model.parameters()).device

        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.ndim == 1:
                seq = prompt_ids.unsqueeze(0).to(device=device, dtype=torch.long)
            elif prompt_ids.ndim == 2 and prompt_ids.shape[0] == 1:
                seq = prompt_ids.to(device=device, dtype=torch.long)
            else:
                raise ValueError(
                    f"Expected 1D or (1, T) prompt_ids tensor, got shape {tuple(prompt_ids.shape)}"
                )
        else:
            if not isinstance(prompt_ids, (list, tuple)):
                raise TypeError("prompt_ids must be a list/tuple of ints or a torch.Tensor")
            if len(prompt_ids) == 0:
                raise ValueError("prompt_ids cannot be empty; provide at least 1 token (e.g. BOS).")
            seq = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

        if seq.shape[1] == 0:
            raise ValueError("prompt_ids cannot be empty.")

        max_ctx = self.model.config.context_length
        if seq.shape[1] > max_ctx:
            if cfg.truncate_prompt:
                seq = seq[:, -max_ctx:]
            else:
                raise ValueError(
                    f"Prompt length ({seq.shape[1]}) exceeds model context_length ({max_ctx}). "
                    "Shorten the prompt or enable truncate_prompt=True."
                )

        prompt_len = int(seq.shape[1])
        eos_id = self.model.config.eos_token_id

        rng: Optional[torch.Generator] = None
        if cfg.seed is not None:
            rng = torch.Generator(device=device)
            rng.manual_seed(cfg.seed)

        was_training = self.model.training
        self.model.eval()
        generated: List[int] = []
        stopped_on_eos = False

        t0 = time.perf_counter()
        try:
            for _ in range(cfg.max_new_tokens):
                # Enforce context-length boundary via sliding window if sequence grows past context_length
                model_input = seq[:, -max_ctx:]
                logits = self.model(model_input).logits[:, -1, :]

                next_tok_tensor = sample_next_token(
                    logits=logits,
                    strategy=cfg.strategy,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    generator=rng,
                )
                next_tok = int(next_tok_tensor.item())
                seq = torch.cat([seq, next_tok_tensor], dim=1)
                generated.append(next_tok)

                if cfg.stop_on_eos and eos_id is not None and next_tok == eos_id:
                    stopped_on_eos = True
                    break
        finally:
            if was_training:
                self.model.train()

        elapsed = max(time.perf_counter() - t0, 1e-9)
        tps = len(generated) / elapsed

        return GenerationResult(
            full_sequence=[int(x) for x in seq[0].tolist()],
            generated_ids=generated,
            prompt_length=prompt_len,
            tokens_generated=len(generated),
            stopped_on_eos=stopped_on_eos,
            elapsed_seconds=elapsed,
            tokens_per_second=tps,
        )
