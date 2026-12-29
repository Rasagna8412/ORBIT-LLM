"""Autoregressive token generation loop for ORBITModel."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from orbit.generation.sampler import VALID_STRATEGIES, _validate_soft_guard_threshold, sample_next_token
from orbit.model.orbit_model import ORBITModel


def _collect_utf8_byte_token_ids(tokenizer: Any) -> Tuple[Set[int], Dict[int, bytes]]:
    """Identify partial UTF-8 byte tokens from an ORBITTokenizer to prevent mid-character corruption."""
    raw_map = getattr(tokenizer, "_id_to_raw_bytes", None)
    if not isinstance(raw_map, dict):
        return set(), {}
    partial_ids: Set[int] = set()
    clean_map: Dict[int, bytes] = {}
    for tid, raw_b in raw_map.items():
        if not isinstance(raw_b, (bytes, bytearray)) or not raw_b:
            continue
        rb = bytes(raw_b)
        clean_map[int(tid)] = rb
        try:
            rb.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            partial_ids.add(int(tid))
    return partial_ids, clean_map


def _ends_with_incomplete_utf8(token_ids: Sequence[int], raw_byte_map: Dict[int, bytes]) -> bool:
    """Return True if trailing tokens end inside an unclosed multi-byte UTF-8 character."""
    if not raw_byte_map or not token_ids:
        return False
    tail_buf = bytearray()
    for tid in token_ids[-4:]:
        rb = raw_byte_map.get(int(tid))
        if rb is not None:
            tail_buf.extend(rb)
        else:
            tail_buf.clear()
    if not tail_buf:
        return False
    try:
        tail_buf.decode("utf-8", errors="strict")
        return False
    except UnicodeDecodeError as exc:
        return "unexpected end of data" in str(exc)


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
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    penalize_prompt_tokens: bool = False
    protect_utf8_bytes: bool = True
    ngram_soft_guard_threshold: Optional[float] = None
    ngram_min_remaining_prob: float = 0.005
    ngram_soft_penalty: float = 6.0

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if self.strategy.lower() not in VALID_STRATEGIES:
            raise ValueError(f"Invalid strategy: {self.strategy!r}")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError(f"temperature must be > 0, got {self.temperature!r}")
        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p!r}")
        if not math.isfinite(float(self.top_p)) or not (0.0 < float(self.top_p) <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if isinstance(self.repetition_penalty, bool) or not isinstance(
            self.repetition_penalty, (int, float)
        ):
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty!r}"
            )
        if not math.isfinite(float(self.repetition_penalty)) or float(self.repetition_penalty) < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty!r}"
            )
        if (
            isinstance(self.no_repeat_ngram_size, bool)
            or not isinstance(self.no_repeat_ngram_size, int)
            or self.no_repeat_ngram_size < 0
        ):
            raise ValueError(
                f"no_repeat_ngram_size must be an integer >= 0, got {self.no_repeat_ngram_size!r}"
            )
        if not isinstance(self.penalize_prompt_tokens, bool):
            raise ValueError(
                f"penalize_prompt_tokens must be a bool, got {self.penalize_prompt_tokens!r}"
            )
        if not isinstance(self.protect_utf8_bytes, bool):
            raise ValueError(
                f"protect_utf8_bytes must be a bool, got {self.protect_utf8_bytes!r}"
            )
        _validate_soft_guard_threshold(self.ngram_soft_guard_threshold)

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

    def __init__(self, model: ORBITModel, tokenizer: Optional[Any] = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._partial_utf8_ids, self._raw_byte_map = (
            _collect_utf8_byte_token_ids(tokenizer) if tokenizer is not None else (set(), {})
        )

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

                active_history = seq[0].tolist() if cfg.penalize_prompt_tokens else generated
                in_utf8_char = (
                    cfg.protect_utf8_bytes
                    and bool(self._raw_byte_map)
                    and _ends_with_incomplete_utf8(seq[0].tolist(), self._raw_byte_map)
                )
                step_rep_pen = 1.0 if in_utf8_char else cfg.repetition_penalty
                step_ngram = 0 if in_utf8_char else cfg.no_repeat_ngram_size
                exempt_ids = self._partial_utf8_ids if (cfg.protect_utf8_bytes and self._partial_utf8_ids) else None

                next_tok_tensor = sample_next_token(
                    logits=logits,
                    strategy=cfg.strategy,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    repetition_penalty=step_rep_pen,
                    penalty_history=active_history,
                    no_repeat_ngram_size=step_ngram,
                    ngram_history=active_history,
                    generator=rng,
                    exempt_token_ids=exempt_ids,
                    ngram_soft_guard_threshold=cfg.ngram_soft_guard_threshold,
                    ngram_min_remaining_prob=cfg.ngram_min_remaining_prob,
                    ngram_soft_penalty=cfg.ngram_soft_penalty,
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
