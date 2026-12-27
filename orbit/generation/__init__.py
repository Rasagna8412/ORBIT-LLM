"""Autoregressive text generation and sampling package for ORBIT-LLM."""

from orbit.generation.generator import AutoregressiveGenerator, GenerationConfig, GenerationResult
from orbit.generation.sampler import (
    apply_no_repeat_ngram_blocking,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
    compute_blocked_ngram_tokens,
    sample_next_token,
)

__all__ = [
    "AutoregressiveGenerator",
    "GenerationConfig",
    "GenerationResult",
    "apply_no_repeat_ngram_blocking",
    "apply_repetition_penalty",
    "apply_top_k",
    "apply_top_p",
    "compute_blocked_ngram_tokens",
    "sample_next_token",
]
