"""Autoregressive text generation and sampling package for ORBIT-LLM."""

from orbit.generation.generator import AutoregressiveGenerator, GenerationConfig, GenerationResult
from orbit.generation.sampler import (
    apply_top_k,
    apply_top_p,
    sample_next_token,
)

__all__ = [
    "AutoregressiveGenerator",
    "GenerationConfig",
    "GenerationResult",
    "apply_top_k",
    "apply_top_p",
    "sample_next_token",
]
