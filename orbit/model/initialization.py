"""Reproducible random weight initialization for ORBIT-LLM."""

from __future__ import annotations

import math

import torch.nn as nn


def initialize_orbit_weights(
    model: nn.Module,
    n_layers: int,
    init_std: float = 0.02,
    tie_word_embeddings: bool = True,
) -> None:
    """Initialize model parameters with reproducible scaled Gaussian weights.

    - Linear projections & embeddings: Normal(0, init_std), bias = 0.
    - Residual output projections (``out_proj`` and ``w2``): Normal(0, init_std / sqrt(2 * n_layers))
      to prevent residual variance growth across depth.
    - Normalization layers: weight = 1.0, bias = 0.0.
    """
    residual_std = init_std / math.sqrt(2.0 * max(1, n_layers))

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if tie_word_embeddings and name == "lm_head":
                continue
            std = residual_std if (name.endswith(".out_proj") or name.endswith(".w2")) else init_std
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
        elif hasattr(module, "weight") and isinstance(module.weight, nn.Parameter):
            # Normalization layers (ORBITLayerNorm, RMSNorm)
            nn.init.ones_(module.weight)
            if hasattr(module, "bias") and isinstance(getattr(module, "bias"), nn.Parameter):
                nn.init.zeros_(module.bias)
