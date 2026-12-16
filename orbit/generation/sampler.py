"""Token sampling strategies: greedy, temperature, top-k, and top-p (nucleus)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

VALID_STRATEGIES = {"greedy", "temperature", "top_k", "top_p"}


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep only the top-k highest logits per batch row; mask the rest to -inf."""
    if top_k <= 0 or top_k >= logits.size(-1):
        return logits
    top_vals, _ = torch.topk(logits, k=top_k, dim=-1)
    cutoff = top_vals[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < cutoff, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering: keep smallest token set whose cumulative probability >= top_p."""
    if top_p >= 1.0:
        return logits
    if top_p <= 0.0:
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits.float(), dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens with cumulative probability above threshold, shifting right by 1
    # so the token that crosses top_p (and always at least the top-1 token) is kept.
    sorted_remove = cumulative_probs > top_p
    sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
    sorted_remove[:, 0] = False

    sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
    filtered = torch.full_like(logits, float("-inf"))
    return filtered.scatter(-1, sorted_indices, sorted_logits)


def sample_next_token(
    logits: torch.Tensor,
    strategy: str = "top_p",
    temperature: float = 1.0,
    top_k: int = 40,
    top_p: float = 0.9,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Select next token IDs of shape ``(batch_size, 1)`` from logits ``(batch_size, vocab_size)``."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, vocab), got {tuple(logits.shape)}")

    strat = strategy.lower()
    if strat not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported sampling strategy {strategy!r}. Choose from {sorted(VALID_STRATEGIES)}")

    if strat == "greedy":
        return torch.argmax(logits, dim=-1, keepdim=True)

    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

    scaled_logits = logits.float() / temperature

    if strat == "top_k":
        scaled_logits = apply_top_k(scaled_logits, top_k=top_k)
    elif strat == "top_p":
        if top_k > 0:
            scaled_logits = apply_top_k(scaled_logits, top_k=top_k)
        scaled_logits = apply_top_p(scaled_logits, top_p=top_p)

    probs = F.softmax(scaled_logits, dim=-1)
    # Guard against numerical edge cases
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    row_sums = probs.sum(dim=-1, keepdim=True)
    if torch.any(row_sums <= 0):
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = probs / row_sums

    return torch.multinomial(probs, num_samples=1, generator=generator)
