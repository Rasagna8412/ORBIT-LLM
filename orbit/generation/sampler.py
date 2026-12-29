"""Token sampling strategies: greedy, temperature, top-k, top-p, repetition penalty, and n-gram blocking."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Set, Union

import torch
import torch.nn.functional as F

VALID_STRATEGIES = {"greedy", "temperature", "top_k", "top_p"}

TokenHistoryInput = Union[Sequence[int], Sequence[Sequence[int]], torch.Tensor]


def _validate_repetition_penalty(repetition_penalty: float) -> float:
    if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)):
        raise ValueError(
            f"repetition_penalty must be a finite number >= 1.0, got {repetition_penalty!r}"
        )
    val = float(repetition_penalty)
    if not math.isfinite(val) or val < 1.0:
        raise ValueError(
            f"repetition_penalty must be finite and >= 1.0, got {repetition_penalty!r}"
        )
    return val


def _validate_no_repeat_ngram_size(no_repeat_ngram_size: int) -> int:
    if isinstance(no_repeat_ngram_size, bool) or not isinstance(no_repeat_ngram_size, int):
        raise ValueError(
            f"no_repeat_ngram_size must be an int >= 0, got {no_repeat_ngram_size!r}"
        )
    if no_repeat_ngram_size < 0:
        raise ValueError(
            f"no_repeat_ngram_size must be >= 0, got {no_repeat_ngram_size!r}"
        )
    return no_repeat_ngram_size


def _validate_soft_guard_threshold(threshold: Optional[float]) -> Optional[float]:
    if threshold is None:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(
            f"high_conf_soft_threshold must be None or in (0.0, 1.0], got {threshold!r}"
        )
    val = float(threshold)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(
            f"high_conf_soft_threshold must be None or in (0.0, 1.0], got {threshold!r}"
        )
    return val


def _extract_batch_histories(
    token_ids: Optional[TokenHistoryInput],
    batch_size: int,
    vocab_size: int,
) -> List[List[int]]:
    """Normalize 1D or batched 2D token histories into one validated list per batch row."""
    if token_ids is None:
        return [[] for _ in range(batch_size)]

    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim == 0:
            raise ValueError("token history tensor must be 1D or 2D, got 0D.")
        if token_ids.ndim == 1:
            rows = [[int(x) for x in token_ids.tolist()]] * batch_size
        elif token_ids.ndim == 2:
            if token_ids.size(0) == 1 and batch_size > 1:
                base = [int(x) for x in token_ids[0].tolist()]
                rows = [list(base) for _ in range(batch_size)]
            elif token_ids.size(0) == batch_size:
                rows = [[int(x) for x in row.tolist()] for row in token_ids]
            else:
                raise ValueError(
                    f"Batch size mismatch: logits batch={batch_size}, token_ids batch={token_ids.size(0)}"
                )
        else:
            raise ValueError(f"Expected 1D or 2D token history tensor, got {token_ids.ndim}D.")
    elif isinstance(token_ids, (list, tuple)):
        if len(token_ids) == 0:
            rows = [[] for _ in range(batch_size)]
        elif isinstance(token_ids[0], (list, tuple)):
            if len(token_ids) == 1 and batch_size > 1:
                base = [int(x) for x in token_ids[0]]  # type: ignore[arg-type]
                rows = [list(base) for _ in range(batch_size)]
            elif len(token_ids) == batch_size:
                rows = [[int(x) for x in row] for row in token_ids]  # type: ignore[union-attr]
            else:
                raise ValueError(
                    f"Batch size mismatch: logits batch={batch_size}, token_ids rows={len(token_ids)}"
                )
        else:
            base = [int(x) for x in token_ids]  # type: ignore[arg-type]
            rows = [list(base) for _ in range(batch_size)]
    else:
        raise TypeError("token history must be a sequence of ints, sequence of sequences, or torch.Tensor.")

    for row in rows:
        for tid in row:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(
                    f"Token ID {tid} in generation history out of bounds for vocab_size={vocab_size}."
                )
    return rows


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: Optional[TokenHistoryInput],
    repetition_penalty: float = 1.0,
    exempt_token_ids: Optional[Set[int]] = None,
) -> torch.Tensor:
    """Apply CTRL-style repetition penalty across positive and negative logits."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, vocab), got {tuple(logits.shape)}")

    penalty = _validate_repetition_penalty(repetition_penalty)
    if penalty == 1.0 or token_ids is None:
        return logits

    batch_size, vocab_size = logits.shape
    rows = _extract_batch_histories(token_ids, batch_size=batch_size, vocab_size=vocab_size)
    if all(len(r) == 0 for r in rows):
        return logits

    out = logits.float().clone()
    for b, row_toks in enumerate(rows):
        if not row_toks:
            continue
        unique_set = set(row_toks) - exempt_token_ids if exempt_token_ids else set(row_toks)
        if not unique_set:
            continue
        unique_ids = sorted(unique_set)
        idx_t = torch.tensor(unique_ids, dtype=torch.long, device=logits.device)
        sel = out[b, idx_t]
        out[b, idx_t] = torch.where(sel > 0, sel / penalty, sel * penalty)
    return out.to(dtype=logits.dtype)


def compute_blocked_ngram_tokens(
    token_history: Optional[Union[Sequence[int], torch.Tensor]],
    no_repeat_ngram_size: int = 0,
) -> Set[int]:
    """Return token IDs that would form a repeated n-gram if appended to ``token_history``."""
    ngram_n = _validate_no_repeat_ngram_size(no_repeat_ngram_size)
    if ngram_n == 0 or token_history is None:
        return set()

    if isinstance(token_history, torch.Tensor):
        if token_history.ndim != 1:
            raise ValueError(f"Expected 1D token_history tensor, got {token_history.ndim}D.")
        hist = [int(x) for x in token_history.tolist()]
    else:
        hist = [int(x) for x in token_history]

    if not hist:
        return set()
    if ngram_n == 1:
        return set(hist)

    prefix_len = ngram_n - 1
    if len(hist) < prefix_len:
        return set()

    current_prefix = tuple(hist[-prefix_len:])
    blocked: Set[int] = set()
    for i in range(len(hist) - ngram_n + 1):
        if tuple(hist[i : i + prefix_len]) == current_prefix:
            blocked.add(hist[i + prefix_len])
    return blocked


def apply_no_repeat_ngram_blocking(
    logits: torch.Tensor,
    token_history: Optional[TokenHistoryInput],
    no_repeat_ngram_size: int = 0,
    exempt_token_ids: Optional[Set[int]] = None,
    high_conf_soft_threshold: Optional[float] = None,
    min_remaining_prob: float = 0.005,
    soft_penalty: float = 6.0,
) -> torch.Tensor:
    """Mask logits to ``-inf`` for tokens that would repeat an existing n-gram, with byte/tail safety."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, vocab), got {tuple(logits.shape)}")

    ngram_n = _validate_no_repeat_ngram_size(no_repeat_ngram_size)
    th = _validate_soft_guard_threshold(high_conf_soft_threshold)
    if ngram_n == 0 or token_history is None:
        return logits

    batch_size, vocab_size = logits.shape
    rows = _extract_batch_histories(token_ids=token_history, batch_size=batch_size, vocab_size=vocab_size)
    if all(len(r) == 0 for r in rows):
        return logits

    out = logits.clone()
    for b, row_hist in enumerate(rows):
        blocked = compute_blocked_ngram_tokens(row_hist, no_repeat_ngram_size=ngram_n)
        if exempt_token_ids:
            blocked = blocked - exempt_token_ids
        if not blocked:
            continue
        idx_t = torch.tensor(sorted(blocked), dtype=torch.long, device=logits.device)
        candidate_row = out[b].clone()
        candidate_row[idx_t] = float("-inf")
        # Safe fallback: never leave a row with zero finite candidates.
        if not bool(torch.isfinite(candidate_row).any().item()):
            continue
        # High-confidence tail protection: if blocking a near-certain subword leaves only <0.5%
        # noise candidates, apply a bounded penalty instead of -inf to avoid cross-script tail spikes.
        if th is not None:
            pre_probs = F.softmax(out[b].float(), dim=-1)
            blocked_mass = float(pre_probs[idx_t].sum().item())
            if blocked_mass >= th:
                rem_probs = torch.where(torch.isfinite(candidate_row), pre_probs, torch.zeros_like(pre_probs))
                if float(rem_probs.max().item()) < min_remaining_prob:
                    candidate_row = out[b].clone()
                    candidate_row[idx_t] = candidate_row[idx_t] - soft_penalty
        out[b] = candidate_row
    return out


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
    repetition_penalty: float = 1.0,
    penalty_history: Optional[TokenHistoryInput] = None,
    no_repeat_ngram_size: int = 0,
    ngram_history: Optional[TokenHistoryInput] = None,
    generator: Optional[torch.Generator] = None,
    exempt_token_ids: Optional[Set[int]] = None,
    ngram_soft_guard_threshold: Optional[float] = None,
    ngram_min_remaining_prob: float = 0.005,
    ngram_soft_penalty: float = 6.0,
) -> torch.Tensor:
    """Select next token IDs of shape ``(batch_size, 1)`` from logits ``(batch_size, vocab_size)``."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, vocab), got {tuple(logits.shape)}")

    strat = strategy.lower()
    if strat not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported sampling strategy {strategy!r}. Choose from {sorted(VALID_STRATEGIES)}")

    _validate_repetition_penalty(repetition_penalty)
    _validate_no_repeat_ngram_size(no_repeat_ngram_size)
    _validate_soft_guard_threshold(ngram_soft_guard_threshold)

    working_logits = logits.float()
    if repetition_penalty > 1.0 and penalty_history is not None:
        working_logits = apply_repetition_penalty(
            working_logits,
            token_ids=penalty_history,
            repetition_penalty=repetition_penalty,
            exempt_token_ids=exempt_token_ids,
        )
    if no_repeat_ngram_size > 0 and ngram_history is not None:
        working_logits = apply_no_repeat_ngram_blocking(
            working_logits,
            token_history=ngram_history,
            no_repeat_ngram_size=no_repeat_ngram_size,
            exempt_token_ids=exempt_token_ids,
            high_conf_soft_threshold=ngram_soft_guard_threshold,
            min_remaining_prob=ngram_min_remaining_prob,
            soft_penalty=ngram_soft_penalty,
        )

    if strat == "greedy":
        return torch.argmax(working_logits, dim=-1, keepdim=True)

    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

    scaled_logits = working_logits / temperature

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
        return torch.argmax(working_logits, dim=-1, keepdim=True)
    probs = probs / row_sums

    return torch.multinomial(probs, num_samples=1, generator=generator)
