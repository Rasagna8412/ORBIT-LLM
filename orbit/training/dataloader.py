"""DataLoader construction and padding-safe batch collation."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


def collate_lm_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length (input, target) sequences and return (inputs, targets, attention_mask)."""
    max_len = max(x.size(0) for x, _ in batch)
    bsz = len(batch)

    inputs = torch.full((bsz, max_len), fill_value=pad_token_id, dtype=torch.long)
    targets = torch.full((bsz, max_len), fill_value=ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (x, y) in enumerate(batch):
        length = x.size(0)
        inputs[i, :length] = x
        targets[i, :length] = y
        attention_mask[i, :length] = True

    return inputs, targets, attention_mask


def create_dataloader(
    dataset: Dataset[Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 4,
    shuffle: bool = True,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    drop_last: bool = False,
) -> DataLoader[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a PyTorch DataLoader with ORBIT causal LM collation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=lambda b: collate_lm_batch(b, pad_token_id=pad_token_id, ignore_index=ignore_index),
    )
