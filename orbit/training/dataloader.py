"""DataLoader construction and padding-safe batch collation."""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class ResumableSeededSampler(Sampler[int]):
    """Deterministic seeded index sampler supporting clean mid-epoch checkpoint resume."""

    def __init__(
        self,
        data_source_len: int,
        seed: int = 42,
        shuffle: bool = True,
        start_epoch: int = 0,
        skip_samples: int = 0,
    ) -> None:
        if data_source_len <= 0:
            raise ValueError(f"data_source_len must be > 0, got {data_source_len}")
        if skip_samples < 0:
            raise ValueError(f"skip_samples must be >= 0, got {skip_samples}")
        self.data_source_len = data_source_len
        self.seed = seed
        self.shuffle = shuffle
        self.current_epoch = max(0, start_epoch)
        self.skip_samples = min(skip_samples, max(0, data_source_len - 1))

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.current_epoch)
            indices = torch.randperm(self.data_source_len, generator=g).tolist()
        else:
            indices = list(range(self.data_source_len))

        if self.skip_samples > 0:
            indices = indices[self.skip_samples :]
            self.skip_samples = 0

        self.current_epoch += 1
        return iter(indices)

    def __len__(self) -> int:
        return max(0, self.data_source_len - self.skip_samples)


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
    num_workers: int = 0,
    pin_memory: bool = False,
    sampler: Optional[Sampler[int]] = None,
) -> DataLoader[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a PyTorch DataLoader with ORBIT causal LM collation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(False if sampler is not None else shuffle),
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=lambda b: collate_lm_batch(b, pad_token_id=pad_token_id, ignore_index=ignore_index),
    )
