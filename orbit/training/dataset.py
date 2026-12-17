"""Dataset classes and train/validation splitting for autoregressive language modeling."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from orbit.tokenizer import ORBITTokenizer


class TokenizedDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Creates (input_ids, target_ids) autoregressive windows from a 1D token stream."""

    def __init__(
        self,
        token_ids: Sequence[int],
        context_length: int,
        stride: int | None = None,
    ) -> None:
        if context_length <= 0:
            raise ValueError(f"context_length must be > 0, got {context_length}")
        if len(token_ids) < 2:
            raise ValueError(
                f"Need at least 2 tokens to form an autoregressive (input, target) pair, got {len(token_ids)}"
            )

        self.context_length = context_length
        self.stride = stride if stride is not None else context_length
        if self.stride <= 0:
            raise ValueError(f"stride must be > 0, got {self.stride}")

        self.tokens = torch.tensor(list(token_ids), dtype=torch.long)
        window = context_length + 1
        self.samples: List[Tuple[int, int]] = []

        if len(self.tokens) <= window:
            self.samples.append((0, len(self.tokens)))
        else:
            pos = 0
            while pos + window <= len(self.tokens):
                self.samples.append((pos, pos + window))
                pos += self.stride
            # Include tail window if remaining tokens were not fully covered
            if pos < len(self.tokens) - 1 and (len(self.tokens) - pos) >= 2:
                start = max(0, len(self.tokens) - window)
                if (start, len(self.tokens)) != self.samples[-1]:
                    self.samples.append((start, len(self.tokens)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start, end = self.samples[index]
        chunk = self.tokens[start:end]
        return chunk[:-1], chunk[1:]


class TextCorpusDataset(TokenizedDataset):
    """Loads raw text files or strings, tokenizes them, and builds TokenizedDataset."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: ORBITTokenizer,
        context_length: int,
        stride: int | None = None,
        add_eos_between_docs: bool = True,
    ) -> None:
        all_ids: List[int] = []
        for text in texts:
            if not text:
                continue
            ids = tokenizer.encode(text, add_bos=True, add_eos=add_eos_between_docs)
            all_ids.extend(ids)
        super().__init__(token_ids=all_ids, context_length=context_length, stride=stride)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        tokenizer: ORBITTokenizer,
        context_length: int,
        stride: int | None = None,
    ) -> "TextCorpusDataset":
        p = Path(path)
        if p.is_file():
            texts = [p.read_text(encoding="utf-8")]
        elif p.is_dir():
            files = sorted(p.rglob("*.txt"))
            if not files:
                raise FileNotFoundError(f"No .txt files found in {p}")
            texts = [f.read_text(encoding="utf-8") for f in files]
        else:
            raise FileNotFoundError(f"Corpus path not found: {p}")
        return cls(
            texts=texts,
            tokenizer=tokenizer,
            context_length=context_length,
            stride=stride,
        )


def train_val_split_tokens(
    token_ids: Sequence[int],
    val_split: float = 0.1,
) -> Tuple[List[int], List[int]]:
    """Deterministically split a 1D token stream into train and validation slices."""
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split}")
    tokens = list(token_ids)
    if val_split == 0.0 or len(tokens) < 4:
        return tokens, []
    split_idx = max(2, int(len(tokens) * (1.0 - val_split)))
    if len(tokens) - split_idx < 2:
        split_idx = len(tokens) - 2
    return tokens[:split_idx], tokens[split_idx:]


from orbit.data.storage import (  # noqa: E402, F401
    DocumentMemmapDataset,
    MemmapTokenDataset,
    MultiShardMemmapDataset,
    build_document_causal_mask,
)
