"""Vocabulary storage and lookup for the ORBIT Byte-Level BPE tokenizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


class TokenizerVocabulary:
    """Bidirectional mapping between token strings and integer IDs."""

    def __init__(
        self,
        token_to_id: Dict[str, int],
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> None:
        self.token_to_id: Dict[str, int] = dict(token_to_id)
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.token_to_id.items()}
        if len(self.token_to_id) != len(self.id_to_token):
            raise ValueError("Duplicate token IDs detected in vocabulary.")

        self.special_tokens: Dict[str, str] = dict(
            special_tokens
            or {
                "pad_token": "<|pad|>",
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "unk_token": "<|unk|>",
            }
        )
        self.special_token_ids: set[int] = {
            self.token_to_id[tok]
            for tok in self.special_tokens.values()
            if tok in self.token_to_id
        }

    def __len__(self) -> int:
        return len(self.token_to_id)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    @property
    def pad_token_id(self) -> Optional[int]:
        tok = self.special_tokens.get("pad_token")
        return self.token_to_id.get(tok) if tok else None

    @property
    def bos_token_id(self) -> Optional[int]:
        tok = self.special_tokens.get("bos_token")
        return self.token_to_id.get(tok) if tok else None

    @property
    def eos_token_id(self) -> Optional[int]:
        tok = self.special_tokens.get("eos_token")
        return self.token_to_id.get(tok) if tok else None

    @property
    def unk_token_id(self) -> Optional[int]:
        tok = self.special_tokens.get("unk_token")
        return self.token_to_id.get(tok) if tok else None

    def get_id(self, token: str, default: Optional[int] = None) -> Optional[int]:
        if token in self.token_to_id:
            return self.token_to_id[token]
        if default is not None:
            return default
        return self.unk_token_id

    def get_token(self, token_id: int) -> Optional[str]:
        return self.id_to_token.get(token_id)

    def add_token(self, token: str, is_special: bool = False) -> int:
        if token in self.token_to_id:
            return self.token_to_id[token]
        idx = len(self.token_to_id)
        self.token_to_id[token] = idx
        self.id_to_token[idx] = token
        if is_special:
            self.special_token_ids.add(idx)
        return idx

    def ordered_tokens(self) -> List[str]:
        return [self.id_to_token[i] for i in range(len(self.id_to_token))]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        path: str | Path,
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> "TokenizerVocabulary":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        token_to_id = {str(k): int(v) for k, v in raw.items()}
        return cls(token_to_id=token_to_id, special_tokens=special_tokens)

    @classmethod
    def build_base_vocabulary(
        cls,
        base_byte_symbols: Iterable[str],
        special_tokens: Dict[str, str],
    ) -> "TokenizerVocabulary":
        token_to_id: Dict[str, int] = {}
        for tok in special_tokens.values():
            if tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)
        for sym in base_byte_symbols:
            if sym not in token_to_id:
                token_to_id[sym] = len(token_to_id)
        return cls(token_to_id=token_to_id, special_tokens=special_tokens)
