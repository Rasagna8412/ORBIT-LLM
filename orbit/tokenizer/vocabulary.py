"""Vocabulary storage and lookup for the ORBIT Byte-Level BPE tokenizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from orbit.tokenizer.byte_encoder import bytes_to_unicode


class TokenizerVocabulary:
    """Bidirectional mapping between token strings and contiguous integer IDs ``0 .. N-1``."""

    def __init__(
        self,
        token_to_id: Dict[str, int],
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> None:
        self.token_to_id: Dict[str, int] = dict(token_to_id)
        self.id_to_token: Dict[int, str] = {}
        for tok, idx in self.token_to_id.items():
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise ValueError(f"Vocabulary ID for token {tok!r} must be a non-negative int, got {idx!r}")
            if idx in self.id_to_token:
                raise ValueError(
                    f"Duplicate token ID {idx} shared by {self.id_to_token[idx]!r} and {tok!r}."
                )
            self.id_to_token[idx] = tok

        expected_size = len(self.token_to_id)
        if expected_size > 0 and set(self.id_to_token.keys()) != set(range(expected_size)):
            raise ValueError(
                f"Vocabulary IDs must be contiguous 0..{expected_size - 1}; found non-contiguous IDs."
            )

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

    def has_full_byte_fallback(self) -> bool:
        """Return True iff all 256 reversible base byte symbols are present."""
        base_symbols = set(bytes_to_unicode().values())
        return base_symbols.issubset(self.token_to_id.keys())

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
        ordered_dict = {tok: self.token_to_id[tok] for tok in self.ordered_tokens()}
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(ordered_dict, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        path: str | Path,
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> "TokenizerVocabulary":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Vocabulary file {in_path} must contain a JSON object.")
        token_to_id = {str(k): int(v) for k, v in raw.items()}
        return cls(token_to_id=token_to_id, special_tokens=special_tokens)

    @classmethod
    def build_base_vocabulary(
        cls,
        base_byte_symbols: Iterable[str],
        special_tokens: Dict[str, str],
    ) -> "TokenizerVocabulary":
        base_list = list(base_byte_symbols)
        base_set = set(base_list)
        token_to_id: Dict[str, int] = {}

        for role, tok in special_tokens.items():
            if not isinstance(tok, str) or not tok:
                raise ValueError(f"Special token for {role!r} must be a non-empty string.")
            if any(ch.isspace() for ch in tok):
                raise ValueError(f"Special token {tok!r} cannot contain whitespace.")
            if tok in base_set:
                raise ValueError(
                    f"Special token {tok!r} collides with a base byte symbol; choose a distinct token."
                )
            if tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)

        for sym in base_list:
            if sym not in token_to_id:
                token_to_id[sym] = len(token_to_id)

        return cls(token_to_id=token_to_id, special_tokens=special_tokens)
