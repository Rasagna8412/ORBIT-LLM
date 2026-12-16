"""ORBIT Byte-Level BPE Tokenizer implementation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from orbit.tokenizer.bpe_trainer import BPETrainer
from orbit.tokenizer.byte_encoder import (
    bytes_to_unicode,
    byte_tokens_to_text,
    pretokenize,
    text_to_byte_tokens,
)
from orbit.tokenizer.vocabulary import TokenizerVocabulary

DEFAULT_SPECIAL_TOKENS: Dict[str, str] = {
    "pad_token": "<|pad|>",
    "bos_token": "<|bos|>",
    "eos_token": "<|eos|>",
    "unk_token": "<|unk|>",
}


class ORBITTokenizer:
    """Custom UTF-8 Byte-Level BPE tokenizer with complete byte fallback."""

    def __init__(
        self,
        vocabulary: TokenizerVocabulary,
        merges: Sequence[Tuple[str, str]],
    ) -> None:
        self.vocabulary = vocabulary
        self.merges: List[Tuple[str, str]] = [tuple(m) for m in merges]
        self.merge_ranks: Dict[Tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._bpe_cache: Dict[Tuple[str, ...], Tuple[str, ...]] = {}

        special_strs = sorted(
            set(self.vocabulary.special_tokens.values()),
            key=len,
            reverse=True,
        )
        if special_strs:
            pattern = "|".join(re.escape(s) for s in special_strs)
            self._special_regex: Optional[re.Pattern[str]] = re.compile(f"({pattern})")
        else:
            self._special_regex = None

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def pad_token_id(self) -> Optional[int]:
        return self.vocabulary.pad_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        return self.vocabulary.bos_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        return self.vocabulary.eos_token_id

    @property
    def unk_token_id(self) -> Optional[int]:
        return self.vocabulary.unk_token_id

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8000,
        min_frequency: int = 2,
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> "ORBITTokenizer":
        """Train a new ORBITTokenizer directly from raw corpus texts."""
        trainer = BPETrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens or DEFAULT_SPECIAL_TOKENS,
        )
        result = trainer.train_from_texts(texts)
        return cls(vocabulary=result.vocabulary, merges=result.merges)

    @classmethod
    def from_base_bytes(
        cls,
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> "ORBITTokenizer":
        """Create an unmerged byte-only fallback tokenizer (260 tokens)."""
        b2u = bytes_to_unicode()
        vocab = TokenizerVocabulary.build_base_vocabulary(
            [b2u[i] for i in range(256)],
            dict(special_tokens or DEFAULT_SPECIAL_TOKENS),
        )
        return cls(vocabulary=vocab, merges=[])

    def _bpe(self, byte_symbols: Tuple[str, ...]) -> Tuple[str, ...]:
        if len(byte_symbols) <= 1:
            return byte_symbols
        cached = self._bpe_cache.get(byte_symbols)
        if cached is not None:
            return cached

        word = list(byte_symbols)
        while len(word) > 1:
            best_rank = None
            best_pair: Optional[Tuple[str, str]] = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            a, b = best_pair
            merged = a + b
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        result = tuple(word)
        if len(self._bpe_cache) < 50_000:
            self._bpe_cache[byte_symbols] = result
        return result

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode a string into integer token IDs."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str for encode(), got {type(text).__name__}")

        ids: List[int] = []
        if add_bos and self.bos_token_id is not None:
            ids.append(self.bos_token_id)

        if text:
            segments = self._special_regex.split(text) if self._special_regex else [text]
            special_set = set(self.vocabulary.special_tokens.values())
            unk_id = self.unk_token_id

            for seg in segments:
                if not seg:
                    continue
                if seg in special_set:
                    tok_id = self.vocabulary.get_id(seg)
                    if tok_id is not None:
                        ids.append(tok_id)
                    continue

                for chunk in pretokenize(seg):
                    byte_syms = tuple(text_to_byte_tokens(chunk))
                    for bpe_tok in self._bpe(byte_syms):
                        tok_id = self.vocabulary.get_id(bpe_tok, default=unk_id)
                        if tok_id is None:
                            raise KeyError(f"Token {bpe_tok!r} missing from vocabulary and no <unk> defined.")
                        ids.append(tok_id)

        if add_eos and self.eos_token_id is not None:
            ids.append(self.eos_token_id)

        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode integer token IDs back into UTF-8 text safely."""
        if token_ids is None:
            return ""

        output_parts: List[str] = []
        byte_symbol_buf: List[str] = []

        def _flush_bytes() -> None:
            if byte_symbol_buf:
                output_parts.append(byte_tokens_to_text(byte_symbol_buf))
                byte_symbol_buf.clear()

        for raw_id in token_ids:
            try:
                tid = int(raw_id)
            except (TypeError, ValueError):
                _flush_bytes()
                output_parts.append("\ufffd")
                continue

            if tid in self.vocabulary.special_token_ids:
                if not skip_special_tokens:
                    _flush_bytes()
                    tok_str = self.vocabulary.get_token(tid)
                    if tok_str is not None:
                        output_parts.append(tok_str)
                continue

            tok_str = self.vocabulary.get_token(tid)
            if tok_str is None:
                _flush_bytes()
                output_parts.append("\ufffd")
                continue
            byte_symbol_buf.append(tok_str)

        _flush_bytes()
        return "".join(output_parts)

    def encode_batch(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[List[int]]:
        return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

    def metadata(self) -> Dict[str, object]:
        return {
            "tokenizer_type": "ORBITByteLevelBPE",
            "version": "0.1",
            "vocab_size": self.vocab_size,
            "num_merges": len(self.merges),
            "special_tokens": self.vocabulary.special_tokens,
        }

    def save(self, directory: str | Path) -> Path:
        """Save vocabulary, merge rules, and config to a directory."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.vocabulary.save(out_dir / "vocab.json")

        with (out_dir / "merges.txt").open("w", encoding="utf-8") as f:
            f.write("#version: 0.1\n")
            for a, b in self.merges:
                f.write(f"{a} {b}\n")

        with (out_dir / "tokenizer_config.json").open("w", encoding="utf-8") as f:
            json.dump(self.metadata(), f, ensure_ascii=False, indent=2)

        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> "ORBITTokenizer":
        """Load a saved ORBITTokenizer from a directory."""
        in_dir = Path(directory)
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found: {in_dir}")

        cfg_path = in_dir / "tokenizer_config.json"
        special_tokens = dict(DEFAULT_SPECIAL_TOKENS)
        if cfg_path.is_file():
            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg.get("special_tokens"), dict):
                special_tokens = {str(k): str(v) for k, v in cfg["special_tokens"].items()}

        vocab = TokenizerVocabulary.load(in_dir / "vocab.json", special_tokens=special_tokens)

        merges: List[Tuple[str, str]] = []
        merges_path = in_dir / "merges.txt"
        if merges_path.is_file():
            with merges_path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.rstrip("\r\n")
                    if not stripped or stripped.startswith("#"):
                        continue
                    parts = stripped.split(" ")
                    if len(parts) != 2:
                        raise ValueError(f"Malformed merge rule line in {merges_path}: {stripped!r}")
                    merges.append((parts[0], parts[1]))

        return cls(vocabulary=vocab, merges=merges)
