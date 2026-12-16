"""Byte-Pair Encoding (BPE) trainer operating on UTF-8 byte-level symbols."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from orbit.tokenizer.byte_encoder import bytes_to_unicode, pretokenize, text_to_byte_tokens
from orbit.tokenizer.vocabulary import TokenizerVocabulary


@dataclass
class BPETrainingResult:
    """Artifacts produced by training a Byte-Level BPE tokenizer."""

    vocabulary: TokenizerVocabulary
    merges: List[Tuple[str, str]]
    num_corpus_chunks: int
    total_bytes_processed: int


class BPETrainer:
    """Trains reproducible Byte-Level BPE merge rules from a raw text corpus."""

    def __init__(
        self,
        vocab_size: int = 8000,
        min_frequency: int = 2,
        special_tokens: Optional[Dict[str, str]] = None,
    ) -> None:
        self.special_tokens: Dict[str, str] = dict(
            special_tokens
            or {
                "pad_token": "<|pad|>",
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "unk_token": "<|unk|>",
            }
        )
        base_size = len(set(self.special_tokens.values())) + 256
        if vocab_size < base_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be at least {base_size} "
                f"({len(set(self.special_tokens.values()))} special tokens + 256 byte fallback tokens)."
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")

        self.vocab_size = vocab_size
        self.min_frequency = min_frequency

    @staticmethod
    def _count_pairs(word_freqs: Dict[Tuple[str, ...], int]) -> Counter[Tuple[str, str]]:
        pairs: Counter[Tuple[str, str]] = Counter()
        for word, freq in word_freqs.items():
            if len(word) < 2:
                continue
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_pair_in_word(word: Tuple[str, ...], pair: Tuple[str, str], merged: str) -> Tuple[str, ...]:
        a, b = pair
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
        return tuple(new_word)

    def train_from_texts(self, texts: Iterable[str]) -> BPETrainingResult:
        """Train byte-level BPE merges and vocabulary from an iterable of strings."""
        b2u = bytes_to_unicode()
        base_symbols = [b2u[i] for i in range(256)]
        vocab = TokenizerVocabulary.build_base_vocabulary(base_symbols, self.special_tokens)

        word_freqs: Counter[Tuple[str, ...]] = Counter()
        total_bytes = 0
        for text in texts:
            if not isinstance(text, str) or not text:
                continue
            total_bytes += len(text.encode("utf-8", errors="replace"))
            for chunk in pretokenize(text):
                byte_syms = tuple(text_to_byte_tokens(chunk))
                if byte_syms:
                    word_freqs[byte_syms] += 1

        word_freq_dict: Dict[Tuple[str, ...], int] = dict(word_freqs)
        merges: List[Tuple[str, str]] = []

        while len(vocab) < self.vocab_size:
            pair_counts = self._count_pairs(word_freq_dict)
            if not pair_counts:
                break

            # Deterministic selection: highest count first, then lexicographically smallest pair.
            best_pair, best_freq = min(
                pair_counts.items(),
                key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
            )
            if best_freq < self.min_frequency:
                break

            merged_token = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            vocab.add_token(merged_token, is_special=False)

            next_freqs: Dict[Tuple[str, ...], int] = {}
            for word, freq in word_freq_dict.items():
                if len(word) >= 2 and best_pair[0] in word and best_pair[1] in word:
                    updated = self._merge_pair_in_word(word, best_pair, merged_token)
                    next_freqs[updated] = next_freqs.get(updated, 0) + freq
                else:
                    next_freqs[word] = next_freqs.get(word, 0) + freq
            word_freq_dict = next_freqs

        return BPETrainingResult(
            vocabulary=vocab,
            merges=merges,
            num_corpus_chunks=sum(word_freqs.values()),
            total_bytes_processed=total_bytes,
        )
