"""Byte-Pair Encoding (BPE) trainer operating on UTF-8 byte-level symbols."""

from __future__ import annotations

import heapq
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from orbit.tokenizer.byte_encoder import bytes_to_unicode, pretokenize
from orbit.tokenizer.vocabulary import TokenizerVocabulary

_PAIR_SHIFT = 20
_PAIR_MASK = (1 << _PAIR_SHIFT) - 1


@dataclass
class BPETrainingResult:
    """Artifacts produced by training a Byte-Level BPE tokenizer."""

    vocabulary: TokenizerVocabulary
    merges: List[Tuple[str, str]]
    target_vocab_size: int
    achieved_vocab_size: int
    reached_target_vocab: bool
    num_corpus_chunks: int
    unique_corpus_chunks: int
    total_bytes_processed: int
    interrupted: bool = False


class BPETrainer:
    """Trains reproducible Byte-Level BPE merge rules using integer-packed pair indexing."""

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
        if vocab_size >= (1 << _PAIR_SHIFT):
            raise ValueError(
                f"vocab_size ({vocab_size}) exceeds integer pair packing capacity {(1 << _PAIR_SHIFT) - 1}"
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")

        self.vocab_size = vocab_size
        self.min_frequency = min_frequency

    @staticmethod
    def _merge_pair_in_list(
        word: List[int], pair_a: int, pair_b: int, merged_id: int
    ) -> Tuple[List[int], bool]:
        new_word: List[int] = []
        i = 0
        n = len(word)
        changed = False
        while i < n:
            if i < n - 1 and word[i] == pair_a and word[i + 1] == pair_b:
                new_word.append(merged_id)
                changed = True
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return new_word, changed

    def train_from_texts(
        self,
        texts: Iterable[str],
        seed: Optional[int] = None,
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        progress_every_docs: int = 5000,
        progress_every_merges: int = 500,
        stop_requested: Optional[Callable[[], bool]] = None,
    ) -> BPETrainingResult:
        """Train byte-level BPE merges and vocabulary from a stream of UTF-8 documents."""
        if seed is not None:
            random.seed(seed)

        b2u = bytes_to_unicode()
        base_symbols = [b2u[i] for i in range(256)]
        vocab = TokenizerVocabulary.build_base_vocabulary(base_symbols, self.special_tokens)
        byte_to_tid = tuple(vocab.token_to_id[b2u[b]] for b in range(256))
        id_to_str: List[str] = vocab.ordered_tokens()

        # Stream documents one at a time, storing only deduplicated chunk bytes -> frequency.
        raw_chunk_freqs: Counter[bytes] = Counter()
        total_bytes = 0
        total_chunks = 0
        docs_processed = 0
        interrupted = False

        for text in texts:
            if stop_requested is not None and stop_requested():
                interrupted = True
                break
            if not isinstance(text, str) or not text:
                continue
            docs_processed += 1
            total_bytes += len(text.encode("utf-8", errors="replace"))
            for chunk in pretokenize(text):
                raw_bytes = chunk.encode("utf-8", errors="replace")
                if raw_bytes:
                    raw_chunk_freqs[raw_bytes] += 1
                    total_chunks += 1
            if progress_callback is not None and progress_every_docs > 0 and docs_processed % progress_every_docs == 0:
                progress_callback(
                    "pretokenize",
                    {
                        "docs_processed": docs_processed,
                        "total_bytes": total_bytes,
                        "total_chunks": total_chunks,
                        "unique_chunks": len(raw_chunk_freqs),
                    },
                )

        words: List[List[int]] = []
        freqs: List[int] = []
        pair_counts: Dict[int, int] = defaultdict(int)
        pair_to_wids: Dict[int, Set[int]] = defaultdict(set)

        for raw_bytes, freq in raw_chunk_freqs.items():
            if len(raw_bytes) < 2:
                continue
            wid = len(words)
            w_ids = [byte_to_tid[b] for b in raw_bytes]
            words.append(w_ids)
            freqs.append(freq)
            for j in range(len(w_ids) - 1):
                pk = (w_ids[j] << _PAIR_SHIFT) | w_ids[j + 1]
                pair_counts[pk] += freq
                pair_to_wids[pk].add(wid)

        unique_chunks_count = len(raw_chunk_freqs)
        del raw_chunk_freqs

        # Min-heap over (-count, str_a, str_b, packed_pair) preserves exact lexicographic tie-breaking.
        heap: List[Tuple[int, str, str, int]] = [
            (-cnt, id_to_str[pk >> _PAIR_SHIFT], id_to_str[pk & _PAIR_MASK], pk)
            for pk, cnt in pair_counts.items()
            if cnt >= self.min_frequency
        ]
        heapq.heapify(heap)

        if progress_callback is not None:
            progress_callback(
                "index_ready",
                {
                    "docs_processed": docs_processed,
                    "unique_chunks": unique_chunks_count,
                    "mergeable_words": len(words),
                    "candidate_pairs": len(heap),
                },
            )

        merges: List[Tuple[str, str]] = []
        target_merges = self.vocab_size - len(vocab)

        while len(vocab) < self.vocab_size and heap:
            if stop_requested is not None and stop_requested():
                interrupted = True
                break

            neg_cnt, sa, sb, pk = heapq.heappop(heap)
            actual_cnt = pair_counts.get(pk, 0)
            if actual_cnt < self.min_frequency:
                continue
            if actual_cnt != -neg_cnt:
                heapq.heappush(heap, (-actual_cnt, sa, sb, pk))
                continue

            a = pk >> _PAIR_SHIFT
            b = pk & _PAIR_MASK
            merged_token = sa + sb
            merges.append((sa, sb))
            m_id = vocab.add_token(merged_token, is_special=False)
            id_to_str.append(merged_token)

            affected_wids = pair_to_wids.pop(pk, ())
            pair_counts.pop(pk, None)
            touched_new: Set[int] = set()

            for wid in affected_wids:
                old_word = words[wid]
                n = len(old_word)
                if n < 2 or a not in old_word:
                    continue

                new_word, changed = self._merge_pair_in_list(old_word, a, b, m_id)
                if not changed:
                    continue

                freq = freqs[wid]
                for j in range(n - 1):
                    opk = (old_word[j] << _PAIR_SHIFT) | old_word[j + 1]
                    if opk != pk:
                        nv = pair_counts[opk] - freq
                        if nv <= 0:
                            pair_counts.pop(opk, None)
                        else:
                            pair_counts[opk] = nv

                words[wid] = new_word
                nn = len(new_word)
                for j in range(nn - 1):
                    t1 = new_word[j]
                    t2 = new_word[j + 1]
                    npk = (t1 << _PAIR_SHIFT) | t2
                    pair_counts[npk] += freq
                    # Only pairs containing newly minted m_id can gain frequency or need new wid indexing.
                    if t1 == m_id or t2 == m_id:
                        pair_to_wids[npk].add(wid)
                        touched_new.add(npk)

            for npk in touched_new:
                cnt = pair_counts.get(npk, 0)
                if cnt >= self.min_frequency:
                    heapq.heappush(
                        heap,
                        (-cnt, id_to_str[npk >> _PAIR_SHIFT], id_to_str[npk & _PAIR_MASK], npk),
                    )

            if progress_callback is not None and progress_every_merges > 0 and len(merges) % progress_every_merges == 0:
                progress_callback(
                    "merge",
                    {
                        "merges_done": len(merges),
                        "target_merges": target_merges,
                        "vocab_size": len(vocab),
                        "last_pair_freq": actual_cnt,
                    },
                )

        return BPETrainingResult(
            vocabulary=vocab,
            merges=merges,
            target_vocab_size=self.vocab_size,
            achieved_vocab_size=len(vocab),
            reached_target_vocab=(len(vocab) == self.vocab_size),
            num_corpus_chunks=total_chunks,
            unique_corpus_chunks=unique_chunks_count,
            total_bytes_processed=total_bytes,
            interrupted=interrupted,
        )
