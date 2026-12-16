"""CLI script to train and save the ORBIT Byte-Level BPE tokenizer from a corpus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.tokenizer import ORBITTokenizer


def _collect_texts(corpus_path: Path) -> List[str]:
    if corpus_path.is_file():
        return [corpus_path.read_text(encoding="utf-8")]
    if corpus_path.is_dir():
        texts: List[str] = []
        for p in sorted(corpus_path.rglob("*.txt")):
            texts.append(p.read_text(encoding="utf-8"))
        if not texts:
            raise FileNotFoundError(f"No .txt files found in corpus directory: {corpus_path}")
        return texts
    raise FileNotFoundError(f"Corpus path not found: {corpus_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ORBIT-LLM Byte-Level BPE tokenizer.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "tokenizer_corpus",
        help="Path to a .txt file or directory of .txt files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tokenizer",
        help="Directory to save vocab.json, merges.txt, and tokenizer_config.json.",
    )
    parser.add_argument("--vocab-size", type=int, default=1000, help="Target vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum merge pair frequency.")
    args = parser.parse_args()

    texts = _collect_texts(args.corpus)
    tokenizer = ORBITTokenizer.train(
        texts=texts,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    saved_dir = tokenizer.save(args.output)
    print(f"Trained ORBITTokenizer: vocab_size={tokenizer.vocab_size}, merges={len(tokenizer.merges)}")
    print(f"Saved tokenizer artifacts to: {saved_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
