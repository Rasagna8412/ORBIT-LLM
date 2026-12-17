"""CLI tool to compute streaming data quality diagnostics on any TXT/JSONL dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data import DatasetValidator
from orbit.tokenizer import ORBITTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate dataset quality and language distribution.")
    parser.add_argument("--target", type=Path, required=True, help="Directory or file to inspect.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional saved ORBITTokenizer directory for exact token counts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path to save quality report.",
    )
    args = parser.parse_args()

    tokenizer: Optional[ORBITTokenizer] = None
    if args.tokenizer is not None:
        tokenizer = ORBITTokenizer.load(args.tokenizer)

    validator = DatasetValidator(tokenizer=tokenizer)
    report = validator.validate_path(args.target)
    if args.output is not None:
        report.save_json(args.output)

    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
