"""CLI tool to run ORBIT-LLM streaming multilingual dataset preparation from a verified manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.data.pipeline import run_dataset_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ORBIT-LLM streaming ingest, cleaning, deduplication, and train/val split."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to verified dataset manifest JSON.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset_config.json",
        help="Path to dataset preparation config JSON.",
    )
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run_dataset_pipeline(
        manifest_path=args.manifest,
        raw_root=args.data_root / "raw",
        cleaned_root=args.data_root / "cleaned",
        dedup_root=args.data_root / "deduplicated",
        train_dir=args.data_root / "training",
        val_dir=args.data_root / "validation",
        manifests_dir=args.data_root / "manifests",
        config=cfg,
    )
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
