"""Initialize an ORBIT-LLM model from JSON config and display parameter counts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.utilities import resolve_device, set_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize ORBIT-LLM and print parameter summary.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model_config.json",
        help="Path to model JSON config.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    config = ORBITConfig.from_json(args.config)
    model = ORBITModel(config).to(device)
    summary = model.parameter_summary()

    print("=" * 64)
    print(f"Initialized {config.model_name} v{config.version} on {device}")
    print(f"Total Parameters     : {summary['total_parameters']:,}")
    print(f"Trainable Parameters : {summary['trainable_parameters']:,}")
    print(f"Tied Embeddings      : {summary['tied_word_embeddings']}")
    print("Component Breakdown  :")
    for k, v in summary["breakdown"].items():
        print(f"  - {k:<22}: {v:,}")
    print("Note: Parameters are randomly initialized (UNTRAINED).")
    print("=" * 64)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
