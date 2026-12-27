"""CLI script for local ORBIT-LLM inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orbit.inference import ORBITInference, load_model_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local ORBIT-LLM inference.")
    parser.add_argument("--prompt", type=str, required=True, help="Input prompt text.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "tokenizer_smoke",
        help="Path to saved ORBIT tokenizer directory.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model_config_small.json",
        help="Path to model JSON config (used when --checkpoint is not given).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint .pt path.")
    parser.add_argument("--max-tokens", type=int, default=32, help="Maximum new tokens to generate.")
    parser.add_argument("--strategy", type=str, default="top_p", choices=["greedy", "temperature", "top_k", "top_p"])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Token repetition penalty (>= 1.0, 1.0 disables).")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0, help="Block repeated n-grams of this size (0 disables).")
    parser.add_argument("--penalize-prompt-tokens", action="store_true", help="Apply repetition controls to prompt tokens too.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    bundle = load_model_bundle(
        tokenizer_dir=args.tokenizer,
        model_config_path=args.config if args.checkpoint is None else None,
        checkpoint_path=args.checkpoint,
        device=args.device,
        seed=args.seed,
    )
    engine = ORBITInference(
        model=bundle.model,
        tokenizer=bundle.tokenizer,
        training_stage=bundle.training_stage,
        checkpoint_name=bundle.checkpoint_name,
    )
    res = engine.generate_with_metrics(
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        penalize_prompt_tokens=args.penalize_prompt_tokens,
    )

    print("=" * 72)
    print(f"Model         : {engine.model.config.model_name} ({engine.model.count_parameters():,} params)")
    print(f"Stage         : {res.training_stage} (trained={res.is_trained}) on {res.device}")
    if res.warning:
        print(f"Warning       : {res.warning}")
    print(f"Prompt        : {res.prompt!r} ({res.prompt_tokens} tokens)")
    print(f"Generated     : {res.generated_text!r}")
    print(
        f"Metrics       : {res.tokens_generated} tokens in {res.elapsed_seconds:.3f}s "
        f"({res.tokens_per_second:.2f} tok/s), stopped_on_eos={res.stopped_on_eos}"
    )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
