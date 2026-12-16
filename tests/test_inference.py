"""Phase 7 tests for the local ORBITInference engine and model_loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from orbit.inference import ORBITInference, load_model_bundle
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def test_local_inference_engine_end_to_end(tmp_path: Path) -> None:
    corpus = (ROOT / "data" / "sample" / "sample_corpus.txt").read_text(encoding="utf-8")
    tokenizer = ORBITTokenizer.train([corpus] * 2, vocab_size=400, min_frequency=2)
    tok_dir = tokenizer.save(tmp_path / "tok")

    cfg = ORBITConfig(
        vocab_size=500,
        n_layers=2,
        n_heads=4,
        d_model=32,
        context_length=32,
        d_ff=64,
        dropout=0.0,
    )
    model = ORBITModel(cfg)
    engine = ORBITInference(model=model, tokenizer=tokenizer, training_stage="random_init")

    assert engine.is_trained is False
    assert engine.warning_message is not None

    text_out = engine.generate("What is artificial intelligence?", max_tokens=12, seed=42)
    assert isinstance(text_out, str)

    details = engine.generate_with_metrics(
        "ORBIT-LLM test",
        max_tokens=10,
        strategy="greedy",
        stop_on_eos=False,
    )
    assert details.tokens_generated == 10
    assert details.prompt_tokens >= 1
    assert details.tokens_per_second > 0
    assert details.is_trained is False

    # Save checkpoint and reload via load_model_bundle
    ckpt_path = save_checkpoint(
        path=tmp_path / "ckpt.pt",
        model=model,
        tokenizer_metadata=tokenizer.metadata(),
        training_stage="smoke_training",
    )
    bundle = load_model_bundle(tokenizer_dir=tok_dir, checkpoint_path=ckpt_path, device="cpu")
    assert bundle.training_stage == "smoke_training"
    assert bundle.checkpoint_name == "ckpt.pt"


def test_inference_rejects_mismatched_larger_tokenizer() -> None:
    tokenizer = ORBITTokenizer.from_base_bytes()  # 260 tokens
    cfg = ORBITConfig(
        vocab_size=100,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=16,
        d_ff=32,
    )
    model = ORBITModel(cfg)
    with pytest.raises(ValueError):
        ORBITInference(model=model, tokenizer=tokenizer)
