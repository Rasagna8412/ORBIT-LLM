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

    # Verify repetition_penalty and no_repeat_ngram_size through ORBITInference.generate & generate_with_metrics
    rep_run1 = engine.generate_with_metrics(
        "ORBIT-LLM test",
        max_tokens=12,
        strategy="top_p",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        seed=77,
        stop_on_eos=False,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt_tokens=False,
    )
    rep_run2 = engine.generate(
        "ORBIT-LLM test",
        max_tokens=12,
        strategy="top_p",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        seed=77,
        stop_on_eos=False,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt_tokens=False,
    )
    assert rep_run1.tokens_generated == 12
    assert rep_run1.generated_text == rep_run2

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


def test_inference_generate_from_turns_canonical_alignment() -> None:
    """Verify ORBITInference.generate_from_turns aligns multi-turn tokens across EN/HI/TE/TA."""
    from orbit.training import encode_sft_turns

    prod_tok_dir = ROOT / "checkpoints" / "tokenizer_production_v1"
    tok = ORBITTokenizer.load(prod_tok_dir)
    cfg = ORBITConfig(
        vocab_size=tok.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=128,
        d_ff=32,
        dropout=0.0,
    )
    engine = ORBITInference(model=ORBITModel(cfg), tokenizer=tok, training_stage="random_init")

    turns = [
        {"role": "user", "content": "ఏది పెద్ద సంఖ్య: 15 లేదా 9?"},
        {"role": "assistant", "content": "15 పెద్ద సంఖ్య."},
        {"role": "user", "content": "రెండింటిని కలపండి."},
    ]
    full_turns = turns + [{"role": "assistant", "content": "24."}]
    sft_inp, _, _ = encode_sft_turns(tok, full_turns, context_length=128)
    inf_ids = engine.encode_conversation_prompt(turns)
    assert sft_inp[: len(inf_ids)] == inf_ids

    res = engine.generate_from_turns_with_metrics(
        turns,
        max_tokens=8,
        strategy="top_p",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        ngram_soft_guard_threshold=0.95,
        protect_utf8_bytes=True,
        seed=42,
        stop_on_eos=False,
    )
    assert res.prompt_tokens == len(inf_ids)
    assert res.tokens_generated == 8
    assert res.prompt.endswith("\nA:")
