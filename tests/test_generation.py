"""Phase 5 tests for sampling strategies and autoregressive generation."""

from __future__ import annotations

import pytest
import torch

from orbit.generation import (
    AutoregressiveGenerator,
    GenerationConfig,
    apply_top_k,
    apply_top_p,
    sample_next_token,
)
from orbit.model import ORBITConfig, ORBITModel


@pytest.fixture
def gen_model() -> ORBITModel:
    cfg = ORBITConfig(
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        d_model=32,
        context_length=16,
        d_ff=64,
        dropout=0.0,
        eos_token_id=2,
    )
    return ORBITModel(cfg)


def test_sampler_strategies_and_determinism() -> None:
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5, -1.0]])
    greedy = sample_next_token(logits, strategy="greedy")
    assert int(greedy.item()) == 1

    filtered_k = apply_top_k(logits, top_k=2)
    assert torch.isneginf(filtered_k[0, 0])
    assert not torch.isneginf(filtered_k[0, 1])
    assert not torch.isneginf(filtered_k[0, 2])

    filtered_p = apply_top_p(logits, top_p=0.5)
    assert not torch.isneginf(filtered_p[0, 1])

    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    s1 = sample_next_token(logits, strategy="top_p", temperature=0.9, top_k=3, top_p=0.9, generator=g1)
    s2 = sample_next_token(logits, strategy="top_p", temperature=0.9, top_k=3, top_p=0.9, generator=g2)
    assert int(s1.item()) == int(s2.item())


@pytest.mark.parametrize("strategy", ["greedy", "temperature", "top_k", "top_p"])
def test_generator_produces_valid_tokens_for_all_strategies(
    gen_model: ORBITModel, strategy: str
) -> None:
    generator = AutoregressiveGenerator(gen_model)
    cfg = GenerationConfig(
        max_new_tokens=10,
        strategy=strategy,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        seed=42,
        stop_on_eos=False,
    )
    res = generator.generate([1, 5, 9], cfg)
    assert res.tokens_generated == 10
    assert len(res.generated_ids) == 10
    assert all(0 <= tid < 64 for tid in res.generated_ids)
    assert res.elapsed_seconds > 0
    assert res.tokens_per_second > 0


def test_generator_context_sliding_window_and_prompt_limit(gen_model: ORBITModel) -> None:
    generator = AutoregressiveGenerator(gen_model)
    # Prompt length 10 + 12 new tokens = 22 > context_length (16); must work via sliding window
    res = generator.generate(
        list(range(10)),
        GenerationConfig(max_new_tokens=12, strategy="greedy", stop_on_eos=False),
    )
    assert res.tokens_generated == 12
    assert len(res.full_sequence) == 22

    # Prompt exceeding context_length rejected unless truncate_prompt=True
    with pytest.raises(ValueError):
        generator.generate(list(range(20)), GenerationConfig(max_new_tokens=4))

    res_trunc = generator.generate(
        list(range(20)),
        GenerationConfig(max_new_tokens=4, strategy="greedy", truncate_prompt=True, stop_on_eos=False),
    )
    assert res_trunc.prompt_length == 16
    assert res_trunc.tokens_generated == 4


def test_generator_stops_on_eos(gen_model: ORBITModel) -> None:
    # Force lm_head bias/weights so EOS token (id=2) always wins greedy argmax
    with torch.no_grad():
        gen_model.lm_head.weight.zero_()
        # Make token 2 embedding or final projection unused? lm_head has no bias,
        # so set token 2 row of lm_head.weight large & positive aligned with final_norm output.
        gen_model.final_norm.weight.fill_(1.0)
        if hasattr(gen_model.final_norm, "bias") and gen_model.final_norm.bias is not None:
            gen_model.final_norm.bias.fill_(1.0)
        gen_model.lm_head.weight[2].fill_(10.0)

    generator = AutoregressiveGenerator(gen_model)
    res = generator.generate([1, 4], GenerationConfig(max_new_tokens=10, strategy="greedy", stop_on_eos=True))
    assert res.stopped_on_eos is True
    assert res.generated_ids == [2]
    assert res.tokens_generated == 1
