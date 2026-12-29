"""Phase 5 tests for sampling strategies and autoregressive generation."""

from __future__ import annotations

import pytest
import torch

from orbit.generation import (
    AutoregressiveGenerator,
    GenerationConfig,
    apply_no_repeat_ngram_blocking,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
    compute_blocked_ngram_tokens,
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


def test_repetition_penalty_positive_negative_and_empty_history() -> None:
    # Tokens: 0 (+4.0), 1 (-2.0), 2 (0.0), 3 (+3.0 unpenalized)
    logits = torch.tensor([[4.0, -2.0, 0.0, 3.0]])

    # Penalty=1.0 is a strict no-op; empty history is also a no-op
    assert torch.equal(apply_repetition_penalty(logits, [0, 1], repetition_penalty=1.0), logits)
    assert torch.equal(apply_repetition_penalty(logits, [], repetition_penalty=2.0), logits)
    assert torch.equal(apply_repetition_penalty(logits, None, repetition_penalty=2.0), logits)

    # Penalty=2.0 divides positive logit (4.0 -> 2.0) and multiplies negative logit (-2.0 -> -4.0);
    # zero stays zero and unpenalized token 3 stays 3.0 (overtaking token 0!).
    pen = apply_repetition_penalty(logits, [0, 1, 2], repetition_penalty=2.0)
    assert torch.allclose(pen, torch.tensor([[2.0, -4.0, 0.0, 3.0]]))
    picked = sample_next_token(logits, strategy="greedy", repetition_penalty=2.0, penalty_history=[0, 1, 2])
    assert int(picked.item()) == 3


def test_compute_and_apply_no_repeat_ngrams_sizes_and_safe_fallback() -> None:
    assert compute_blocked_ngram_tokens([], no_repeat_ngram_size=3) == set()
    assert compute_blocked_ngram_tokens([1, 2, 3, 1, 2], no_repeat_ngram_size=0) == set()
    # n=1 blocks every token in history
    assert compute_blocked_ngram_tokens([5, 6, 5], no_repeat_ngram_size=1) == {5, 6}
    # n=2 blocks tokens following the last token 2 -> {3}
    assert compute_blocked_ngram_tokens([1, 2, 3, 4, 2], no_repeat_ngram_size=2) == {3}
    # n=3 blocks tokens following (1, 2) -> {3}
    assert compute_blocked_ngram_tokens([1, 2, 3, 4, 1, 2], no_repeat_ngram_size=3) == {3}
    # n=4 checks 3-token suffix (2, 3, 4) -> {5}
    assert compute_blocked_ngram_tokens([2, 3, 4, 5, 9, 2, 3, 4], no_repeat_ngram_size=4) == {5}

    logits = torch.tensor([[1.0, 5.0, 4.0, 2.0]])
    blocked_n1 = apply_no_repeat_ngram_blocking(logits, [0, 1], no_repeat_ngram_size=1)
    assert torch.isneginf(blocked_n1[0, 0]) and torch.isneginf(blocked_n1[0, 1])
    assert torch.isfinite(blocked_n1[0, 2]) and torch.isfinite(blocked_n1[0, 3])
    with pytest.raises(ValueError):
        apply_no_repeat_ngram_blocking(logits, [0, 1, 9], no_repeat_ngram_size=1)

    logits5 = torch.tensor([[1.0, 5.0, 4.0, 2.0, 0.5]])
    masked = apply_no_repeat_ngram_blocking(logits5, [1, 2, 1], no_repeat_ngram_size=2)
    assert torch.isneginf(masked[0, 2])
    assert torch.isfinite(masked[0, 3])

    # Safe fallback when ALL candidate tokens in vocabulary become blocked (n=1, history=[0,1,2,3])
    tiny_logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    safe = apply_no_repeat_ngram_blocking(tiny_logits, [0, 1, 2, 3], no_repeat_ngram_size=1)
    assert torch.isfinite(safe).all()
    next_tok = sample_next_token(
        tiny_logits,
        strategy="top_p",
        temperature=0.8,
        top_k=2,
        top_p=0.9,
        no_repeat_ngram_size=1,
        ngram_history=[0, 1, 2, 3],
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= int(next_tok.item()) < 4


def test_repetition_controls_exclude_prompt_by_default_and_block_loops(gen_model: ORBITModel) -> None:
    # Force model logits to strongly prefer token 5, with 6 second, 7 third
    with torch.no_grad():
        gen_model.lm_head.weight.zero_()
        gen_model.final_norm.weight.fill_(1.0)
        if hasattr(gen_model.final_norm, "bias") and gen_model.final_norm.bias is not None:
            gen_model.final_norm.bias.fill_(1.0)
        gen_model.lm_head.weight[5].fill_(10.0)
        gen_model.lm_head.weight[6].fill_(8.0)
        gen_model.lm_head.weight[7].fill_(4.0)

    generator = AutoregressiveGenerator(gen_model)

    # Without controls, greedy loops on token 5
    base = generator.generate([1, 5, 5], GenerationConfig(max_new_tokens=6, strategy="greedy", stop_on_eos=False))
    assert base.generated_ids == [5, 5, 5, 5, 5, 5]

    # Prompt has [1, 5, 5]; with penalize_prompt_tokens=False (default), step 0 STILL emits 5 (not penalized/blocked yet),
    # then n=2 on generated history [5] blocks 5 on step 1 -> forces 6!
    gen_excl = generator.generate(
        [1, 5, 5],
        GenerationConfig(
            max_new_tokens=5,
            strategy="greedy",
            no_repeat_ngram_size=1,
            penalize_prompt_tokens=False,
            stop_on_eos=False,
        ),
    )
    assert gen_excl.generated_ids[0] == 5
    assert gen_excl.generated_ids[1] == 6
    assert len(set(gen_excl.generated_ids)) == len(gen_excl.generated_ids)

    # With penalize_prompt_tokens=True, prompt token 5 IS penalized/blocked even on step 0!
    gen_incl = generator.generate(
        [1, 5, 5],
        GenerationConfig(
            max_new_tokens=3,
            strategy="greedy",
            no_repeat_ngram_size=1,
            penalize_prompt_tokens=True,
            stop_on_eos=False,
        ),
    )
    assert gen_incl.generated_ids[0] == 6

    # Check n=3 no-repeat blocking over multi-step generation never produces a repeated 3-gram
    cfg3 = GenerationConfig(
        max_new_tokens=12,
        strategy="top_p",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        seed=42,
        stop_on_eos=False,
    )
    res3 = generator.generate([1, 4, 5], cfg3)
    trigrams = [tuple(res3.generated_ids[i : i + 3]) for i in range(len(res3.generated_ids) - 2)]
    assert len(trigrams) == len(set(trigrams))

    # Fixed-seed reproducibility with both controls active
    res3_dup = generator.generate([1, 4, 5], cfg3)
    assert res3.generated_ids == res3_dup.generated_ids


def test_repetition_controls_preserve_eos_and_work_with_topk_topp(gen_model: ORBITModel) -> None:
    # Make token 2 (EOS) highest unless blocked, verify EOS stops when not previously generated
    with torch.no_grad():
        gen_model.lm_head.weight.zero_()
        gen_model.final_norm.weight.fill_(1.0)
        if hasattr(gen_model.final_norm, "bias") and gen_model.final_norm.bias is not None:
            gen_model.final_norm.bias.fill_(1.0)
        gen_model.lm_head.weight[2].fill_(10.0)

    generator = AutoregressiveGenerator(gen_model)
    res = generator.generate(
        [1, 2, 2],  # even with EOS in prompt, prompt excluded by default
        GenerationConfig(
            max_new_tokens=8,
            strategy="top_p",
            top_k=10,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            seed=11,
            stop_on_eos=True,
        ),
    )
    assert res.stopped_on_eos is True
    assert res.generated_ids == [2]


def test_invalid_repetition_and_ngram_values_rejected() -> None:
    for bad_pen in (0.99, 0.0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            GenerationConfig(repetition_penalty=bad_pen)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            apply_repetition_penalty(torch.zeros((1, 8)), [1], repetition_penalty=bad_pen)  # type: ignore[arg-type]

    for bad_ngram in (-1, 2.5, True):
        with pytest.raises(ValueError):
            GenerationConfig(no_repeat_ngram_size=bad_ngram)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_blocked_ngram_tokens([1, 2], no_repeat_ngram_size=bad_ngram)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        GenerationConfig(penalize_prompt_tokens="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "device_name",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_repetition_controls_cpu_and_cuda_parity(gen_model: ORBITModel, device_name: str) -> None:
    model = gen_model.to(torch.device(device_name))
    generator = AutoregressiveGenerator(model)
    cfg = GenerationConfig(
        max_new_tokens=16,
        strategy="top_p",
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        seed=123,
        stop_on_eos=False,
    )
    r1 = generator.generate([1, 3, 4], cfg)
    r2 = generator.generate([1, 3, 4], cfg)
    assert r1.generated_ids == r2.generated_ids
    assert r1.tokens_generated == 16
    trigrams = [tuple(r1.generated_ids[i : i + 3]) for i in range(len(r1.generated_ids) - 2)]
    assert len(trigrams) == len(set(trigrams))


def test_utf8_byte_protection_and_high_conf_soft_guard() -> None:
    """Verify UTF-8 partial-byte exemption prevents symbol corruption and soft guard stops tail noise."""
    # Case 1: Exempt partial UTF-8 token IDs (e.g. lead=10, cont=11) from n-gram blocking & rep penalty
    logits = torch.tensor([[0.1] * 20])
    logits[0, 11] = 8.0
    logits[0, 12] = 2.0
    hist = [5, 10, 11, 5, 10]  # (5, 10, 11) already in history!
    blocked_default = apply_no_repeat_ngram_blocking(logits, hist, no_repeat_ngram_size=3)
    assert torch.isneginf(blocked_default[0, 11])

    blocked_safe = apply_no_repeat_ngram_blocking(
        logits, hist, no_repeat_ngram_size=3, exempt_token_ids={10, 11}
    )
    assert torch.isfinite(blocked_safe[0, 11]) and float(blocked_safe[0, 11]) == pytest.approx(8.0)

    # Case 2: High-confidence soft guard prevents P=0.99998 blocking from amplifying 1e-6 tail token
    logits_spike = torch.full((1, 20), -10.0)
    logits_spike[0, 15] = 6.0  # softmax > 0.9999
    logits_spike[0, 9] = -5.0  # unrelated noise tail (< 0.005)
    hist_spike = [4, 7, 15, 4, 7]
    hard_blocked = apply_no_repeat_ngram_blocking(logits_spike, hist_spike, no_repeat_ngram_size=3)
    assert int(torch.argmax(hard_blocked, dim=-1).item()) == 9

    soft_guarded = apply_no_repeat_ngram_blocking(
        logits_spike,
        hist_spike,
        no_repeat_ngram_size=3,
        high_conf_soft_threshold=0.95,
        min_remaining_prob=0.005,
        soft_penalty=6.0,
    )
    assert torch.isfinite(soft_guarded[0, 15])
    assert float(soft_guarded[0, 15]) == pytest.approx(0.0)  # 6.0 - 6.0 > -5.0 tail noise

    # Invalid configuration validation
    with pytest.raises(ValueError):
        GenerationConfig(protect_utf8_bytes="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GenerationConfig(ngram_soft_guard_threshold=0.0)
    with pytest.raises(ValueError):
        GenerationConfig(ngram_soft_guard_threshold=1.5)


def test_generator_protects_incomplete_utf8_mid_character() -> None:
    """Verify AutoregressiveGenerator pauses n-gram/rep controls mid-UTF-8 byte sequence."""
    from pathlib import Path
    from orbit.tokenizer import ORBITTokenizer

    tok = ORBITTokenizer.load(Path(__file__).resolve().parents[1] / "checkpoints" / "tokenizer_production_v1")
    mult_ids = tok.encode("×", add_bos=False, add_eos=False)  # [199, 155]
    assert len(mult_ids) == 2
    lead_id, cont_id = mult_ids

    cfg = ORBITConfig(vocab_size=tok.vocab_size, n_layers=1, n_heads=2, d_model=16, context_length=32, d_ff=32, dropout=0.0)
    m = ORBITModel(cfg)
    with torch.no_grad():
        m.lm_head.weight.zero_()
        m.final_norm.weight.fill_(1.0)
        if getattr(m.final_norm, "bias", None) is not None:
            m.final_norm.bias.fill_(1.0)
        m.lm_head.weight[cont_id].fill_(10.0)
        m.lm_head.weight[50].fill_(5.0)

    gen_safe = AutoregressiveGenerator(m, tokenizer=tok)
    # Prompt already contains [36, lead_id, cont_id, ..., 36, lead_id] -> next token MUST complete cont_id cleanly!
    space_id = tok.encode(" ", add_bos=False, add_eos=False)[0]
    prompt_ids = [tok.bos_token_id, space_id, lead_id, cont_id, 50, space_id, lead_id]
    res = gen_safe.generate(
        prompt_ids,
        GenerationConfig(
            max_new_tokens=1,
            strategy="greedy",
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            penalize_prompt_tokens=True,
            protect_utf8_bytes=True,
            stop_on_eos=False,
        ),
    )
    assert res.generated_ids == [cont_id]
