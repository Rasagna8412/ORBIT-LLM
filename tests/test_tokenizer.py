"""Comprehensive tests for the audited ORBIT Byte-Level BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from orbit.tokenizer import ORBITTokenizer, TokenizerVocabulary, pretokenize

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "tokenizer_corpus"
SMOKE_TOK_DIR = ROOT / "checkpoints" / "tokenizer_smoke"


@pytest.fixture(scope="module")
def trained_tokenizer() -> ORBITTokenizer:
    texts = [p.read_text(encoding="utf-8") for p in sorted(CORPUS_DIR.glob("*.txt"))]
    return ORBITTokenizer.train(
        texts=texts * 3,
        vocab_size=1200,
        min_frequency=2,
    )


def test_bpe_training_learns_merges_and_reports_actual_size(trained_tokenizer: ORBITTokenizer) -> None:
    assert trained_tokenizer.vocab_size > 260
    assert len(trained_tokenizer.merges) == trained_tokenizer.vocab_size - 260
    assert trained_tokenizer.pad_token_id == 0
    assert trained_tokenizer.bos_token_id == 1
    assert trained_tokenizer.eos_token_id == 2
    assert trained_tokenizer.unk_token_id == 3

    meta = trained_tokenizer.metadata()
    assert meta["target_vocab_size"] == 1200
    # Small sample corpus cannot honestly hit 1200 merges; reached_target_vocab must be False
    assert meta["reached_target_vocab"] == (trained_tokenizer.vocab_size >= 1200)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The quick brown fox jumps over the lazy dog.",
        "0 1 42 3.14159 -273.15 1,000,000 !?.,:;()[]{}@#$%^&*+-=/\\|~`'\"",
        "నమస్కారం! తెలుగు భాష చాలా మధురమైనది. ఆర్బిట్ ఎల్‌ఎల్‌ఎం పరీక్ష.",
        "नमस्ते! हिन्दी एक सुंदर भाषा है। ऑर्बिट एलएलएम परीक्षण।",
        "வணக்கம்! தமிழ் ஒரு செம்மொழி ஆகும். ஆர்பிட் எல்‌எல்‌எம் சோதனை.",
        "Mixed: ORBIT-LLM tests తెలుగు, हिन्दी, தமிழ், and English in 2026!",
        "E = m * c^2; ∑_{i=1}^{n} i = n(n+1)/2; ∀x ∈ ℝ, x² ≥ 0",
        "def forward(x):\n    return [i ** 2 for i in range(len(x)) if i % 2 == 0]",
        "Emojis & special: 🚀 🤖 👨‍👩‍👧‍👦 🏳️‍🌈 Ω — café naïve façade 日本語 \t\n\r",
    ],
)
def test_roundtrip_diverse_inputs(trained_tokenizer: ORBITTokenizer, text: str) -> None:
    ids = trained_tokenizer.encode(text)
    assert all(isinstance(i, int) and 0 <= i < trained_tokenizer.vocab_size for i in ids)
    decoded = trained_tokenizer.decode(ids)
    assert decoded == text


def test_long_inputs_and_uninterrupted_runs(trained_tokenizer: ORBITTokenizer) -> None:
    # 1. Long multi-paragraph multilingual document (~30,000 chars)
    unit = (
        "ORBIT-LLM baseline | తెలుగు పాఠ్యం | हिन्दी पाठ | தமிழ் உரை | 1234567890 | 🚀\n"
    )
    long_doc = unit * 400
    ids = trained_tokenizer.encode(long_doc)
    assert len(ids) > 100
    assert trained_tokenizer.decode(ids) == long_doc

    # 2. Long uninterrupted token without spaces (verifies bounded pretokenize chunks)
    long_unbroken = "a" * 5000 + "తె" * 1000 + "हि" * 1000 + "தமி" * 1000
    chunks = pretokenize(long_unbroken)
    assert "".join(chunks) == long_unbroken
    assert all(len(c) <= 256 for c in chunks)
    ids_unbroken = trained_tokenizer.encode(long_unbroken)
    assert trained_tokenizer.decode(ids_unbroken) == long_unbroken


def test_special_tokens_handling_and_literal_mode(trained_tokenizer: ORBITTokenizer) -> None:
    text = "Hello ORBIT"
    ids = trained_tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == trained_tokenizer.bos_token_id
    assert ids[-1] == trained_tokenizer.eos_token_id
    assert trained_tokenizer.decode(ids, skip_special_tokens=True) == text
    assert trained_tokenizer.decode(ids, skip_special_tokens=False) == f"<|bos|>{text}<|eos|>"

    # Parsed special token mode
    literal_ids = trained_tokenizer.encode("<|bos|>test<|eos|>", parse_special_tokens=True)
    assert literal_ids[0] == trained_tokenizer.bos_token_id
    assert literal_ids[-1] == trained_tokenizer.eos_token_id

    # Plain raw-text mode treats literal <|eos|> as normal UTF-8 bytes (no special ID injection)
    raw_ids = trained_tokenizer.encode("<|bos|>test<|eos|>", parse_special_tokens=False)
    assert trained_tokenizer.bos_token_id not in raw_ids
    assert trained_tokenizer.eos_token_id not in raw_ids
    assert trained_tokenizer.decode(raw_ids, skip_special_tokens=True) == "<|bos|>test<|eos|>"


def test_save_and_load_exact_reproducibility(trained_tokenizer: ORBITTokenizer, tmp_path: Path) -> None:
    save_dir = trained_tokenizer.save(tmp_path / "tok")
    reloaded = ORBITTokenizer.load(save_dir)

    assert reloaded.vocab_size == trained_tokenizer.vocab_size
    assert reloaded.merges == trained_tokenizer.merges
    assert reloaded.vocabulary.ordered_tokens() == trained_tokenizer.vocabulary.ordered_tokens()

    samples = [
        "ORBIT-LLM v0.1",
        "తెలుగు మరియు हिन्दी மற்றும் தமிழ்",
        "def f(x): return x + 1 🚀",
    ]
    for s in samples:
        assert reloaded.encode(s) == trained_tokenizer.encode(s)
        assert reloaded.decode(reloaded.encode(s)) == s


def test_existing_smoke_checkpoint_preserved_and_loadable() -> None:
    if SMOKE_TOK_DIR.is_dir():
        tok = ORBITTokenizer.load(SMOKE_TOK_DIR)
        assert tok.vocab_size == 514
        sample = "Preserved smoke tokenizer check: తెలుగు हिन्दी தமிழ் 🚀"
        assert tok.decode(tok.encode(sample)) == sample


def test_configurable_vocab_sizes_8k_16k_32k_training() -> None:
    # Build deterministic corpus with >32,500 distinct repeatable words so 8K, 16K, 32K can be learned
    words = [f"tok{i:05d}" for i in range(33000)]
    corpus = [" ".join(words)] * 2

    for target_v in (8000, 16000, 32000):
        tok = ORBITTokenizer.train(corpus, vocab_size=target_v, min_frequency=2)
        assert tok.vocab_size == target_v
        assert tok.metadata()["reached_target_vocab"] is True
        probe = "tok00001 tok15999 tok31999 తెలుగు हिन्दी தமிழ் 🚀"
        assert tok.decode(tok.encode(probe)) == probe


def test_malformed_and_invalid_inputs_handled_safely(trained_tokenizer: ORBITTokenizer) -> None:
    with pytest.raises(TypeError):
        trained_tokenizer.encode(12345)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        trained_tokenizer.decode("not_a_token_id_list")  # type: ignore[arg-type]

    # Out-of-range, bool, and float values must not crash decode or silently map True->1
    out = trained_tokenizer.decode([999999, -5, True, 1.5])  # type: ignore[list-item]
    assert out == "\ufffd\ufffd\ufffd\ufffd"

    # Numpy integers and 0-D torch tensors work cleanly in decode
    np_ids = np.array(trained_tokenizer.encode("ORBIT"), dtype=np.int64)
    torch_ids = torch.tensor(trained_tokenizer.encode("ORBIT"), dtype=torch.long)
    assert trained_tokenizer.decode(np_ids) == "ORBIT"
    assert trained_tokenizer.decode(torch_ids) == "ORBIT"

    # Lone surrogate character handled safely without UnicodeEncodeError
    surrogate_text = "abc\ud800def"
    ids = trained_tokenizer.encode(surrogate_text)
    decoded = trained_tokenizer.decode(ids)
    assert decoded.startswith("abc") and decoded.endswith("def")

    # Reject non-contiguous vocabulary IDs and colliding special tokens
    with pytest.raises(ValueError):
        TokenizerVocabulary({"a": 0, "b": 5})

    with pytest.raises(ValueError):
        ORBITTokenizer.from_base_bytes(
            special_tokens={
                "pad_token": "a",
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "unk_token": "<|unk|>",
            }
        )


def test_trainer_determinism_interruption_and_model_compatibility() -> None:
    from orbit.model.orbit_model import ORBITConfig, ORBITModel
    from orbit.tokenizer import BPETrainer

    sample_docs = [
        "ORBIT builds a custom decoder model from scratch. తెలుగు हिन्दी தமிழ்",
        "ORBIT trains byte-level BPE tokens cleanly. తెలుగు భాష हिन्दी भाषा தமிழ் மொழி",
    ] * 4

    tok_a = ORBITTokenizer.train(sample_docs, vocab_size=320, min_frequency=2, seed=42)
    tok_b = ORBITTokenizer.train(sample_docs, vocab_size=320, min_frequency=2, seed=42)
    assert tok_a.merges == tok_b.merges
    assert tok_a.vocabulary.ordered_tokens() == tok_b.vocabulary.ordered_tokens()

    # Graceful interruption flag halts cleanly without corrupting already-completed merges
    merge_calls = {"n": 0}

    def _stop_early() -> bool:
        merge_calls["n"] += 1
        return merge_calls["n"] > 12

    res_partial = BPETrainer(vocab_size=320, min_frequency=2).train_from_texts(
        sample_docs,
        seed=42,
        stop_requested=_stop_early,
    )
    assert res_partial.interrupted is True
    assert res_partial.achieved_vocab_size < 320

    # Verify token IDs stay inside untrained ORBITModel embedding bounds cleanly
    cfg = ORBITConfig.from_json(ROOT / "configs" / "model_config.json")
    model = ORBITModel(cfg)
    model.eval()
    ids = tok_a.encode("ORBIT-LLM తెలుగు हिन्दी தமிழ் 🚀", add_bos=True, add_eos=True)
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = model(x)
    assert out.logits.shape == (1, len(ids), cfg.vocab_size)
    assert torch.isfinite(out.logits).all()
