"""Phase 2 tests for the custom ORBIT Byte-Level BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from orbit.tokenizer import ORBITTokenizer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = ROOT / "data" / "tokenizer_corpus" / "sample_multilingual.txt"


@pytest.fixture(scope="module")
def trained_tokenizer() -> ORBITTokenizer:
    corpus_text = SAMPLE_CORPUS.read_text(encoding="utf-8")
    # Repeat corpus lightly so BPE merges form across multilingual chunks cleanly
    return ORBITTokenizer.train(
        texts=[corpus_text] * 3,
        vocab_size=800,
        min_frequency=2,
    )


def test_bpe_training_actually_learns_merges(trained_tokenizer: ORBITTokenizer) -> None:
    assert trained_tokenizer.vocab_size > 260
    assert len(trained_tokenizer.merges) > 50
    assert trained_tokenizer.pad_token_id == 0
    assert trained_tokenizer.bos_token_id == 1
    assert trained_tokenizer.eos_token_id == 2
    assert trained_tokenizer.unk_token_id == 3


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The quick brown fox jumps over the lazy dog.",
        "నమస్కారం! తెలుగు భాష చాలా మధురమైనది.",
        "नमस्ते! हिन्दी एक सुंदर भाषा है।",
        "Mixed: ORBIT-LLM tests తెలుగు and हिन्दी together in 2026!",
        "0 1 42 3.14159 -273.15 1,000,000",
        "E = m * c^2; ∑_{i=1}^{n} i = n(n+1)/2; ∀x ∈ ℝ, x² ≥ 0",
        "def forward(x):\n    return [i ** 2 for i in range(len(x)) if i % 2 == 0]",
        "Hello, world! ... --- ??? (a/b) [0:10] {k: 'v'} @#$%^&*",
        "Unicode: 🚀 🤖 α β γ δ Ω — café naïve façade 日本語",
    ],
)
def test_roundtrip_diverse_inputs(trained_tokenizer: ORBITTokenizer, text: str) -> None:
    ids = trained_tokenizer.encode(text)
    assert all(isinstance(i, int) and 0 <= i < trained_tokenizer.vocab_size for i in ids)
    decoded = trained_tokenizer.decode(ids)
    assert decoded == text


def test_special_tokens_handling(trained_tokenizer: ORBITTokenizer) -> None:
    text = "Hello ORBIT"
    ids = trained_tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == trained_tokenizer.bos_token_id
    assert ids[-1] == trained_tokenizer.eos_token_id
    assert trained_tokenizer.decode(ids, skip_special_tokens=True) == text
    assert trained_tokenizer.decode(ids, skip_special_tokens=False) == f"<|bos|>{text}<|eos|>"

    literal_ids = trained_tokenizer.encode("<|bos|>test<|eos|>")
    assert literal_ids[0] == trained_tokenizer.bos_token_id
    assert literal_ids[-1] == trained_tokenizer.eos_token_id


def test_save_and_load_exact_reproducibility(trained_tokenizer: ORBITTokenizer, tmp_path: Path) -> None:
    save_dir = trained_tokenizer.save(tmp_path / "tok")
    reloaded = ORBITTokenizer.load(save_dir)

    assert reloaded.vocab_size == trained_tokenizer.vocab_size
    assert reloaded.merges == trained_tokenizer.merges

    samples = [
        "ORBIT-LLM v0.1",
        "తెలుగు మరియు हिन्दी",
        "def f(x): return x + 1",
    ]
    for s in samples:
        assert reloaded.encode(s) == trained_tokenizer.encode(s)
        assert reloaded.decode(reloaded.encode(s)) == s


def test_malformed_and_unknown_input_safety(trained_tokenizer: ORBITTokenizer) -> None:
    with pytest.raises(TypeError):
        trained_tokenizer.encode(12345)  # type: ignore[arg-type]

    # Out-of-range / invalid token IDs must not crash decode
    out = trained_tokenizer.decode([999999, -5])
    assert "\ufffd" in out

    # Lone surrogate character handled safely without UnicodeEncodeError
    surrogate_text = "abc\ud800def"
    ids = trained_tokenizer.encode(surrogate_text)
    decoded = trained_tokenizer.decode(ids)
    assert decoded.startswith("abc") and decoded.endswith("def")
