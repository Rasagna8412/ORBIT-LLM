"""Tests for Phase 13 sharded uint16 memmap datasets and packed document-boundary masking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from orbit.data import (
    DocumentMemmapDataset,
    MemmapTokenDataset,
    MultiShardMemmapDataset,
    ShardedMemmapWriter,
    build_document_causal_mask,
)
from orbit.model.orbit_model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.dataloader import create_dataloader


def test_sharded_memmap_writer_uint16_boundaries_and_provenance(tmp_path: Path) -> None:
    tok_dir = Path(__file__).resolve().parents[1] / "checkpoints" / "tokenizer_production_v1"
    tok = ORBITTokenizer.load(tok_dir)
    assert tok.vocab_size == 8000

    docs = [
        ("en", "ORBIT-LLM prepares memory-mapped token shards cleanly."),
        ("te", "తెలుగు భాష కోసం స్పష్టమైన టోకెన్ డేటాసెట్ నిర్మాణం."),
        ("hi", "हिन्दी पाठ के लिए मेममैप आधारित प्रशिक्षण डेटा।"),
        ("ta", "தமிழ் உரைக்கான நினைவக-படமிட்ட டோக்கன் தொகுப்பு."),
        ("mixed", "Mixed తెలుగు हिन्दी தமிழ் 🚀 def f(x): return x"),
    ] * 25

    out_dir = tmp_path / "tok_shards"
    # Small threshold forces rotation across multiple shards while never tearing a single document.
    with ShardedMemmapWriter(
        output_dir=out_dir,
        prefix="test_tokens",
        vocab_size=tok.vocab_size,
        max_tokens_per_shard=1024,
        special_token_ids={"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "unk_token_id": 3},
    ) as writer:
        for i, (lang, text) in enumerate(docs):
            ids = tok.encode(text, add_bos=True, add_eos=True, parse_special_tokens=False)
            writer.append_document(
                ids,
                doc_meta={"doc_id": f"d_{i}", "declared_language": lang, "license": "cc-by-4.0"},
            )
        summaries = writer.close()

    assert len(summaries) >= 2
    assert all(s["dtype"] == "uint16" for s in summaries)
    assert all(0 <= s["min_token_id"] <= s["max_token_id"] < 8000 for s in summaries)
    assert sum(s["num_documents"] for s in summaries) == len(docs)

    # Read back directly from memmap .bin + .idx.npy and verify exact document reconstruction.
    reconstructed: list[str] = []
    for s in summaries:
        mm = np.memmap(s["bin_path"], dtype=np.uint16, mode="r", shape=(s["total_tokens"],))
        bounds = np.load(s["idx_path"], mmap_mode="r")
        try:
            for start_tok, tok_len in bounds:
                doc_ids = mm[int(start_tok) : int(start_tok) + int(tok_len)].tolist()
                assert doc_ids[0] == tok.bos_token_id
                assert doc_ids[-1] == tok.eos_token_id
                reconstructed.append(tok.decode(doc_ids, skip_special_tokens=True))
        finally:
            mmap_obj = getattr(mm, "_mmap", None)
            del mm
            if mmap_obj is not None:
                mmap_obj.close()

    assert reconstructed == [t for _, t in docs]

    # Out-of-range token IDs must be rejected immediately.
    with pytest.raises(ValueError):
        with ShardedMemmapWriter(out_dir / "bad", prefix="bad", vocab_size=8000) as bad_w:
            bad_w.append_document([1, 8000, 2])


def test_packed_and_document_memmap_datasets_and_boundary_masking(tmp_path: Path) -> None:
    out_dir = tmp_path / "shards"
    # Build two shards with clear <bos>=1 ... <eos>=2 boundaries across documents.
    docs = [
        [1, 10, 11, 12, 2],
        [1, 20, 21, 22, 23, 2],
        [1, 30, 31, 32, 33, 34, 2],
    ]
    with ShardedMemmapWriter(out_dir, prefix="pack", vocab_size=8000, max_tokens_per_shard=1024) as w:
        for i, seq in enumerate(docs):
            w.append_document(seq, doc_meta={"doc_id": f"doc_{i}"})

    # 1. MultiShardMemmapDataset must mask EOS -> next BOS targets with -100 while preserving x -> EOS.
    with MultiShardMemmapDataset(out_dir, context_length=12, stride=12, eos_token_id=2) as packed_ds:
        x, y, seg_ids = packed_ds.get_with_document_ids(0)
        assert x.tolist() == [1, 10, 11, 12, 2, 1, 20, 21, 22, 23, 2, 1]
        assert y.tolist() == [10, 11, 12, 2, -100, 20, 21, 22, 23, 2, -100, 30]
        assert seg_ids.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2]

        block_mask = build_document_causal_mask(seg_ids)
        assert block_mask.shape == (12, 12)
        # Position 6 (doc 1) cannot attend to positions 0..4 (doc 0), nor future 7..11.
        assert not block_mask[6, :5].any()
        assert block_mask[6, 5] and block_mask[6, 6]
        assert not block_mask[6, 7:].any()

    # 2. 2D batched build_document_causal_mask + padding isolation
    batched_ids = torch.tensor([[0, 0, 1, 1, -1], [0, 0, 0, -1, -1]], dtype=torch.long)
    bmask = build_document_causal_mask(batched_ids)
    assert bmask.shape == (2, 1, 5, 5)
    assert not bmask[0, 0, 2, 0]  # doc 1 cannot see doc 0
    assert not bmask[0, 0, 2, 4]  # doc 1 cannot see pad
    assert bmask[0, 0, 4, 4]      # padded query keeps self diagonal for finite softmax

    # 3. DocumentMemmapDataset stays strictly inside single-document slices for unmodified ORBITModel
    with DocumentMemmapDataset(out_dir, context_length=8) as doc_ds:
        assert len(doc_ds) == 3
        loader = create_dataloader(doc_ds, batch_size=3, shuffle=False, pad_token_id=0, ignore_index=-100)
        bx, by, b_attn = next(iter(loader))

    cfg = ORBITConfig.from_json(Path(__file__).resolve().parents[1] / "configs" / "model_config_small.json")
    model = ORBITModel(cfg)
    model.eval()
    with torch.no_grad():
        out = model(bx, targets=by, attention_mask=b_attn)
    assert torch.isfinite(out.loss).item()
    assert out.logits.shape == (3, bx.size(1), cfg.vocab_size)
