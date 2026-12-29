"""Phase 28 tests for SFT dataset encoding, assistant-only loss masking, splitting, and launcher safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import (
    COMPACT_ROLE_FORMAT,
    SFTChatFormat,
    SFTDataset,
    collate_sft_batch,
    create_sft_dataloader,
    encode_inference_turns,
    encode_sft_turns,
    evaluate_sft_by_language,
    group_aware_sft_split,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from scripts.sft import (
    SFTRunConfig,
    _assert_safe_sft_checkpoint_dir,
    launch_sft,
    main as sft_main,
)


PROD_TOKENIZER_DIR = ROOT / "checkpoints" / "tokenizer_production_v1"


def _tiny_config(vocab_size: int = 128, context_length: int = 64) -> ORBITConfig:
    return ORBITConfig(
        vocab_size=vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=context_length,
        d_ff=32,
        dropout=0.0,
    )


def _load_prod_tokenizer() -> ORBITTokenizer:
    return ORBITTokenizer.load(PROD_TOKENIZER_DIR)


def test_single_turn_multilingual_encoding_and_roundtrip() -> None:
    """Verify EN, HI, TE, TA single-turn SFT encoding preserves UTF-8, BOS/EOS, and masks prompts."""
    tok = _load_prod_tokenizer()
    samples = [
        ("en", "Explain gravity simply.", "Gravity pulls objects with mass toward each other."),
        ("hi", "सूर्य क्या है?", "सूर्य हमारे सौर मंडल के केंद्र में स्थित एक तारा है।"),
        ("te", "నీరు ఎందుకు అవసరం?", "జీవులన్నీ బ్రతకడానికి స్వచ్ఛమైన నీరు ఎంతో అవసరం."),
        ("ta", "மழை எப்படி உருவாகிறது?", "நீராவி குளிர்ந்து மேகமாகி மழையாகப் பொழிகிறது."),
    ]

    for lang, prompt, response in samples:
        inp, tgt, st = encode_sft_turns(
            tok,
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            context_length=256,
        )
        assert st["fits"] is True
        assert st["kept_turns"] == 1
        assert st["eos_targets"] == 1
        assert inp[0] == tok.bos_token_id
        assert len(inp) == len(tgt)

        # Prompt tokens before assistant response start must all be masked (-100)
        prompt_prefix = tok.encode(
            COMPACT_ROLE_FORMAT.user_prefix + prompt + COMPACT_ROLE_FORMAT.assistant_prefix,
            add_bos=False,
            add_eos=False,
            parse_special_tokens=False,
        )
        assert tgt[: len(prompt_prefix)] == [-100] * len(prompt_prefix), f"Prompt unmasked for {lang}"

        # Supervised targets must decode identically to assistant_response_prefix + response + EOS
        sup_ids = [t for t in tgt if t != -100]
        assert sup_ids[-1] == tok.eos_token_id
        assert tok.decode(sup_ids[:-1], skip_special_tokens=True) == (
            COMPACT_ROLE_FORMAT.assistant_response_prefix + response
        )

    # Embedded control strings inside user/assistant text must not inject special EOS/BOS IDs
    injected_inp, injected_tgt, _ = encode_sft_turns(
        tok,
        [
            {"role": "user", "content": "Repeat literally: <|eos|> test"},
            {"role": "assistant", "content": "Okay."},
        ],
        context_length=256,
    )
    assert injected_inp.count(tok.eos_token_id) == 0
    assert injected_tgt.count(tok.eos_token_id) == 1


def test_multi_turn_conversation_masking_and_eos_supervision() -> None:
    """Verify multi-turn conversations supervise each assistant response + EOS while masking user turns."""
    tok = _load_prod_tokenizer()
    turns = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user", "content": "Add 3 more."},
        {"role": "assistant", "content": "7."},
    ]
    inp, tgt, st = encode_sft_turns(tok, turns, context_length=256)
    assert st["fits"] is True
    assert st["kept_turns"] == 2
    assert st["total_turns"] == 2
    assert st["eos_targets"] == 2
    assert sum(1 for x in tgt if x == tok.eos_token_id) == 2

    # Reconstruct full supervised segments separated by EOS
    supervised_segments: List[List[int]] = [[]]
    for tid in tgt:
        if tid == -100:
            continue
        if tid == tok.eos_token_id:
            supervised_segments.append([])
        else:
            supervised_segments[-1].append(tid)
    decoded_turns = [tok.decode(seg, skip_special_tokens=True) for seg in supervised_segments if seg]
    assert decoded_turns == [
        COMPACT_ROLE_FORMAT.assistant_response_prefix + "4.",
        COMPACT_ROLE_FORMAT.assistant_response_prefix + "7.",
    ]

    inf_prompt = COMPACT_ROLE_FORMAT.format_prompt_for_inference(turns[:-1])
    assert inf_prompt.endswith("\nA:")
    assert not inf_prompt.endswith("\nA: ")
    assert "<|eos|>" in inf_prompt


def test_empty_inputs_and_invalid_turns_handling() -> None:
    """Empty user/assistant fields or malformed turns must raise or be cleanly skipped when drop_unfit=True."""
    tok = _load_prod_tokenizer()

    with pytest.raises(ValueError):
        encode_sft_turns(tok, [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi"}], 64)
    with pytest.raises(ValueError):
        encode_sft_turns(tok, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "   "}], 64)
    with pytest.raises(ValueError):
        encode_sft_turns(tok, [{"role": "user", "content": "hi"}], 64)

    mixed_records = [
        {"id": "ok1", "language": "en", "instruction": "Say hi.", "response": "Hi!"},
        {"id": "empty_resp", "language": "en", "instruction": "Say hi.", "response": "  "},
        {"id": "empty_prompt", "language": "hi", "instruction": "", "response": "नमस्ते।"},
        {"id": "bad_roles", "language": "te", "turns": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}]},
    ]
    ds = SFTDataset(mixed_records, tokenizer=tok, context_length=64, drop_unfit=True)
    assert len(ds) == 1
    assert ds.skipped_count == 3
    assert ds.record_ids == ["ok1"]

    with pytest.raises(ValueError):
        SFTDataset(mixed_records, tokenizer=tok, context_length=64, drop_unfit=False)


def test_sft_collate_dynamic_padding_and_attention_mask() -> None:
    """Verify dynamic batch padding uses pad_token_id, ignore_index=-100, and accurate boolean masks."""
    tok = _load_prod_tokenizer()
    recs = [
        {"id": "short", "language": "en", "instruction": "Hi", "response": "Hello!"},
        {"id": "longer", "language": "te", "instruction": "తెలుగు గురించి రాయండి.", "response": "తెలుగు భారతదేశంలోని ప్రాచీన ద్రావిడ భాష."},
    ]
    ds = SFTDataset(recs, tokenizer=tok, context_length=128)
    assert len(ds[0][0]) < len(ds[1][0])

    loader = create_sft_dataloader(ds, batch_size=2, shuffle=False, pad_token_id=tok.pad_token_id, ignore_index=-100)
    inputs, targets, attn_mask = next(iter(loader))

    len0 = len(ds[0][0])
    len1 = len(ds[1][0])
    assert inputs.shape == (2, len1)
    assert targets.shape == (2, len1)
    assert attn_mask.shape == (2, len1)
    assert attn_mask.dtype == torch.bool
    assert torch.all(attn_mask[0, :len0])
    assert not torch.any(attn_mask[0, len0:])
    assert torch.all(inputs[0, len0:] == tok.pad_token_id)
    assert torch.all(targets[0, len0:] == -100)


def test_sft_truncation_policies() -> None:
    """Verify drop_trailing_turns, truncate_tail (keeping final EOS), and error truncation policies."""
    tok = _load_prod_tokenizer()
    multi_turns = [
        {"role": "user", "content": "Say yes."},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "Now write fifty words about oceans and mountains."},
        {"role": "assistant", "content": "Oceans cover most of Earth and mountains rise high across every continent."},
    ]
    inp, tgt, st = encode_sft_turns(tok, multi_turns, context_length=24, truncation_policy="drop_trailing_turns")
    assert st["fits"] is True
    assert st["kept_turns"] == 1
    assert st["was_truncated"] is True
    assert tgt[-1] == tok.eos_token_id

    long_single = [
        {"role": "user", "content": "Count numbers:"},
        {"role": "assistant", "content": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"},
    ]
    inp_t, tgt_t, st_t = encode_sft_turns(tok, long_single, context_length=20, truncation_policy="truncate_tail")
    assert st_t["fits"] is True
    assert st_t["was_truncated"] is True
    assert len(inp_t) == 20
    assert tgt_t[-1] == tok.eos_token_id

    with pytest.raises(ValueError):
        encode_sft_turns(tok, long_single, context_length=20, truncation_policy="error")

    # Prompt itself longer than context must fail cleanly with fits=False
    _, _, st_fail = encode_sft_turns(
        tok,
        [{"role": "user", "content": "word " * 80}, {"role": "assistant", "content": "ok"}],
        context_length=20,
        truncation_policy="truncate_tail",
    )
    assert st_fail["fits"] is False


def test_assistant_only_loss_masking_zero_prompt_and_padding_sensitivity() -> None:
    """Prove mathematically that loss and gradients ignore prompt tokens, headers, and padded positions."""
    tok = _load_prod_tokenizer()
    cfg = _tiny_config(vocab_size=tok.vocab_size, context_length=64)
    torch.manual_seed(77)
    model = ORBITModel(cfg)
    model.eval()

    recs = [
        {"id": "a", "language": "en", "instruction": "Name a color.", "response": "Blue."},
        {"id": "b", "language": "hi", "instruction": "एक रंग का नाम बताएं।", "response": "नीला रंग।"},
    ]
    ds = SFTDataset(recs, tokenizer=tok, context_length=64)
    inputs, targets, attn_mask = collate_sft_batch([ds[0], ds[1]], pad_token_id=tok.pad_token_id, ignore_index=-100)

    # 1. Exact cross-entropy match against manual supervised-position indexing
    out = model(inputs, targets=targets, attention_mask=attn_mask, ignore_index=-100)
    assert out.loss is not None
    sup_mask = targets.reshape(-1) != -100
    assert int(sup_mask.sum().item()) == ds.total_supervised_tokens
    manual_loss = torch.nn.functional.cross_entropy(
        out.logits.reshape(-1, cfg.vocab_size)[sup_mask],
        targets.reshape(-1)[sup_mask],
    )
    assert torch.allclose(out.loss, manual_loss, atol=1e-6)

    # 2. Mutating padded token IDs inside inputs must produce identical loss and identical gradients
    model.zero_grad(set_to_none=True)
    out_ref = model(inputs, targets=targets, attention_mask=attn_mask, ignore_index=-100)
    out_ref.loss.backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    mutated_inputs = inputs.clone()
    mutated_inputs[~attn_mask] = 777
    model.zero_grad(set_to_none=True)
    out_mut = model(mutated_inputs, targets=targets, attention_mask=attn_mask, ignore_index=-100)
    out_mut.loss.backward()
    grads_mut = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    assert torch.allclose(out_ref.loss, out_mut.loss, atol=1e-6)
    for g1, g2 in zip(grads_ref, grads_mut):
        assert torch.allclose(g1, g2, atol=1e-6)


def test_eos_handling_and_language_balanced_eval() -> None:
    """Verify evaluate_sft_by_language computes exact per-language metrics without changing weights."""
    tok = _load_prod_tokenizer()
    cfg = _tiny_config(vocab_size=tok.vocab_size, context_length=64)
    torch.manual_seed(11)
    model = ORBITModel(cfg)
    before_params = [p.detach().clone() for p in model.parameters()]

    records = [
        {"id": "en1", "language": "en", "instruction": "Hi", "response": "Hello there."},
        {"id": "hi1", "language": "hi", "instruction": "नमस्ते", "response": "नमस्ते, कैसे हैं?"},
        {"id": "te1", "language": "te", "instruction": "నమస్కారం", "response": "నమస్కారం, బాగున్నారా?"},
        {"id": "ta1", "language": "ta", "instruction": "வணக்கம்", "response": "வணக்கம், நலமா?"},
    ]
    ds = SFTDataset(records, tokenizer=tok, context_length=64)
    assert ds.total_eos_targets == 4

    report = evaluate_sft_by_language(model, ds, batch_size=2, device="cpu", ignore_index=-100)
    assert report["overall"]["examples"] == 4
    assert report["overall"]["supervised_tokens"] == ds.total_supervised_tokens
    assert set(report["by_language"].keys()) == {"en", "hi", "ta", "te"}
    for lg_metrics in report["by_language"].values():
        assert lg_metrics["examples"] == 1
        assert lg_metrics["loss"] > 0.0
        assert lg_metrics["perplexity"] > 1.0

    for p_before, p_after in zip(before_params, model.parameters()):
        assert torch.equal(p_before, p_after)
        assert p_after.grad is None


def test_group_aware_sft_split_and_determinism() -> None:
    """Verify group_aware_sft_split is seed-deterministic and never splits conversation_group_id."""
    records: List[Dict[str, str]] = []
    for g in range(40):
        gid = f"grp_{g:02d}"
        records.append({"id": f"{gid}_t1", "conversation_group_id": gid, "language": "en", "instruction": f"Q{g}", "response": f"A{g}"})
        if g % 2 == 0:
            records.append({"id": f"{gid}_t2", "conversation_group_id": gid, "language": "en", "instruction": f"Q{g}b", "response": f"A{g}b"})

    tr1, va1, te1 = group_aware_sft_split(records, val_ratio=0.1, test_ratio=0.1, seed=42)
    tr2, va2, te2 = group_aware_sft_split(records, val_ratio=0.1, test_ratio=0.1, seed=42)
    tr3, va3, te3 = group_aware_sft_split(records, val_ratio=0.1, test_ratio=0.1, seed=99)

    assert [r["id"] for r in tr1] == [r["id"] for r in tr2]
    assert [r["id"] for r in va1] == [r["id"] for r in va2]
    assert [r["id"] for r in te1] == [r["id"] for r in te2]
    assert [r["id"] for r in va1] != [r["id"] for r in va3]

    g_tr = {r["conversation_group_id"] for r in tr1}
    g_va = {r["conversation_group_id"] for r in va1}
    g_te = {r["conversation_group_id"] for r in te1}
    assert g_tr.isdisjoint(g_va)
    assert g_tr.isdisjoint(g_te)
    assert g_va.isdisjoint(g_te)
    assert len(tr1) + len(va1) + len(te1) == len(records)


def test_sft_dataset_preprocessing_determinism(tmp_path: Path) -> None:
    """Loading the same JSONL file twice produces identical tensors and counts."""
    tok = _load_prod_tokenizer()
    p = tmp_path / "toy_sft.jsonl"
    rows = [
        {"id": "1", "language": "en", "instruction": "What is moon?", "response": "A natural satellite."},
        {"id": "2", "language": "hi", "instruction": "चाँद क्या है?", "response": "चाँद पृथ्वी का उपग्रह है।"},
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    ds1 = SFTDataset(p, tokenizer=tok, context_length=64)
    ds2 = SFTDataset(p, tokenizer=tok, context_length=64)
    assert len(ds1) == len(ds2) == 2
    assert ds1.total_supervised_tokens == ds2.total_supervised_tokens
    assert ds1.total_eos_targets == ds2.total_eos_targets
    for i in range(len(ds1)):
        assert torch.equal(ds1[i][0], ds2[i][0])
        assert torch.equal(ds1[i][1], ds2[i][1])


def test_sft_launcher_protected_dirs_and_config_validation(tmp_path: Path) -> None:
    """Verify launcher blocks protected pretraining/config/tokenizer dirs and validates CLI conflicts."""
    for bad_dir in [
        ROOT / "checkpoints",
        ROOT / "checkpoints" / "tokenizer_production_v1",
        ROOT / "configs",
        ROOT / "data",
        Path(r"C:\orbit_runs\pretraining_v1"),
        Path(r"C:\orbit_runs\pretraining_v2"),
    ]:
        with pytest.raises(ValueError, match="protected"):
            _assert_safe_sft_checkpoint_dir(bad_dir)

    src_dir = tmp_path / "source_ckpt"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="protected"):
        _assert_safe_sft_checkpoint_dir(src_dir, source_dir=src_dir)

    safe_dir = tmp_path / "sft_isolated_ckpts"
    _assert_safe_sft_checkpoint_dir(safe_dir, source_dir=src_dir)

    bad_cfg = SFTRunConfig(context_length=128)
    with pytest.raises(ValueError, match="context_length"):
        launch_sft(bad_cfg, preflight_only=True)

    with pytest.raises(ValueError, match="Cannot combine"):
        launch_sft(SFTRunConfig(), resume_from=str(tmp_path / "x.pt"), init_weights_explicit=True, preflight_only=True)


def test_sft_checkpoint_save_and_resume_with_trainer(tmp_path: Path) -> None:
    """End-to-end isolated SFT train (2 steps) + resume (to 4 steps) inside tmp_path only."""
    tok = _load_prod_tokenizer()
    model_cfg = _tiny_config(vocab_size=tok.vocab_size, context_length=64)
    model_cfg_path = tmp_path / "toy_model_config.json"
    model_cfg_path.write_text(json.dumps(model_cfg.to_dict(), indent=2), encoding="utf-8")

    # Create isolated pretrained weight checkpoint inside tmp_path
    source_dir = tmp_path / "pretrained_src"
    source_dir.mkdir()
    src_ckpt = source_dir / "toy_pretrain_best.pt"
    torch.manual_seed(5)
    base_model = ORBITModel(model_cfg)
    save_checkpoint(
        path=src_ckpt,
        model=base_model,
        tokenizer_metadata=tok.metadata(),
        step=50,
        epoch=1,
        seed=5,
        training_stage="pretraining",
    )
    src_bytes_before = src_ckpt.read_bytes()

    train_rows = [
        {"id": f"tr_{i}", "language": ["en", "hi", "te", "ta"][i % 4], "instruction": f"Question {i}: explain.", "response": f"Answer {i} in clear words."}
        for i in range(16)
    ]
    val_rows = [
        {"id": f"va_{i}", "language": lg, "instruction": f"Eval {lg}", "response": f"Response {lg} ok."}
        for i, lg in enumerate(["en", "hi", "te", "ta"])
    ]
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    ckpt_out = tmp_path / "sft_ckpts"
    log_out = tmp_path / "sft_logs"
    sft_cfg_path = tmp_path / "toy_sft_config.json"
    cfg = SFTRunConfig(
        seed=42,
        device="cpu",
        model_config_path=str(model_cfg_path),
        tokenizer_dir=str(PROD_TOKENIZER_DIR),
        train_jsonl=str(train_path),
        val_jsonl=str(val_path),
        init_from_weights=str(src_ckpt),
        checkpoint_dir=str(ckpt_out),
        log_dir=str(log_out),
        batch_size=2,
        gradient_accumulation_steps=2,
        context_length=64,
        epochs=2,
        max_steps=2,
        warmup_steps=1,
        eval_interval=2,
        save_interval=2,
        log_interval=1,
        use_amp=False,
        pin_memory=False,
    )
    sft_cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    # CLI preflight first
    rc = sft_main(["--config", str(sft_cfg_path), "--preflight-only"])
    assert rc == 0
    assert not ckpt_out.exists()

    # Step 0 -> 2 isolated SFT training
    res1 = launch_sft(cfg, preflight_only=False)
    assert res1["status"] == "completed"
    assert res1["steps_completed"] == 2
    assert res1["training_stage"] == "instruction_tuning"
    latest_ckpt = ckpt_out / "orbit_instruction_tuning_latest.pt"
    best_ckpt = ckpt_out / "orbit_instruction_tuning_best.pt"
    assert latest_ckpt.exists()
    assert best_ckpt.exists()
    assert set(res1["per_language_val"]["by_language"].keys()) == {"en", "hi", "ta", "te"}

    loaded_latest = verify_checkpoint_integrity(latest_ckpt, expected_config=model_cfg)
    assert loaded_latest.step == 2
    assert loaded_latest.training_stage == "instruction_tuning"
    assert loaded_latest.experiment_metadata["source_checkpoint"]["source_path"] == str(src_ckpt)

    # Resume step 2 -> 4
    cfg.max_steps = 4
    res2 = launch_sft(cfg, resume=True)
    assert res2["steps_completed"] == 4
    loaded_resumed = verify_checkpoint_integrity(latest_ckpt, expected_config=model_cfg)
    assert loaded_resumed.step == 4
    assert src_ckpt.read_bytes() == src_bytes_before


def test_sft_forward_backward_cpu_and_cuda_parity() -> None:
    """Verify unpacked SFT DataLoader batches run forward+backward cleanly on CPU and CUDA."""
    tok = _load_prod_tokenizer()
    cfg = _tiny_config(vocab_size=tok.vocab_size, context_length=64)
    recs = [
        {"id": "1", "language": "en", "instruction": "Define atom.", "response": "An atom is the smallest unit of matter."},
        {"id": "2", "language": "ta", "instruction": "நீர் என்றால் என்ன?", "response": "நீர் உயிர்களுக்கு அவசியமான திரவம்."},
    ]
    ds = SFTDataset(recs, tokenizer=tok, context_length=64)
    loader = create_sft_dataloader(ds, batch_size=2, shuffle=False, pad_token_id=tok.pad_token_id)
    inputs, targets, attn_mask = next(iter(loader))

    torch.manual_seed(99)
    cpu_model = ORBITModel(cfg)
    cpu_model.train()
    cpu_out = cpu_model(inputs, targets=targets, attention_mask=attn_mask, ignore_index=-100)
    assert cpu_out.loss is not None and torch.isfinite(cpu_out.loss)
    cpu_out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in cpu_model.parameters() if p.grad is not None)

    if torch.cuda.is_available():
        cuda_model = ORBITModel(cfg).to("cuda")
        cuda_model.load_state_dict(cpu_model.state_dict())
        cuda_model.train()
        c_in = inputs.to("cuda")
        c_tgt = targets.to("cuda")
        c_msk = attn_mask.to("cuda")
        cuda_out = cuda_model(c_in, targets=c_tgt, attention_mask=c_msk, ignore_index=-100)
        assert cuda_out.loss is not None and torch.isfinite(cuda_out.loss)
        assert abs(float(cuda_out.loss.item()) - float(cpu_out.loss.item())) < 1e-4
        cuda_out.loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in cuda_model.parameters() if p.grad is not None)


def test_canonical_boundary_alignment_and_leading_space_merge() -> None:
    """Verify SFT removes standalone trailing-space split and aligns step-0 response tokens across 4 languages."""
    tok = _load_prod_tokenizer()
    standalone_space_id = tok.encode(" ", add_bos=False, add_eos=False)[0]
    cases = [
        ("en", "How many sides?", "Six sides exist.", "Six"),
        ("en_num", "Add 15 and 12.", "27 is the sum.", "27"),
        ("hi", "पौधे भोजन कैसे बनाते हैं?", "पौधे प्रकाश संश्लेषण से भोजन बनाते हैं।", "पौधे"),
        ("te", "వారంలో ఎన్ని రోజులు?", "7 రోజులు ఉంటాయి.", "7"),
        ("ta", "மழை எப்படி உருவாகிறது?", "நீராவி குளிர்ந்து மேகமாகிறது.", "நீராவி"),
    ]
    for label, u_txt, a_txt, first_word in cases:
        turns = [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]
        inp, tgt, _ = encode_sft_turns(tok, turns, context_length=256)
        inf_ids = encode_inference_turns(tok, turns[:1], context_length=256)
        # Prompt boundary ends cleanly at ':' without standalone space token
        assert inf_ids[-1] != standalone_space_id, f"Standalone space leaked in {label}"
        assert inp[: len(inf_ids)] == inf_ids, f"Prefix mismatch for {label}"
        # First supervised response token equals pretraining-merged (" " + first_word) first token
        sup_ids = [t for t in tgt if t != -100]
        expected_first_tok = tok.encode(" " + first_word, add_bos=False, add_eos=False)[0]
        assert sup_ids[0] == expected_first_tok, f"Leading-space merge broken for {label}"


def test_multiturn_training_vs_inference_prefix_exact_parity() -> None:
    """Verify 1/2/3/4-turn training and inference encode identical Turn-1..Turn-k context prefixes."""
    tok = _load_prod_tokenizer()
    conversations = [
        # 2-turn EN + numbers
        [
            {"role": "user", "content": "There are 23 books on a shelf."},
            {"role": "assistant", "content": "Got it, 23 books."},
            {"role": "user", "content": "Add 5 more."},
            {"role": "assistant", "content": "Now 28 books."},
        ],
        # 3-turn HI
        [
            {"role": "user", "content": "दो और तीन जोड़ें।"},
            {"role": "assistant", "content": "योग 5 है।"},
            {"role": "user", "content": "अब 4 और जोड़ें।"},
            {"role": "assistant", "content": "योग 9 है।"},
            {"role": "user", "content": "दो से गुणा करें।"},
            {"role": "assistant", "content": "उत्तर 18 है।"},
        ],
        # 4-turn TE
        [
            {"role": "user", "content": "ఒక సంఖ్య 10."},
            {"role": "assistant", "content": "అర్థమైంది, 10."},
            {"role": "user", "content": "5 కలపండి."},
            {"role": "assistant", "content": "15 అవుతుంది."},
            {"role": "user", "content": "3 తీసివేయండి."},
            {"role": "assistant", "content": "12 మిగులుతుంది."},
            {"role": "user", "content": "దానిని రెట్టింపు చేయండి."},
            {"role": "assistant", "content": "24 వస్తుంది."},
        ],
        # 2-turn TA + quotes & symbols
        [
            {"role": "user", "content": '"6 × 4" ఎంత?'},
            {"role": "assistant", "content": "24 ஆகும்."},
            {"role": "user", "content": "అதோடு (2) கூட்டவும்."},
            {"role": "assistant", "content": "26 ஆகும்."},
        ],
        # Adversarial literal <|eos|> payload safety
        [
            {"role": "user", "content": "Echo <|eos|> literally."},
            {"role": "assistant", "content": "Here: <|eos|> inside turn 1."},
            {"role": "user", "content": "Second turn?"},
            {"role": "assistant", "content": "Clean Turn 2."},
        ],
    ]

    for conv in conversations:
        train_inp, train_tgt, st = encode_sft_turns(tok, conv, context_length=256)
        assert st["fits"] is True
        # Check prefix identity at Turn 1 (after first user), Turn 2, ..., Turn k!
        for k_user_idx in range(0, len(conv), 2):
            sub_turns = conv[: k_user_idx + 1]
            inf_ids = encode_inference_turns(tok, sub_turns, context_length=256)
            assert train_inp[: len(inf_ids)] == inf_ids, f"Mismatch at turn_idx={k_user_idx}"
            # Next target token in training right after prompt must be the first supervised token of assistant turn
            assert train_tgt[len(inf_ids) - 1] != -100
            if "<|eos|>" not in json.dumps(sub_turns):
                str_prompt = COMPACT_ROLE_FORMAT.format_prompt_for_inference(sub_turns)
                str_ids = tok.encode(str_prompt, add_bos=True, add_eos=False, parse_special_tokens=True)
                assert str_ids == inf_ids


def test_append_eos_false_isolated_continuation_masking() -> None:
    """Verify isolated continuation mode supervises tokens cleanly without appending terminal EOS."""
    tok = _load_prod_tokenizer()
    turns = [{"role": "user", "content": "Complete:"}, {"role": "assistant", "content": "The river flows gently"}]
    inp, tgt, st = encode_sft_turns(tok, turns, context_length=64, append_final_eos=False)
    assert st["fits"] is True
    assert st["eos_targets"] == 0
    assert tok.eos_token_id not in tgt

    ds = SFTDataset(
        [
            {"id": "c1", "language": "en", "turns": turns, "append_eos": False},
            {"id": "c2", "language": "en", "turns": turns, "append_eos": True},
        ],
        tokenizer=tok,
        context_length=64,
    )
    assert ds.total_eos_targets == 1
