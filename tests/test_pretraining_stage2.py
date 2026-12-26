"""Phase 22A tests for Stage-2 weights-only initialization, epoch indexing, best checkpointing, and early stopping."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import List, Tuple

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orbit.data.storage import ShardedMemmapWriter
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import (
    ORBITTrainer,
    TrainingConfig,
    create_dataloader,
    load_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from orbit.training.dataloader import ResumableSeededSampler
from orbit.training.optimizer import configure_adamw
from orbit.training.scheduler import build_lr_scheduler
from scripts.pretrain import PretrainingRunConfig, launch_pretraining, main as pretrain_main


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class _PairListDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.pairs[idx]


def _make_tiny_stage2_env(tmp_path: Path, vocab_size: int = 300, ctx_len: int = 16) -> dict:
    """Create isolated tiny tokenizer, model_config, tokenized train/val shards, and source ckpt."""
    texts = [
        "hello world orbit transformer pretraining sample text",
        "multilingual data test for stage two training continuation",
    ] * 8
    tok = ORBITTokenizer.train(texts, vocab_size=vocab_size, min_frequency=2)
    tok_dir = tmp_path / "tok"
    tok.save(tok_dir)

    m_cfg = ORBITConfig(
        vocab_size=tok.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        context_length=ctx_len,
        d_ff=32,
        dropout=0.0,
    )
    m_cfg_path = tmp_path / "model_config.json"
    m_cfg_path.write_text(json.dumps(m_cfg.to_dict(), indent=2), encoding="utf-8")

    train_dir = tmp_path / "train_shards"
    val_dir = tmp_path / "val_shards"
    with ShardedMemmapWriter(
        train_dir,
        prefix="train_tokens",
        vocab_size=tok.vocab_size,
        special_token_ids={"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "unk_token_id": 3},
    ) as w:
        for i in range(16):
            ids = tok.encode(f"document {i} sample tokens orbit training verification sequence {i % 5}", add_bos=True, add_eos=True)
            w.append_document(ids)

    with ShardedMemmapWriter(
        val_dir,
        prefix="val_tokens",
        vocab_size=tok.vocab_size,
        special_token_ids={"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "unk_token_id": 3},
    ) as w:
        for i in range(6):
            ids = tok.encode(f"validation doc {i} sequence text", add_bos=True, add_eos=True)
            w.append_document(ids)

    # Create a Phase-1-like source checkpoint at step=50 with populated AdamW state
    torch.manual_seed(999)
    src_model = ORBITModel(m_cfg)
    src_opt = configure_adamw(src_model, learning_rate=3e-4, weight_decay=0.01)
    x = torch.randint(4, tok.vocab_size, (2, 8))
    src_model(x, targets=x).loss.backward()
    src_opt.step()
    src_opt.zero_grad(set_to_none=True)
    # Force distinct min_lr and non-zero optimizer step count in old checkpoint
    for pg in src_opt.param_groups:
        pg["lr"] = 3e-5
    src_sched = build_lr_scheduler(src_opt, "cosine", warmup_steps=5, total_steps=50, min_lr_ratio=0.1)
    src_sched.last_epoch = 50
    src_ckpt_dir = tmp_path / "phase1_ckpts"
    src_ckpt = save_checkpoint(
        path=src_ckpt_dir / "orbit_pretraining_latest.pt",
        model=src_model,
        tokenizer_metadata=tok.metadata(),
        optimizer=src_opt,
        scheduler=src_sched,
        step=50,
        epoch=0,
        seed=42,
        training_stage="pretraining",
        experiment_metadata={"epoch_step": 50, "last_train_loss": 4.2},
    )
    return {
        "tokenizer": tok,
        "tok_dir": tok_dir,
        "model_cfg": m_cfg,
        "model_cfg_path": m_cfg_path,
        "train_dir": train_dir,
        "val_dir": val_dir,
        "src_ckpt": src_ckpt,
        "src_model": src_model,
    }


def test_stage2_weight_only_init_fresh_optimizer_scheduler_and_provenance(tmp_path: Path) -> None:
    """Verify --init-from-weights loads weights only, creates fresh AdamW/scheduler, and preserves source ckpt."""
    env = _make_tiny_stage2_env(tmp_path)
    src_ckpt: Path = env["src_ckpt"]
    src_hash_before = _sha256_file(src_ckpt)

    stage2_ckpt_dir = tmp_path / "stage2_ckpts"
    stage2_log_dir = tmp_path / "stage2_logs"
    cfg_path = tmp_path / "stage2_cfg.json"
    cfg_obj = PretrainingRunConfig(
        seed=42,
        device="cpu",
        model_config_path=str(env["model_cfg_path"]),
        tokenizer_dir=str(env["tok_dir"]),
        train_data_dir=str(env["train_dir"]),
        val_data_dir=str(env["val_dir"]),
        checkpoint_dir=str(stage2_ckpt_dir),
        log_dir=str(stage2_log_dir),
        training_stage="pretraining",
        start_epoch=1,
        epochs=2,
        max_steps=4,
        batch_size=2,
        gradient_accumulation_steps=2,
        context_length=env["model_cfg"].context_length,
        stride=env["model_cfg"].context_length,
        learning_rate=1e-4,
        min_learning_rate=1e-5,
        warmup_steps=4,
        eval_interval=2,
        max_eval_batches=None,
        final_full_eval=True,
        save_interval=2,
        log_interval=1,
        use_amp=False,
        amp_dtype="float32",
        pin_memory=False,
    )
    cfg_path.write_text(json.dumps(cfg_obj.to_dict(), indent=2), encoding="utf-8")

    # Verify fresh weights before first step equal source weights when preflight runs or init loads
    loaded_src = load_checkpoint(src_ckpt, map_location="cpu", expected_config=env["model_cfg"])
    rc = pretrain_main(
        [
            "--config",
            str(cfg_path),
            "--init-from-weights",
            str(src_ckpt),
            "--start-epoch",
            "1",
            "--final-full-eval",
        ]
    )
    assert rc == 0
    assert _sha256_file(src_ckpt) == src_hash_before

    metrics = [
        json.loads(line)
        for line in (stage2_log_dir / "metrics_pretraining.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4]
    # Epoch logged cleanly as 1-based epoch 2 (= 0-based start_epoch 1)
    assert metrics[0]["epoch"] == 2
    # Fresh cosine scheduler step 0->1 with warmup_steps=4 -> lr after 1st scheduler step is (2/4)*1e-4 = 5e-5, NOT old 3e-5
    assert abs(metrics[0]["learning_rate"] - 5e-5) < 1e-10

    latest_ckpt = stage2_ckpt_dir / "orbit_pretraining_latest.pt"
    payload = verify_checkpoint_integrity(latest_ckpt, expected_config=env["model_cfg"])
    assert payload.step == 4
    assert payload.epoch == 1
    assert payload.experiment_metadata["source_checkpoint"]["source_step"] == 50
    assert payload.experiment_metadata["source_checkpoint"]["old_optimizer_loaded"] is False
    assert payload.experiment_metadata["source_checkpoint"]["stage2_start_epoch"] == 1

    # Fresh AdamW state step must equal 4 (Stage-2 steps), NOT 54
    first_opt_state = next(iter(payload.optimizer_state_dict["state"].values()))
    opt_step = int(first_opt_state["step"].item()) if torch.is_tensor(first_opt_state["step"]) else int(first_opt_state["step"])
    assert opt_step == 4

    # Weights updated from initial Stage-1 checkpoint
    src_emb = loaded_src.model_state_dict["token_embedding.embedding.weight"]
    new_emb = payload.model_state_dict["token_embedding.embedding.weight"]
    assert not torch.equal(src_emb, new_emb)


def test_stage2_epoch_indexing_and_deterministic_sampling(tmp_path: Path) -> None:
    """Verify --start-epoch 1 advances sampler seed to seed+1, seed+2 cleanly without repeating epoch 0."""
    env = _make_tiny_stage2_env(tmp_path)
    s0 = list(iter(ResumableSeededSampler(16, seed=42, shuffle=True, start_epoch=0)))
    sampler = ResumableSeededSampler(16, seed=42, shuffle=True, start_epoch=1)
    s1 = list(iter(sampler))
    s2 = list(iter(sampler))
    assert s1 != s0
    assert s2 != s1
    assert s1 == list(iter(ResumableSeededSampler(16, seed=42, shuffle=True, start_epoch=1)))

    # End-to-end launcher epoch verification over 2 epochs starting at start_epoch=1 (16 docs, bs=4, accum=2 -> 2 steps/epoch)
    cfg = PretrainingRunConfig(
        seed=42,
        device="cpu",
        model_config_path=str(env["model_cfg_path"]),
        tokenizer_dir=str(env["tok_dir"]),
        train_data_dir=str(env["train_dir"]),
        val_data_dir=str(env["val_dir"]),
        init_from_weights=str(env["src_ckpt"]),
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        training_stage="pretraining",
        start_epoch=1,
        epochs=2,
        max_steps=0,
        batch_size=4,
        gradient_accumulation_steps=2,
        context_length=env["model_cfg"].context_length,
        stride=env["model_cfg"].context_length,
        learning_rate=1e-4,
        min_learning_rate=1e-5,
        warmup_steps=2,
        eval_interval=2,
        max_eval_batches=None,
        final_full_eval=True,
        save_interval=10,
        log_interval=1,
        use_amp=False,
        amp_dtype="float32",
        pin_memory=False,
    )
    res = launch_pretraining(cfg)
    assert res["status"] == "completed"
    assert res["start_epoch"] == 1
    assert res["epochs_completed"] == 3  # 0-based epoch index 2 -> 1-based 3
    run_cfg = json.loads((tmp_path / "logs" / "pretrain_run_config.json").read_text(encoding="utf-8"))
    assert run_cfg["effective_start_epoch"] == 1
    assert run_cfg["source_checkpoint_provenance"]["source_sha256"] == _sha256_file(env["src_ckpt"])


def test_best_checkpoint_selection_and_final_step_validation(tmp_path: Path) -> None:
    """Verify orbit_pretraining_best.pt preserves best val weights separately and final step always evaluates."""
    cfg = ORBITConfig(vocab_size=64, n_layers=1, n_heads=2, d_model=16, context_length=8, d_ff=32, dropout=0.0)
    train_pairs = [(torch.tensor([4, 5, 6, 7]), torch.tensor([5, 6, 7, 8]))] * 10
    val_pairs = [
        (torch.tensor([4, 5, 6, 7]), torch.tensor([5, 6, 7, 8])),
        (torch.tensor([9, 10, 11, 12]), torch.tensor([10, 11, 12, 13])),
        (torch.tensor([14, 15, 16, 17]), torch.tensor([15, 16, 17, 18])),
    ]
    train_loader = create_dataloader(_PairListDataset(train_pairs), batch_size=2, shuffle=False)
    val_loader = create_dataloader(_PairListDataset(val_pairs), batch_size=1, shuffle=False)

    torch.manual_seed(7)
    model = ORBITModel(cfg)
    ckpt_dir = tmp_path / "ckpts"
    t_cfg = TrainingConfig(
        seed=7,
        device="cpu",
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        epochs=1,
        max_steps=5,  # Not divisible by eval_interval=3!
        warmup_steps=1,
        eval_interval=3,
        max_eval_batches=1,  # Incomplete periodic eval at step 3!
        final_full_eval=True,  # Must force full 3-batch eval at final step 5!
        save_interval=10,
        log_interval=1,
        checkpoint_dir=str(ckpt_dir),
        log_dir=str(tmp_path / "logs"),
        training_stage="pretraining",
        use_amp=False,
    )
    trainer = ORBITTrainer(model, train_loader, val_loader=val_loader, config=t_cfg)
    # Inject deterministic eval scores to verify step 3 (incomplete) ignored, step 5 (full) sets best
    eval_calls = []
    orig_eval = trainer.evaluate_with_status

    def _tracked_eval(max_batches=None):
        loss, complete = orig_eval(max_batches=max_batches)
        eval_calls.append((trainer.global_step, max_batches, complete, loss))
        return loss, complete

    trainer.evaluate_with_status = _tracked_eval  # type: ignore[method-assign]
    summary = trainer.train()
    trainer.close()

    assert summary.steps_completed == 5
    # Step 3 ran partial eval (complete=False), step 5 ran full eval (complete=True)
    assert len(eval_calls) == 2
    assert eval_calls[0][0] == 3 and eval_calls[0][2] is False
    assert eval_calls[1][0] == 5 and eval_calls[1][2] is True
    assert summary.best_checkpoint_path is not None
    assert (ckpt_dir / "orbit_pretraining_best.pt").is_file()
    assert (ckpt_dir / "orbit_pretraining_latest.pt").is_file()
    best_payload = verify_checkpoint_integrity(ckpt_dir / "orbit_pretraining_best.pt", expected_config=cfg)
    assert best_payload.step == 5
    assert summary.final_val_loss == pytest.approx(eval_calls[1][3], rel=1e-6)


def test_early_stopping_saves_best_only_on_complete_validation(tmp_path: Path) -> None:
    """Verify early stopping ignores incomplete eval passes and stops cleanly saving best separately."""
    cfg = ORBITConfig(vocab_size=64, n_layers=1, n_heads=2, d_model=16, context_length=8, d_ff=32, dropout=0.0)
    ds = _PairListDataset([(torch.tensor([4, 5, 6, 7]), torch.tensor([5, 6, 7, 8]))] * 12)
    train_loader = create_dataloader(ds, batch_size=2, shuffle=False)
    val_loader = create_dataloader(ds, batch_size=4, shuffle=False)  # 3 batches

    # 1. Incomplete evals (max_eval_batches=1 < 3) must NOT trigger early stopping or save best
    m1 = ORBITModel(cfg)
    t1 = ORBITTrainer(
        m1,
        train_loader,
        val_loader=val_loader,
        config=TrainingConfig(
            device="cpu",
            batch_size=2,
            epochs=2,
            max_steps=6,
            eval_interval=1,
            max_eval_batches=1,
            final_full_eval=False,
            early_stopping_patience=2,
            save_interval=0,
            checkpoint_dir=str(tmp_path / "inc_ckpts"),
            log_dir=str(tmp_path / "inc_logs"),
            training_stage="pretraining",
            use_amp=False,
        ),
    )
    t1.evaluate_with_status = lambda max_batches=None: (5.0, False)  # type: ignore[method-assign]
    s1 = t1.train()
    t1.close()
    assert s1.steps_completed == 6
    assert s1.stopped_early is False
    assert not (tmp_path / "inc_ckpts" / "orbit_pretraining_best.pt").exists()

    # 2. Complete evals: improves at step 1 (4.0), fails at step 2 (4.2) & step 3 (4.3) -> stops at step 3 with patience=2
    m2 = ORBITModel(cfg)
    ck2 = tmp_path / "stop_ckpts"
    t2 = ORBITTrainer(
        m2,
        train_loader,
        val_loader=val_loader,
        config=TrainingConfig(
            device="cpu",
            batch_size=2,
            epochs=2,
            max_steps=10,
            eval_interval=1,
            max_eval_batches=None,
            final_full_eval=True,
            early_stopping_patience=2,
            save_interval=0,
            checkpoint_dir=str(ck2),
            log_dir=str(tmp_path / "stop_logs"),
            training_stage="pretraining",
            use_amp=False,
        ),
    )
    seq_vals = iter([(4.0, True), (4.2, True), (4.3, True)])
    t2.evaluate_with_status = lambda max_batches=None: next(seq_vals)  # type: ignore[method-assign]
    s2 = t2.train()
    t2.close()

    assert s2.stopped_early is True
    assert s2.steps_completed == 3
    assert s2.best_val_loss == 4.0
    assert s2.stop_reason is not None and "Early stopping" in s2.stop_reason
    best_p = verify_checkpoint_integrity(ck2 / "orbit_pretraining_best.pt", expected_config=cfg)
    latest_p = verify_checkpoint_integrity(ck2 / "orbit_pretraining_latest.pt", expected_config=cfg)
    assert best_p.step == 1
    assert latest_p.step == 3


def test_stage2_failure_handling_and_config_alignment(tmp_path: Path) -> None:
    """Verify mismatched/corrupt/unsafe init weights fail clearly and stage2 config matches 8K baseline."""
    env = _make_tiny_stage2_env(tmp_path)

    def _base_cfg(ckpt_dir: Path, init_w: Path) -> PretrainingRunConfig:
        return PretrainingRunConfig(
            device="cpu",
            model_config_path=str(env["model_cfg_path"]),
            tokenizer_dir=str(env["tok_dir"]),
            train_data_dir=str(env["train_dir"]),
            val_data_dir=str(env["val_dir"]),
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(tmp_path / "logs_err"),
            init_from_weights=str(init_w),
            context_length=env["model_cfg"].context_length,
            training_stage="pretraining",
            use_amp=False,
            amp_dtype="float32",
            pin_memory=False,
        )

    # 1. Refuses writing to source checkpoint directory or Phase 17 directory
    with pytest.raises(ValueError):
        launch_pretraining(_base_cfg(env["src_ckpt"].parent, env["src_ckpt"]), preflight_only=True)
    with pytest.raises(ValueError):
        launch_pretraining(_base_cfg(Path(r"C:\orbit_runs\pretraining_v1"), env["src_ckpt"]), preflight_only=True)

    # 2. Refuses combining explicit --resume-from and --init-from-weights
    with pytest.raises(ValueError):
        launch_pretraining(
            _base_cfg(tmp_path / "out_ckpts", env["src_ckpt"]),
            resume_from=env["src_ckpt"],
            init_weights_explicit=True,
        )

    # 3. Refuses incompatible model_config / vocab_size checkpoint
    wrong_cfg = ORBITConfig(vocab_size=260, n_layers=1, n_heads=2, d_model=16, context_length=16, d_ff=32)
    wrong_ckpt = save_checkpoint(tmp_path / "wrong.pt", ORBITModel(wrong_cfg), training_stage="pretraining")
    with pytest.raises(ValueError):
        launch_pretraining(_base_cfg(tmp_path / "out_ckpts2", wrong_ckpt), preflight_only=True)

    # 4. Refuses corrupt checkpoint bytes
    bad_ckpt = tmp_path / "bad.pt"
    bad_ckpt.write_bytes(b"not-a-valid-orbit-checkpoint")
    with pytest.raises(Exception):
        launch_pretraining(_base_cfg(tmp_path / "out_ckpts3", bad_ckpt), preflight_only=True)

    # 5. Validate configs/pretraining_stage2_config.json strictly matches Objective 8 without running it
    s2 = json.loads((ROOT / "configs" / "pretraining_stage2_config.json").read_text(encoding="utf-8"))
    model_json = json.loads((ROOT / "configs" / "model_config.json").read_text(encoding="utf-8"))
    assert model_json["vocab_size"] == 8000
    assert s2["context_length"] == model_json["context_length"] == 256
    assert s2["learning_rate"] == 0.0001
    assert s2["min_learning_rate"] == 0.00001
    assert s2["warmup_steps"] == 400
    assert s2["scheduler"] == "cosine"
    assert s2["batch_size"] == 8
    assert s2["gradient_accumulation_steps"] == 4
    assert s2["weight_decay"] == 0.01
    assert s2["max_grad_norm"] == 1.0
    assert s2["amp_dtype"] == "bfloat16"
    assert s2["epochs"] == 2
    assert s2["start_epoch"] == 1
    assert s2["max_steps"] == 22314
    assert s2["checkpoint_dir"] == r"C:\orbit_runs\pretraining_v2"
    assert s2["final_full_eval"] is True
    assert s2["early_stopping_patience"] == 3
