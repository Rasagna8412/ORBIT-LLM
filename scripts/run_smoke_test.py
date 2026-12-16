"""End-to-end smoke test verifying all 10 baseline capabilities of ORBIT-LLM v0.1."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from orbit.api.server import create_app
from orbit.generation import AutoregressiveGenerator, GenerationConfig
from orbit.inference import ORBITInference
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training import (
    ORBITTrainer,
    TokenizedDataset,
    TrainingConfig,
    create_dataloader,
    load_checkpoint,
    save_checkpoint,
    train_val_split_tokens,
)
from orbit.utilities import detect_hardware, set_seed


def main() -> int:
    set_seed(42)
    hw = detect_hardware()
    print(f"[0] Hardware: device={hw.recommended_device}, pytorch={hw.pytorch_version}")

    corpus_path = PROJECT_ROOT / "data" / "sample" / "sample_corpus.txt"
    corpus_text = corpus_path.read_text(encoding="utf-8")

    # 1. Tokenizer encodes and decodes text
    tokenizer = ORBITTokenizer.train([corpus_text] * 4, vocab_size=450, min_frequency=2)
    sample = "ORBIT-LLM తెలుగు हिन्दी 2026!"
    ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(ids)
    assert decoded == sample, f"Tokenizer roundtrip mismatch: {decoded!r} != {sample!r}"
    print(f"[1] Tokenizer OK: vocab_size={tokenizer.vocab_size}, roundtrip len={len(ids)}")

    # 2. Model initializes and reports parameter count
    cfg = ORBITConfig(
        model_name="ORBIT-LLM-Smoke",
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        n_heads=4,
        d_model=32,
        context_length=32,
        d_ff=64,
        dropout=0.0,
    )
    model = ORBITModel(cfg)
    print(f"[2] Model initialized: {model.count_parameters():,} parameters")

    # 3 & 4. Model accepts token IDs, calculates logits & next-token loss
    toks = tokenizer.encode(corpus_text, add_bos=True, add_eos=True)
    x = torch.tensor([toks[:16]], dtype=torch.long)
    y = torch.tensor([toks[1:17]], dtype=torch.long)
    out = model(x, targets=y)
    assert out.logits.shape == (1, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)
    print(f"[3-4] Forward & loss OK: logits={tuple(out.logits.shape)}, loss={out.loss.item():.4f}")

    # 5. Gradients propagate
    model.zero_grad()
    out.loss.backward()
    has_grads = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grads
    print("[5] Gradients propagate cleanly")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 6. Parameters update via smoke training
        train_ids, val_ids = train_val_split_tokens(toks * 4, val_split=0.15)
        train_ds = TokenizedDataset(train_ids, context_length=cfg.context_length, stride=16)
        val_ds = TokenizedDataset(val_ids, context_length=cfg.context_length, stride=16)
        train_loader = create_dataloader(train_ds, batch_size=4, shuffle=True)
        val_loader = create_dataloader(val_ds, batch_size=4, shuffle=False)

        before_w = model.token_embedding.embedding.weight.detach().clone()
        trainer = ORBITTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=TrainingConfig(
                device="cpu",
                batch_size=4,
                epochs=4,
                max_steps=12,
                warmup_steps=2,
                learning_rate=3e-3,
                eval_interval=4,
                save_interval=12,
                log_interval=6,
                checkpoint_dir=str(tmp / "ckpts"),
                log_dir=str(tmp / "logs"),
                training_stage="smoke_training",
                use_amp=False,
            ),
            tokenizer_metadata=tokenizer.metadata(),
        )
        summary = trainer.train()
        trainer.close()
        assert not torch.equal(before_w, model.token_embedding.embedding.weight.detach())
        print(
            f"[6] Smoke training OK: steps={summary.steps_completed}, "
            f"loss {summary.initial_loss:.4f} -> {summary.final_loss:.4f}"
        )

        # 7. Generation engine generates tokens
        gen = AutoregressiveGenerator(model)
        gen_res = gen.generate(
            tokenizer.encode("ORBIT", add_bos=True),
            GenerationConfig(max_new_tokens=10, strategy="top_p", seed=42, stop_on_eos=False),
        )
        assert gen_res.tokens_generated == 10
        print(f"[7] Generation engine OK: ids={gen_res.generated_ids}")

        # 8. Checkpoint saves and reloads identically
        ckpt_path = save_checkpoint(
            tmp / "smoke_verify.pt",
            model=model,
            tokenizer_metadata=tokenizer.metadata(),
            step=summary.steps_completed,
            training_stage="smoke_training",
        )
        payload = load_checkpoint(ckpt_path, expected_config=cfg)
        reloaded = ORBITModel(payload.model_config)
        reloaded.load_state_dict(payload.model_state_dict)
        model.eval()
        reloaded.eval()
        with torch.no_grad():
            assert torch.allclose(model(x).logits, reloaded(x).logits)
        print("[8] Checkpoint save & reload OK")

        # 9. Local inference engine works
        engine = ORBITInference(model=reloaded, tokenizer=tokenizer, training_stage="smoke_training")
        inf_res = engine.generate_with_metrics("ORBIT-LLM", max_tokens=10, seed=42, stop_on_eos=False)
        assert inf_res.tokens_generated == 10
        print(f"[9] Inference engine OK: {inf_res.tokens_per_second:.1f} tok/s")

    # 10. FastAPI backend + frontend serving integration
    app = create_app(project_root=PROJECT_ROOT, default_config_name="model_config_small.json")
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/health").status_code == 200
    r_gen = client.post(
        "/generate",
        json={"prompt": "ORBIT test", "max_new_tokens": 6, "strategy": "greedy", "stop_on_eos": False},
    )
    assert r_gen.status_code == 200 and r_gen.json()["tokens_generated"] == 6
    print("[10] API + Frontend integration OK")
    print("ALL 10 SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
