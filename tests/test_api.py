"""Phase 8 tests for the FastAPI backend endpoints and request/security validation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit.api.server import create_app
from orbit.model import ORBITConfig, ORBITModel
from orbit.training import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def test_api_health_info_generate_metrics() -> None:
    app = create_app(project_root=ROOT, default_config_name="model_config_small.json")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert h["is_trained"] is False

    r_info = client.get("/model/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["parameter_count"] > 0
    assert info["training_stage"] == "random_init"
    assert info["warning"] is not None

    r_gen = client.post(
        "/generate",
        json={
            "prompt": "Hello ORBIT",
            "max_new_tokens": 8,
            "strategy": "greedy",
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
            "penalize_prompt_tokens": False,
            "seed": 42,
            "stop_on_eos": False,
        },
    )
    assert r_gen.status_code == 200
    gen = r_gen.json()
    assert gen["tokens_generated"] == 8
    assert gen["is_trained"] is False
    assert isinstance(gen["generated_text"], str)

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    m = r_metrics.json()
    assert m["total_requests"] == 1
    assert m["total_tokens_generated"] == 8
    assert m["last_generation"]["repetition_penalty"] == 1.15
    assert m["last_generation"]["no_repeat_ngram_size"] == 3


def test_api_validation_and_checkpoint_loading(tmp_path: Path) -> None:
    app = create_app(project_root=ROOT, default_config_name="model_config_small.json")
    client = TestClient(app)

    # Empty prompt rejected
    assert client.post("/generate", json={"prompt": "", "max_new_tokens": 4}).status_code == 422
    # Out-of-bounds temperature / repetition_penalty / no_repeat_ngram_size rejected
    assert client.post("/generate", json={"prompt": "hi", "temperature": -1.0}).status_code == 422
    assert client.post("/generate", json={"prompt": "hi", "repetition_penalty": 0.5}).status_code == 422
    assert client.post("/generate", json={"prompt": "hi", "no_repeat_ngram_size": -1}).status_code == 422
    # Path traversal rejected
    assert (
        client.post(
            "/model/load",
            json={"mode": "checkpoint", "checkpoint_name": "../secret.pt"},
        ).status_code
        == 422
    )
    # Non-existent checkpoint returns 404
    assert (
        client.post(
            "/model/load",
            json={"mode": "checkpoint", "checkpoint_name": "does_not_exist.pt"},
        ).status_code
        == 404
    )

    # Save a real temporary checkpoint inside ROOT/checkpoints and load it, then clean up
    cfg = ORBITConfig.from_json(ROOT / "configs" / "model_config_small.json")
    model = ORBITModel(cfg)
    temp_ckpt = ROOT / "checkpoints" / "_pytest_api_tmp.pt"
    try:
        save_checkpoint(temp_ckpt, model=model, training_stage="smoke_training", step=5)
        r_load = client.post(
            "/model/load",
            json={
                "mode": "checkpoint",
                "checkpoint_name": "_pytest_api_tmp.pt",
                "device": "cpu",
            },
        )
        assert r_load.status_code == 200
        data = r_load.json()
        assert data["status"] == "loaded"
        assert data["model_info"]["training_stage"] == "smoke_training"
        assert data["model_info"]["checkpoint_name"] == "_pytest_api_tmp.pt"
    finally:
        if temp_ckpt.exists():
            temp_ckpt.unlink()
