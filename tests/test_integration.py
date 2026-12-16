"""Phase 9 & 10 integration tests: frontend serving, API flow, and full pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from orbit.api.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_frontend_static_assets_and_api_integration() -> None:
    app = create_app(project_root=ROOT, default_config_name="model_config_small.json")
    client = TestClient(app)

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "ORBIT-LLM" in r_index.text
    assert "/static/app.js" in r_index.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--bg:" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/generate" in r_js.text

    # Test switching config via /model/load to main model_config.json and back
    r_load_main = client.post(
        "/model/load",
        json={"mode": "random_init", "config_name": "model_config.json", "device": "cpu"},
    )
    assert r_load_main.status_code == 200
    assert r_load_main.json()["model_info"]["parameter_count"] > 10_000_000

    # Generate using the loaded 13.8M model
    r_gen = client.post(
        "/generate",
        json={
            "prompt": "ORBIT-LLM baseline",
            "max_new_tokens": 5,
            "strategy": "top_k",
            "top_k": 20,
            "seed": 7,
            "stop_on_eos": False,
        },
    )
    assert r_gen.status_code == 200
    assert r_gen.json()["tokens_generated"] == 5
