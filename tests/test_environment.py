"""Phase 1 tests: environment detection, config validation, and reproducibility."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from orbit.utilities.device import detect_hardware, get_memory_stats, resolve_device
from orbit.utilities.reproducibility import set_seed
from orbit.utilities.validation import (
    load_json_config,
    validate_generation_config,
    validate_model_config,
    validate_training_config,
)

ROOT = Path(__file__).resolve().parents[1]


def test_detect_hardware_returns_valid_profile() -> None:
    profile = detect_hardware()
    assert profile.python_version
    assert profile.pytorch_version
    assert profile.ram_total_gb > 0
    assert profile.recommended_device in {"cpu", "cuda"}


def test_resolve_device_cpu_and_auto() -> None:
    cpu_dev = resolve_device("cpu")
    assert cpu_dev.type == "cpu"
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


def test_memory_stats() -> None:
    stats = get_memory_stats(torch.device("cpu"))
    assert stats["system_ram_total_mb"] > 0
    assert stats["process_rss_mb"] > 0


def test_configs_are_valid() -> None:
    m_cfg = validate_model_config(load_json_config(ROOT / "configs" / "model_config.json"))
    assert m_cfg["d_model"] % m_cfg["n_heads"] == 0
    s_cfg = validate_model_config(load_json_config(ROOT / "configs" / "model_config_small.json"))
    assert s_cfg["vocab_size"] < m_cfg["vocab_size"]
    validate_training_config(load_json_config(ROOT / "configs" / "training_config.json"))
    validate_generation_config(load_json_config(ROOT / "configs" / "generation_config.json"))


def test_reproducible_seeding() -> None:
    set_seed(123)
    a = torch.randn(4, 4)
    set_seed(123)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)
