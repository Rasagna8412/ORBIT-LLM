"""Pydantic v2 request and response schemas for the ORBIT-LLM FastAPI server."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _validate_safe_name(value: Optional[str], field_name: str) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank.")
    if any(sep in cleaned for sep in ("/", "\\", "..")) or ":" in cleaned:
        raise ValueError(f"{field_name} must be a simple filename without path traversal.")
    return cleaned


class HealthResponse(BaseModel):
    status: Literal["ok"]
    project: str
    version: str
    model_loaded: bool
    device: str
    training_stage: str
    is_trained: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    parameter_count: int
    vocab_size: int
    tokenizer_vocab_size: int
    context_length: int
    n_layers: int
    n_heads: int
    d_model: int
    d_ff: int
    normalization: str
    positional_encoding: str
    training_stage: str
    is_trained: bool
    checkpoint_name: Optional[str]
    device: str
    warning: Optional[str]
    config: Dict[str, Any]
    available_checkpoints: List[Dict[str, Any]]
    available_configs: List[str]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    strategy: Literal["greedy", "temperature", "top_k", "top_p"] = "top_p"
    temperature: float = Field(default=0.8, gt=0.0, le=5.0)
    top_k: int = Field(default=40, ge=0, le=10000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=5.0, allow_inf_nan=False)
    no_repeat_ngram_size: int = Field(default=0, ge=0, le=20)
    penalize_prompt_tokens: bool = False
    protect_utf8_bytes: bool = True
    ngram_soft_guard_threshold: Optional[float] = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    seed: Optional[int] = Field(default=None, ge=0)
    stop_on_eos: bool = True


class GenerateResponse(BaseModel):
    prompt: str
    generated_text: str
    full_text: str
    prompt_tokens: int
    tokens_generated: int
    stopped_on_eos: bool
    elapsed_seconds: float
    tokens_per_second: float
    device: str
    training_stage: str
    is_trained: bool
    warning: Optional[str]
    memory_stats: Dict[str, Any]


class LoadModelRequest(BaseModel):
    mode: Literal["random_init", "checkpoint"] = "random_init"
    config_name: str = "model_config_small.json"
    checkpoint_name: Optional[str] = None
    tokenizer_name: Optional[str] = "tokenizer_smoke"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: Optional[int] = Field(default=42, ge=0)

    @field_validator("config_name")
    @classmethod
    def check_config_name(cls, v: str) -> str:
        res = _validate_safe_name(v, "config_name")
        assert res is not None
        return res

    @field_validator("checkpoint_name")
    @classmethod
    def check_checkpoint_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_safe_name(v, "checkpoint_name")

    @field_validator("tokenizer_name")
    @classmethod
    def check_tokenizer_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_safe_name(v, "tokenizer_name")


class LoadModelResponse(BaseModel):
    status: Literal["loaded"]
    message: str
    model_info: ModelInfoResponse


class MetricsResponse(BaseModel):
    total_requests: int
    total_tokens_generated: int
    last_generation: Optional[Dict[str, Any]]
    hardware: Dict[str, Any]
    memory: Dict[str, Any]
    training_stage: str
    is_trained: bool
