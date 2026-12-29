"""FastAPI backend server for local ORBIT-LLM inference and inspection."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from orbit.api.schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    LoadModelRequest,
    LoadModelResponse,
    MetricsResponse,
    ModelInfoResponse,
)
from orbit.inference import ORBITInference, list_available_checkpoints, load_model_bundle
from orbit.model import ORBITConfig, ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.utilities.device import detect_hardware, get_memory_stats, resolve_device
from orbit.utilities.reproducibility import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ORBITAppState:
    """Thread-safe state container holding the active ORBITInference engine and metrics."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        default_config_name: str = "model_config_small.json",
    ) -> None:
        self.project_root = Path(project_root)
        self.configs_dir = self.project_root / "configs"
        self.checkpoints_dir = self.project_root / "checkpoints"
        self.frontend_dir = self.project_root / "interface" / "frontend"
        self.lock = threading.Lock()

        self.hardware_profile = detect_hardware()
        self.total_requests = 0
        self.total_tokens_generated = 0
        self.last_generation: Optional[Dict[str, Any]] = None
        self.engine: Optional[ORBITInference] = None

        self._initialize_default_engine(default_config_name)

    def _resolve_tokenizer(self, tokenizer_name: Optional[str]) -> ORBITTokenizer:
        if tokenizer_name:
            tok_dir = (self.checkpoints_dir / tokenizer_name).resolve()
            if tok_dir.parent == self.checkpoints_dir.resolve() and tok_dir.is_dir():
                return ORBITTokenizer.load(tok_dir)

        sample_corpus = self.project_root / "data" / "tokenizer_corpus" / "sample_multilingual.txt"
        if sample_corpus.is_file():
            text = sample_corpus.read_text(encoding="utf-8")
            return ORBITTokenizer.train([text] * 2, vocab_size=600, min_frequency=2)
        return ORBITTokenizer.from_base_bytes()

    def _initialize_default_engine(self, config_name: str) -> None:
        cfg_path = self.configs_dir / config_name
        if not cfg_path.is_file():
            cfg = ORBITConfig(
                model_name="ORBIT-LLM-Small-CPU",
                vocab_size=1000,
                n_layers=2,
                n_heads=4,
                d_model=128,
                context_length=128,
                d_ff=512,
            )
        else:
            cfg = ORBITConfig.from_json(cfg_path)

        set_seed(42)
        device = resolve_device("auto")
        tokenizer = self._resolve_tokenizer("tokenizer_smoke")
        if tokenizer.vocab_size > cfg.vocab_size:
            tokenizer = ORBITTokenizer.from_base_bytes()
        model = ORBITModel(cfg).to(device)
        self.engine = ORBITInference(
            model=model,
            tokenizer=tokenizer,
            training_stage="random_init",
            checkpoint_name=None,
        )

    def list_configs(self) -> List[str]:
        if not self.configs_dir.is_dir():
            return []
        return sorted(
            p.name for p in self.configs_dir.glob("model_config*.json") if p.is_file()
        )

    def get_model_info(self) -> ModelInfoResponse:
        if self.engine is None:
            raise RuntimeError("Model engine is not initialized.")
        info = self.engine.model_info()
        info["config"] = self.engine.model.config.to_dict()
        info["available_checkpoints"] = list_available_checkpoints(self.checkpoints_dir)
        info["available_configs"] = self.list_configs()
        return ModelInfoResponse(**info)

    def load_model(self, req: LoadModelRequest) -> ModelInfoResponse:
        with self.lock:
            if req.mode == "checkpoint":
                if not req.checkpoint_name:
                    raise ValueError("checkpoint_name is required when mode='checkpoint'.")
                ckpt_path = (self.checkpoints_dir / req.checkpoint_name).resolve()
                if ckpt_path.parent != self.checkpoints_dir.resolve() or not ckpt_path.is_file():
                    raise FileNotFoundError(
                        f"Checkpoint '{req.checkpoint_name}' not found inside checkpoints directory."
                    )

                tok_dir = (
                    (self.checkpoints_dir / req.tokenizer_name).resolve()
                    if req.tokenizer_name
                    else None
                )
                if tok_dir is not None and tok_dir.is_dir():
                    bundle = load_model_bundle(
                        tokenizer_dir=tok_dir,
                        checkpoint_path=ckpt_path,
                        device=req.device,
                        seed=req.seed,
                    )
                    self.engine = ORBITInference(
                        model=bundle.model,
                        tokenizer=bundle.tokenizer,
                        training_stage=bundle.training_stage,
                        checkpoint_name=bundle.checkpoint_name,
                    )
                else:
                    # Load checkpoint with fallback resolved tokenizer
                    from orbit.training.checkpoint import load_checkpoint

                    device = resolve_device(req.device)
                    payload = load_checkpoint(ckpt_path, map_location=device)
                    tok = self._resolve_tokenizer(req.tokenizer_name)
                    if tok.vocab_size > payload.model_config.vocab_size:
                        tok = ORBITTokenizer.from_base_bytes()
                    model = ORBITModel(payload.model_config)
                    model.load_state_dict(payload.model_state_dict)
                    model = model.to(device)
                    self.engine = ORBITInference(
                        model=model,
                        tokenizer=tok,
                        training_stage=payload.training_stage,
                        checkpoint_name=ckpt_path.name,
                    )
            else:
                cfg_path = (self.configs_dir / req.config_name).resolve()
                if cfg_path.parent != self.configs_dir.resolve() or not cfg_path.is_file():
                    raise FileNotFoundError(
                        f"Model config '{req.config_name}' not found inside configs directory."
                    )
                if req.seed is not None:
                    set_seed(req.seed)
                device = resolve_device(req.device)
                cfg = ORBITConfig.from_json(cfg_path)
                tok = self._resolve_tokenizer(req.tokenizer_name)
                if tok.vocab_size > cfg.vocab_size:
                    tok = ORBITTokenizer.from_base_bytes()
                model = ORBITModel(cfg).to(device)
                self.engine = ORBITInference(
                    model=model,
                    tokenizer=tok,
                    training_stage="random_init",
                    checkpoint_name=None,
                )

            return self.get_model_info()


def create_app(
    project_root: Path = PROJECT_ROOT,
    default_config_name: str = "model_config_small.json",
) -> FastAPI:
    """Create and configure the ORBIT-LLM FastAPI application."""
    state = ORBITAppState(project_root=project_root, default_config_name=default_config_name)

    application = FastAPI(
        title="ORBIT-LLM v0.1 Local API",
        description="Local inference and telemetry API for the ORBIT baseline Transformer.",
        version="0.1.0",
    )
    application.state.orbit = state

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        eng = state.engine
        return HealthResponse(
            status="ok",
            project="ORBIT-LLM",
            version="0.1",
            model_loaded=eng is not None,
            device=str(eng.device) if eng is not None else "none",
            training_stage=eng.training_stage if eng is not None else "unloaded",
            is_trained=eng.is_trained if eng is not None else False,
        )

    @application.get("/model/info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        try:
            return state.get_model_info()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @application.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        with state.lock:
            if state.engine is None:
                raise HTTPException(status_code=503, detail="No ORBIT model is loaded.")
            try:
                res = state.engine.generate_with_metrics(
                    prompt=req.prompt,
                    max_tokens=req.max_new_tokens,
                    strategy=req.strategy,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    top_p=req.top_p,
                    seed=req.seed,
                    stop_on_eos=req.stop_on_eos,
                    truncate_prompt=True,
                    repetition_penalty=req.repetition_penalty,
                    no_repeat_ngram_size=req.no_repeat_ngram_size,
                    penalize_prompt_tokens=req.penalize_prompt_tokens,
                    protect_utf8_bytes=req.protect_utf8_bytes,
                    ngram_soft_guard_threshold=req.ngram_soft_guard_threshold,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

            payload = res.to_dict()
            state.total_requests += 1
            state.total_tokens_generated += res.tokens_generated
            state.last_generation = {
                "tokens_generated": res.tokens_generated,
                "elapsed_seconds": res.elapsed_seconds,
                "tokens_per_second": res.tokens_per_second,
                "stopped_on_eos": res.stopped_on_eos,
                "strategy": req.strategy,
                "repetition_penalty": req.repetition_penalty,
                "no_repeat_ngram_size": req.no_repeat_ngram_size,
                "penalize_prompt_tokens": req.penalize_prompt_tokens,
            }
            return GenerateResponse(**payload)

    @application.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        eng = state.engine
        mem = get_memory_stats(eng.device if eng is not None else None)
        return MetricsResponse(
            total_requests=state.total_requests,
            total_tokens_generated=state.total_tokens_generated,
            last_generation=state.last_generation,
            hardware=state.hardware_profile.to_dict(),
            memory=mem,
            training_stage=eng.training_stage if eng is not None else "unloaded",
            is_trained=eng.is_trained if eng is not None else False,
        )

    @application.post("/model/load", response_model=LoadModelResponse)
    def model_load(req: LoadModelRequest) -> LoadModelResponse:
        try:
            info = state.load_model(req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model load failed: {exc}") from exc

        desc = (
            f"Loaded checkpoint '{req.checkpoint_name}'"
            if req.mode == "checkpoint"
            else f"Initialized random model from '{req.config_name}'"
        )
        return LoadModelResponse(status="loaded", message=desc, model_info=info)

    if state.frontend_dir.is_dir():
        @application.get("/")
        def serve_index() -> FileResponse:
            index_file = state.frontend_dir / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=404, detail="Frontend index.html not found.")
            return FileResponse(index_file)

        application.mount(
            "/static",
            StaticFiles(directory=str(state.frontend_dir)),
            name="static",
        )

    return application


app = create_app()
