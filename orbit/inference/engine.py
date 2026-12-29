"""Local inference engine wrapping ORBITModel, ORBITTokenizer, and AutoregressiveGenerator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, overload

import torch

from orbit.generation import AutoregressiveGenerator, GenerationConfig
from orbit.model import ORBITModel
from orbit.tokenizer import ORBITTokenizer
from orbit.training.sft_dataset import (
    COMPACT_ROLE_FORMAT,
    SFTChatFormat,
    encode_inference_turns,
)
from orbit.utilities.device import get_memory_stats
from orbit.utilities.logging import get_logger

TRAINED_STAGES = {"pretraining", "fine_tuning", "instruction_tuning"}


@dataclass
class InferenceResponse:
    """Complete output and telemetry from an ORBITInference generation call."""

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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ORBITInference:
    """High-level local inference interface for ORBIT-LLM."""

    def __init__(
        self,
        model: ORBITModel,
        tokenizer: ORBITTokenizer,
        training_stage: str = "random_init",
        checkpoint_name: Optional[str] = None,
    ) -> None:
        if tokenizer.vocab_size > model.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({model.config.vocab_size})."
            )

        self.model = model
        self.tokenizer = tokenizer
        self.training_stage = training_stage
        self.checkpoint_name = checkpoint_name
        self.generator = AutoregressiveGenerator(model, tokenizer=tokenizer)
        self.logger = get_logger("orbit.inference")
        self.model.eval()

        self.warning_message = self._build_training_warning()
        if self.warning_message:
            self.logger.warning(self.warning_message)

    @property
    def is_trained(self) -> bool:
        return self.training_stage in TRAINED_STAGES

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _build_training_warning(self) -> Optional[str]:
        if self.training_stage == "random_init":
            return (
                "ORBIT-LLM parameters are randomly initialized (UNTRAINED). "
                "Generated text is raw experimental output and does not reflect language understanding."
            )
        if self.training_stage == "smoke_training":
            return (
                "ORBIT-LLM has only completed smoke training for pipeline verification. "
                "Do not interpret outputs as meaningful language competence."
            )
        return None

    def model_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model.config.model_name,
            "version": self.model.config.version,
            "parameter_count": self.model.count_parameters(),
            "vocab_size": self.model.config.vocab_size,
            "tokenizer_vocab_size": self.tokenizer.vocab_size,
            "context_length": self.model.config.context_length,
            "n_layers": self.model.config.n_layers,
            "n_heads": self.model.config.n_heads,
            "d_model": self.model.config.d_model,
            "d_ff": self.model.config.d_ff,
            "normalization": self.model.config.normalization,
            "positional_encoding": self.model.config.positional_encoding,
            "training_stage": self.training_stage,
            "is_trained": self.is_trained,
            "checkpoint_name": self.checkpoint_name,
            "device": str(self.device),
            "warning": self.warning_message,
        }

    @staticmethod
    def format_conversation_prompt(
        turns: Sequence[Dict[str, str]],
        chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    ) -> str:
        """Render turns using the canonical conversation serialization template."""
        return chat_format.format_prompt_for_inference(turns)

    def encode_conversation_prompt(
        self,
        turns: Sequence[Dict[str, str]],
        chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
        truncate_prompt: bool = True,
    ) -> List[int]:
        """Encode single-turn or multi-turn conversation prefixes identically to SFT training."""
        return encode_inference_turns(
            tokenizer=self.tokenizer,
            turns=turns,
            chat_format=chat_format,
            context_length=self.model.config.context_length,
            truncate_prompt=truncate_prompt,
        )

    def _run_generation_from_ids(
        self,
        prompt_text: str,
        prompt_ids: List[int],
        max_tokens: int,
        strategy: str,
        temperature: float,
        top_k: int,
        top_p: float,
        seed: Optional[int],
        stop_on_eos: bool,
        truncate_prompt: bool,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        penalize_prompt_tokens: bool,
        protect_utf8_bytes: bool,
        ngram_soft_guard_threshold: Optional[float],
    ) -> InferenceResponse:
        gen_cfg = GenerationConfig(
            max_new_tokens=max_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eos=stop_on_eos,
            truncate_prompt=truncate_prompt,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt_tokens=penalize_prompt_tokens,
            protect_utf8_bytes=protect_utf8_bytes,
            ngram_soft_guard_threshold=ngram_soft_guard_threshold,
        )
        result = self.generator.generate(prompt_ids, config=gen_cfg)
        generated_text = self.tokenizer.decode(result.generated_ids, skip_special_tokens=True)
        full_text = prompt_text + generated_text
        mem = get_memory_stats(self.device)

        return InferenceResponse(
            prompt=prompt_text,
            generated_text=generated_text,
            full_text=full_text,
            prompt_tokens=result.prompt_length,
            tokens_generated=result.tokens_generated,
            stopped_on_eos=result.stopped_on_eos,
            elapsed_seconds=round(result.elapsed_seconds, 4),
            tokens_per_second=round(result.tokens_per_second, 2),
            device=str(self.device),
            training_stage=self.training_stage,
            is_trained=self.is_trained,
            warning=self.warning_message,
            memory_stats=mem,
        )

    def generate_with_metrics(
        self,
        prompt: str,
        max_tokens: int = 64,
        strategy: str = "top_p",
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        truncate_prompt: bool = True,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt_tokens: bool = False,
        protect_utf8_bytes: bool = True,
        ngram_soft_guard_threshold: Optional[float] = None,
    ) -> InferenceResponse:
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be str, got {type(prompt).__name__}")

        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(prompt_ids) == 0:
            bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 0
            prompt_ids = [bos]

        return self._run_generation_from_ids(
            prompt_text=prompt,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eos=stop_on_eos,
            truncate_prompt=truncate_prompt,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt_tokens=penalize_prompt_tokens,
            protect_utf8_bytes=protect_utf8_bytes,
            ngram_soft_guard_threshold=ngram_soft_guard_threshold,
        )

    def generate_from_turns_with_metrics(
        self,
        turns: Sequence[Dict[str, str]],
        max_tokens: int = 64,
        strategy: str = "top_p",
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        truncate_prompt: bool = True,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt_tokens: bool = False,
        protect_utf8_bytes: bool = True,
        ngram_soft_guard_threshold: Optional[float] = None,
        chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    ) -> InferenceResponse:
        """Run conversation inference using the exact canonical SFT turn serializer."""
        prompt_text = self.format_conversation_prompt(turns, chat_format=chat_format)
        prompt_ids = self.encode_conversation_prompt(
            turns, chat_format=chat_format, truncate_prompt=truncate_prompt
        )
        return self._run_generation_from_ids(
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eos=stop_on_eos,
            truncate_prompt=truncate_prompt,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt_tokens=penalize_prompt_tokens,
            protect_utf8_bytes=protect_utf8_bytes,
            ngram_soft_guard_threshold=ngram_soft_guard_threshold,
        )

    def generate_from_turns(
        self,
        turns: Sequence[Dict[str, str]],
        max_tokens: int = 64,
        strategy: str = "top_p",
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        truncate_prompt: bool = True,
        return_details: bool = False,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt_tokens: bool = False,
        protect_utf8_bytes: bool = True,
        ngram_soft_guard_threshold: Optional[float] = None,
        chat_format: SFTChatFormat = COMPACT_ROLE_FORMAT,
    ) -> str | InferenceResponse:
        resp = self.generate_from_turns_with_metrics(
            turns=turns,
            max_tokens=max_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eos=stop_on_eos,
            truncate_prompt=truncate_prompt,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt_tokens=penalize_prompt_tokens,
            protect_utf8_bytes=protect_utf8_bytes,
            ngram_soft_guard_threshold=ngram_soft_guard_threshold,
            chat_format=chat_format,
        )
        return resp if return_details else resp.generated_text

    @overload
    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        strategy: str = "top_p",
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        truncate_prompt: bool = True,
        return_details: bool = False,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt_tokens: bool = False,
        protect_utf8_bytes: bool = True,
        ngram_soft_guard_threshold: Optional[float] = None,
    ) -> str: ...

    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        strategy: str = "top_p",
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        truncate_prompt: bool = True,
        return_details: bool = False,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt_tokens: bool = False,
        protect_utf8_bytes: bool = True,
        ngram_soft_guard_threshold: Optional[float] = None,
    ) -> str | InferenceResponse:
        resp = self.generate_with_metrics(
            prompt=prompt,
            max_tokens=max_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eos=stop_on_eos,
            truncate_prompt=truncate_prompt,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt_tokens=penalize_prompt_tokens,
            protect_utf8_bytes=protect_utf8_bytes,
            ngram_soft_guard_threshold=ngram_soft_guard_threshold,
        )
        return resp if return_details else resp.generated_text
