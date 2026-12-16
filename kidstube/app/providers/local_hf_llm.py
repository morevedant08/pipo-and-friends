"""Hugging Face 4-bit quantized local LLM provider (for Kaggle GPU execution)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.providers.base import LLMProvider
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import SafetyJudgeVerdict, ScriptDraft, TopicCandidate
from app.scripts.parser import (
    extract_json_object,
    parse_safety_verdict_json,
    parse_script_draft_json,
    strip_code_fences,
)
from app.scripts.prompts import build_script_prompt

logger = get_logger(__name__)

__all__ = [
    "LocalHF4BitLLMProvider",
    "extract_json_object",
    "parse_safety_verdict_json",
    "parse_script_draft_json",
    "strip_code_fences",
]


def _extract_generated_text(result: Any, prompt: str) -> str:
    """Normalize outputs from HF pipelines, callables, or simple mock responses."""
    if isinstance(result, str):
        text = result
    elif isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict) and "generated_text" in first:
            raw_gen = first["generated_text"]
            if isinstance(raw_gen, list) and raw_gen:
                last_msg = raw_gen[-1]
                text = (
                    str(last_msg.get("content", ""))
                    if isinstance(last_msg, dict)
                    else str(last_msg)
                )
            else:
                text = str(raw_gen)
        elif isinstance(first, str):
            text = first
        else:
            text = str(first)
    elif isinstance(result, dict) and "generated_text" in result:
        text = str(result["generated_text"])
    else:
        text = str(result)

    if text.startswith(prompt):
        text = text[len(prompt) :]
    return text.strip()


class LocalHF4BitLLMProvider(LLMProvider):
    """Local Hugging Face 4-bit quantized instruct LLM provider (`local_hf_4bit`).

    Heavy libraries (`torch`, `transformers`, `bitsandbytes`, `accelerate`) are
    imported lazily only when model inference is invoked so the Mac install stays light.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = True,
        models_dir: Path | None = None,
        config_dir: Path | None = None,
        pipeline_fn: Callable[..., Any] | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        max_new_tokens: int = 1200,
        temperature: float = 0.7,
    ) -> None:
        self._model_id = model_id
        self._load_in_4bit = load_in_4bit
        self._models_dir = models_dir
        self._config_dir = config_dir
        self._pipeline_fn = pipeline_fn
        self._model = model
        self._tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self.last_raw_output: str | None = None

    @property
    def provider_name(self) -> str:
        return "local_hf_4bit"

    def _resolve_model_source(self) -> str:
        base_dir = self._models_dir
        if base_dir is None:
            env_dir = os.environ.get("KIDSTUBE_MODELS_DIR", "").strip()
            if env_dir:
                base_dir = Path(env_dir)
        if base_dir is not None:
            local_dir = base_dir / "llm_4bit"
            if (local_dir / "config.json").exists():
                return str(local_dir)
        return self._model_id

    def _ensure_backend(self) -> None:
        if self._pipeline_fn is not None:
            return
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Missing optional [kaggle] dependencies required for 'local_hf_4bit' "
                "(torch, transformers, bitsandbytes, accelerate). Install them with: "
                "pip install -e '.[kaggle]'"
            ) from exc

        quant_config: Any = None
        if self._load_in_4bit:
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit loading requires `bitsandbytes` from the [kaggle] extra. "
                    "Install with: pip install -e '.[kaggle]'"
                ) from exc
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        source = self._resolve_model_source()
        logger.info("Loading local_hf_4bit model from '%s' (4bit=%s)", source, self._load_in_4bit)
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
        self._model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)

    def _format_chat_prompt(self, prompt: str) -> str:
        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            return str(
                self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        return prompt

    def _run_text_generation(self, prompt: str, max_new_tokens: int | None = None) -> str:
        self._ensure_backend()
        token_limit = max_new_tokens or self._max_new_tokens

        if self._pipeline_fn is not None:
            formatted = self._format_chat_prompt(prompt)
            try:
                raw = self._pipeline_fn(
                    formatted,
                    max_new_tokens=token_limit,
                    do_sample=self._temperature > 0,
                    temperature=self._temperature,
                )
            except TypeError:
                raw = self._pipeline_fn(formatted)
            return _extract_generated_text(raw, formatted)

        assert self._model is not None and self._tokenizer is not None
        formatted = self._format_chat_prompt(prompt)
        inputs = self._tokenizer(formatted, return_tensors="pt")
        if hasattr(self._model, "device") and hasattr(inputs, "to"):
            inputs = inputs.to(self._model.device)
        prompt_len = (
            len(inputs["input_ids"][0])
            if isinstance(inputs, dict) and "input_ids" in inputs
            else 0
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": token_limit,
            "do_sample": self._temperature > 0,
        }
        if self._temperature > 0:
            gen_kwargs["temperature"] = self._temperature
        outputs = self._model.generate(**inputs, **gen_kwargs)
        token_ids = outputs[0]
        if prompt_len and len(token_ids) > prompt_len:
            token_ids = token_ids[prompt_len:]
        decoded = str(self._tokenizer.decode(token_ids, skip_special_tokens=True))
        return decoded.strip()

    def generate_script(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        audience: AudienceSettings,
        language: str = "en",
        feedback: str | None = None,
    ) -> tuple[ScriptDraft, str]:
        self.last_raw_output = None
        prompt = build_script_prompt(
            topic=topic,
            format_cfg=format_cfg,
            bible=bible,
            audience=audience,
            language=language,
            feedback=feedback,
            config_dir=self._config_dir,
        )
        raw_output = self._run_text_generation(prompt)
        self.last_raw_output = raw_output
        draft = parse_script_draft_json(
            raw_output,
            bible=bible,
            expected_format_id=format_cfg.id,
            config_dir=self._config_dir,
        )
        logger.info(
            "LocalHF4BitLLMProvider generated script '%s' (%d words, %.1fs est)",
            draft.title,
            draft.spoken_word_count,
            draft.estimated_duration_sec,
        )
        return draft, prompt

    def extract_theme(self, raw_trend_text: str) -> str:
        cleaned = " ".join(raw_trend_text.strip().split())
        prompt = (
            "Convert this topic signal into one original, 100% copyright-free, "
            "kid-friendly lesson theme for ages 4-7 in one short sentence.\n"
            f"Signal: {cleaned}\nTheme:"
        )
        raw_output = self._run_text_generation(prompt, max_new_tokens=96)
        return " ".join(strip_code_fences(raw_output).split())[:160]

    def judge_script_safety(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        audience: AudienceSettings,
        judge_prompt: str,
    ) -> SafetyJudgeVerdict:
        raw_output = self._run_text_generation(judge_prompt, max_new_tokens=320)
        return parse_safety_verdict_json(raw_output)
