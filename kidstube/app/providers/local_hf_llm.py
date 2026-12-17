"""Hugging Face 4-bit quantized local LLM provider (for Kaggle GPU execution)."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.providers.base import LLMProvider
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import SafetyJudgeVerdict, ScriptDraft, TopicCandidate
from app.scripts.parser import (
    ScriptParseError,
    ScriptTruncatedError,
    extract_json_object,
    parse_safety_verdict_json,
    parse_script_draft_json,
    strip_code_fences,
    strip_echoed_prompt,
)
from app.scripts.prompts import build_script_prompt

logger = get_logger(__name__)

DEFAULT_SYSTEM_MESSAGE = (
    "You are the head scriptwriter for the original children's educational YouTube Shorts "
    "channel 'Pipo & Friends' (ages 4-7). Follow every rule strictly and output ONLY valid JSON."
)

__all__ = [
    "DEFAULT_SYSTEM_MESSAGE",
    "LocalHF4BitLLMProvider",
    "extract_json_object",
    "parse_safety_verdict_json",
    "parse_script_draft_json",
    "strip_code_fences",
]


def _extract_generated_text(result: Any, prompt: str) -> str:
    """Normalize outputs from HF pipelines, callables, or mocks (completion only)."""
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
    stripped, detected = strip_echoed_prompt(text)
    if detected:
        text = stripped
    return text.strip()


def _extract_input_len(inputs: Any) -> int:
    """Read prompt sequence length from `dict`, HuggingFace `BatchEncoding`, or attr objects."""
    input_ids: Any = None
    if isinstance(inputs, Mapping) and "input_ids" in inputs:
        input_ids = inputs["input_ids"]
    elif hasattr(inputs, "input_ids"):
        input_ids = inputs.input_ids
    if input_ids is None:
        return 0
    if hasattr(input_ids, "shape") and len(input_ids.shape) >= 2:
        return int(input_ids.shape[1])
    return len(input_ids[0])


def _slice_new_tokens(outputs: Any, input_len: int) -> Any:
    """Return ONLY newly generated token IDs (`output_ids[:, input_len:]`)."""
    if hasattr(outputs, "shape") and len(outputs.shape) >= 2:
        return outputs[:, input_len:][0]
    row = outputs[0]
    return row[input_len:] if input_len > 0 else row


def _collect_eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    eos_ids: set[int] = set()
    candidates = [
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ]
    for candidate in candidates:
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            for item in candidate:
                if isinstance(item, int):
                    eos_ids.add(item)
    return eos_ids


def _restore_prefill(completion: str, prefill: str) -> str:
    """Prepend `prefill` back when generation continued directly inside the prefilled token."""
    cleaned = completion.strip()
    if not prefill:
        return cleaned
    if cleaned.startswith(('"', "}")) and prefill == "{":
        return prefill + cleaned
    return cleaned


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
        max_new_tokens: int = 1600,
        temperature: float = 0.7,
        system_message: str = DEFAULT_SYSTEM_MESSAGE,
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
        self._system_message = system_message
        self.last_raw_output: str | None = None
        self.last_prompt_used: str | None = None
        self.last_generation_truncated: bool = False
        self.last_model_load_sec: float | None = None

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
        t_load0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
        self._model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
        self.last_model_load_sec = round(time.perf_counter() - t_load0, 3)
        logger.info("Loaded local_hf_4bit model in %.2fs", self.last_model_load_sec)

    def unload(self) -> None:
        """Release LLM weights and CUDA memory before loading Kokoro TTS."""
        had_model = self._model is not None or self._tokenizer is not None
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        try:
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        if had_model:
            logger.info("Unloaded local_hf_4bit model and freed GPU cache before TTS.")

    def _format_chat_prompt(
        self,
        prompt: str,
        *,
        system_message: str | None = None,
        assistant_prefill: str = "",
    ) -> str:
        sys_msg = self._system_message if system_message is None else system_message
        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            messages: list[dict[str, str]] = []
            if sys_msg:
                messages.append({"role": "system", "content": sys_msg})
            messages.append({"role": "user", "content": prompt})
            rendered = str(
                self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
            return rendered + assistant_prefill
        return prompt + assistant_prefill

    def _run_text_generation(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        *,
        assistant_prefill: str = "",
        system_message: str | None = None,
    ) -> str:
        self._ensure_backend()
        self.last_generation_truncated = False
        token_limit = max_new_tokens or self._max_new_tokens

        if self._pipeline_fn is not None:
            formatted = self._format_chat_prompt(
                prompt,
                system_message=system_message,
                assistant_prefill=assistant_prefill,
            )
            try:
                raw = self._pipeline_fn(
                    formatted,
                    max_new_tokens=token_limit,
                    do_sample=self._temperature > 0,
                    temperature=self._temperature,
                )
            except TypeError:
                raw = self._pipeline_fn(formatted)
            completion = _extract_generated_text(raw, formatted)
            return _restore_prefill(completion, assistant_prefill)

        assert self._model is not None and self._tokenizer is not None
        formatted = self._format_chat_prompt(
            prompt,
            system_message=system_message,
            assistant_prefill=assistant_prefill,
        )
        inputs = self._tokenizer(formatted, return_tensors="pt")
        if hasattr(self._model, "device") and hasattr(inputs, "to"):
            inputs = inputs.to(self._model.device)
        input_len = _extract_input_len(inputs)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": token_limit,
            "do_sample": self._temperature > 0,
        }
        if self._temperature > 0:
            gen_kwargs["temperature"] = self._temperature
        outputs = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = _slice_new_tokens(outputs, input_len)
        gen_count = int(new_tokens.shape[0]) if hasattr(new_tokens, "shape") else len(new_tokens)
        last_tok: int | None = None
        if gen_count > 0:
            raw_last = new_tokens[-1]
            last_tok = int(raw_last.item() if hasattr(raw_last, "item") else raw_last)
        eos_ids = _collect_eos_token_ids(self._model, self._tokenizer)
        stopped_by_eos = last_tok is not None and last_tok in eos_ids
        self.last_generation_truncated = bool(gen_count >= token_limit and not stopped_by_eos)

        decoded = str(self._tokenizer.decode(new_tokens, skip_special_tokens=True))
        return _restore_prefill(decoded, assistant_prefill)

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
        self.last_prompt_used = None
        self.last_generation_truncated = False
        followup_prompt = (topic.metadata or {}).get("_followup_prompt")
        if isinstance(followup_prompt, str) and followup_prompt.strip():
            prompt = followup_prompt.strip()
        else:
            prompt = build_script_prompt(
                topic=topic,
                format_cfg=format_cfg,
                bible=bible,
                audience=audience,
                language=language,
                feedback=feedback,
                config_dir=self._config_dir,
            )
        self.last_prompt_used = prompt
        raw_output = self._run_text_generation(prompt, assistant_prefill="{")
        self.last_raw_output = raw_output
        try:
            draft = parse_script_draft_json(
                raw_output,
                bible=bible,
                expected_format_id=format_cfg.id,
                config_dir=self._config_dir,
            )
        except ScriptParseError as exc:
            if self.last_generation_truncated:
                raise ScriptTruncatedError(
                    f"Generation stopped at max_new_tokens={self._max_new_tokens} "
                    f"(truncated): {exc}",
                    raw_text=raw_output,
                    errors=[str(exc)],
                ) from exc
            raise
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
        raw_output = self._run_text_generation(
            judge_prompt,
            max_new_tokens=320,
            assistant_prefill="{",
        )
        return parse_safety_verdict_json(raw_output)
