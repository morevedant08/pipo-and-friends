"""Unit tests for the optional-dependency `local_hf_4bit` provider (no GPU/downloads)."""

from __future__ import annotations

import builtins
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.core.config import ConfigBundle
from app.providers.factory import build_providers
from app.providers.local_hf_llm import (
    LocalHF4BitLLMProvider,
    parse_safety_verdict_json,
    parse_script_draft_json,
)
from app.providers.mock_llm import MockLLMProvider
from app.schemas.pipeline import TopicCandidate


def _sample_script_json(test_config: ConfigBundle) -> str:
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="hf_sample",
        title="Why Do Leaves Turn Gold?",
        theme="Leaves show hidden colours in autumn",
        format_id="fun_fact",
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    return json.dumps(draft.model_dump())


def test_factory_registers_local_hf_4bit_without_importing_torch(
    test_config: ConfigBundle,
) -> None:
    env_with_hf = test_config.env.model_copy(update={"llm_provider": "local_hf_4bit"})
    cfg = replace(test_config, env=env_with_hf)
    registry = build_providers(cfg)
    assert isinstance(registry.llm, LocalHF4BitLLMProvider)
    assert registry.llm.provider_name == "local_hf_4bit"
    # Heavy ML libraries must NOT be imported eagerly on Mac
    assert "bitsandbytes" not in sys.modules


def test_local_hf_missing_kaggle_extra_raises_clear_error(
    test_config: ConfigBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = LocalHF4BitLLMProvider(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit=True,
        config_dir=test_config.config_dir,
    )
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "transformers", "bitsandbytes"}:
            raise ImportError(f"Simulated missing package: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t1",
        title="Why Do Leaves Turn Gold?",
        theme="Autumn leaf colours",
        format_id="fun_fact",
    )
    with pytest.raises(RuntimeError, match=r"\.\[kaggle\]"):
        provider.generate_script(
            topic=topic,
            format_cfg=fmt,
            bible=test_config.character_bible,
            audience=test_config.settings.audience,
        )


def test_local_hf_strips_code_fences_and_parses_pydantic(test_config: ConfigBundle) -> None:
    payload = _sample_script_json(test_config)
    fenced = f"Here is your script:\n```json\n{payload}\n```\nEnjoy!"

    seen_prompts: list[str] = []

    def fake_pipeline(prompt: str, **kwargs: Any) -> list[dict[str, str]]:
        seen_prompts.append(prompt)
        return [{"generated_text": prompt + fenced}]

    provider = LocalHF4BitLLMProvider(
        config_dir=test_config.config_dir,
        pipeline_fn=fake_pipeline,
    )
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t_fence",
        title="Why Do Leaves Turn Gold?",
        theme="Autumn leaf colours",
        format_id="fun_fact",
    )
    draft, prompt_used = provider.generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
        feedback="Keep sentences under 10 words.",
    )
    assert draft.format_id == "fun_fact"
    assert len(draft.scenes) >= 3
    assert "Keep sentences under 10 words." in prompt_used
    assert "Grumpo" in prompt_used
    assert len(seen_prompts) == 1


def test_local_hf_malformed_json_raises_value_error(test_config: ConfigBundle) -> None:
    def bad_pipeline(prompt: str, **kwargs: Any) -> list[dict[str, str]]:
        return [{"generated_text": "```json\n{not valid json\n```"}]

    provider = LocalHF4BitLLMProvider(
        config_dir=test_config.config_dir,
        pipeline_fn=bad_pipeline,
    )
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t_bad",
        title="Broken Output",
        theme="Test malformed output",
        format_id="fun_fact",
    )
    with pytest.raises(ValueError, match="Invalid JSON|unclosed JSON|JSON"):
        provider.generate_script(
            topic=topic,
            format_cfg=fmt,
            bible=test_config.character_bible,
            audience=test_config.settings.audience,
        )

    with pytest.raises(ValueError, match="JSON object"):
        parse_script_draft_json("plain text with no braces")
    with pytest.raises(ValueError, match="schema validation"):
        parse_safety_verdict_json('{"verdict": "unknown_status"}')


def test_local_hf_with_fake_model_and_tokenizer_object(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    payload = _sample_script_json(test_config)
    verdict_json = json.dumps({"verdict": "pass", "reasons": [], "uncertain_factual_claims": []})
    responses = iter([payload, verdict_json, "Original lesson about sharing colours kindly."])

    class FakeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return f"<|user|>{messages[0]['content']}<|assistant|>"

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, list[list[int]]]:
            return {"input_ids": [[1, 2, 3]]}

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            return next(responses)

    class FakeModel:
        def generate(self, **kwargs: Any) -> list[list[int]]:
            # Simulate 3 prompt tokens + generated tokens
            return [[1, 2, 3, 10, 11, 12]]

    models_dir = tmp_path / "models"
    (models_dir / "llm_4bit").mkdir(parents=True)
    (models_dir / "llm_4bit" / "config.json").write_text("{}", encoding="utf-8")

    provider = LocalHF4BitLLMProvider(
        models_dir=models_dir,
        config_dir=test_config.config_dir,
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
    )
    assert provider._resolve_model_source() == str(models_dir / "llm_4bit")

    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t_model",
        title="Why Do Leaves Turn Gold?",
        theme="Autumn leaf colours",
        format_id="fun_fact",
    )
    draft, _ = provider.generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    verdict = provider.judge_script_safety(
        script=draft,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
        judge_prompt="Check safety",
    )
    theme = provider.extract_theme("autumn leaves changing colour")
    assert verdict.verdict == "pass"
    assert "sharing colours" in theme
