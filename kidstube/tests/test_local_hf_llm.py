"""Unit tests for the optional-dependency `local_hf_4bit` provider (no GPU/downloads)."""

from __future__ import annotations

import builtins
import json
import sys
from collections import UserDict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.core.config import ConfigBundle
from app.providers.factory import build_providers
from app.providers.local_hf_llm import (
    DEFAULT_SYSTEM_MESSAGE,
    LocalHF4BitLLMProvider,
    parse_safety_verdict_json,
    parse_script_draft_json,
)
from app.providers.mock_llm import MockLLMProvider
from app.schemas.pipeline import TopicCandidate
from app.scripts.generator import ScriptRejectedError, generate_validated_script
from app.scripts.parser import ScriptTruncatedError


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


def test_local_hf_batch_encoding_slices_new_tokens_with_system_msg_and_prefill(
    test_config: ConfigBundle,
) -> None:
    payload = _sample_script_json(test_config)
    # Simulate assistant completion generated directly AFTER prefilled '{' (so no leading '{')
    completion_without_brace = payload.lstrip()[1:]
    recorded: dict[str, Any] = {}

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows

        @property
        def shape(self) -> tuple[int, int]:
            return (len(self._rows), len(self._rows[0]) if self._rows else 0)

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, tuple) and len(key) == 2:
                row_sel, col_sel = key
                rows = self._rows[row_sel] if isinstance(row_sel, slice) else [self._rows[row_sel]]
                sliced = [r[col_sel] for r in rows]
                return _FakeTensor(sliced) if isinstance(row_sel, slice) else sliced
            return self._rows[key]

    class _FakeBatchEncoding(UserDict[str, Any]):
        """Mimics HuggingFace BatchEncoding (subclasses UserDict, NOT dict)."""

        def to(self, _device: Any) -> _FakeBatchEncoding:
            return self

    class _BatchEncodingTokenizer:
        eos_token_id = 999

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            recorded["messages"] = messages
            recorded["add_generation_prompt"] = add_generation_prompt
            return (
                f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
                f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        def __call__(self, text: str, return_tensors: str = "pt") -> _FakeBatchEncoding:
            recorded["formatted_prompt"] = text
            return _FakeBatchEncoding({"input_ids": _FakeTensor([[1, 2, 3, 4]])})

        def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
            if isinstance(token_ids, _FakeTensor):
                flat = token_ids._rows[0]
            else:
                flat = list(token_ids)
            recorded["decoded_token_ids"] = flat
            recorded["skip_special_tokens"] = skip_special_tokens
            return completion_without_brace

    class _SliceFakeModel:
        def generate(self, **kwargs: Any) -> _FakeTensor:
            recorded["generate_kwargs"] = kwargs
            # 4 prompt tokens (1..4) + 3 generated tokens + eos (999)
            return _FakeTensor([[1, 2, 3, 4, 50, 51, 52, 999]])

    provider = LocalHF4BitLLMProvider(
        config_dir=test_config.config_dir,
        model=_SliceFakeModel(),
        tokenizer=_BatchEncodingTokenizer(),
    )
    assert provider._max_new_tokens >= 1600

    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t_slice",
        title="Why Do Stars Shine?",
        theme="Starlight twinkling through air",
        format_id="fun_fact",
    )
    draft, _ = provider.generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )

    assert draft.format_id == "fun_fact"
    assert recorded["add_generation_prompt"] is True
    assert recorded["messages"][0] == {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE}
    assert "You are Qwen" not in recorded["messages"][0]["content"]
    assert recorded["formatted_prompt"].endswith("<|im_start|>assistant\n{")
    # Prompt tokens 1..4 MUST NOT be decoded
    assert recorded["decoded_token_ids"] == [50, 51, 52, 999]
    assert recorded["skip_special_tokens"] is True
    assert provider.last_raw_output is not None
    assert provider.last_raw_output.startswith("{")
    assert "You are writing an original" not in provider.last_raw_output
    assert provider.last_generation_truncated is False


def test_local_hf_truncated_generation_reports_truncated_reason_and_skips(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    class _FakeBatch(UserDict[str, Any]):
        pass

    class _TruncTokenizer:
        eos_token_id = 999

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return f"USER:{messages[-1]['content']}\nASSISTANT:"

        def __call__(self, text: str, return_tensors: str = "pt") -> _FakeBatch:
            return _FakeBatch({"input_ids": [[1, 2, 3]]})

        def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
            # Stopped mid-JSON right before running out of tokens (missing '{' restored too)
            return '  "title": "Pipo Halfway", "hook": "Look up'

    class _TruncModel:
        def generate(self, **kwargs: Any) -> list[list[int]]:
            limit = int(kwargs["max_new_tokens"])
            # 3 prompt tokens + `limit` non-EOS generated tokens
            return [[1, 2, 3] + [42] * limit]

    provider = LocalHF4BitLLMProvider(
        config_dir=test_config.config_dir,
        model=_TruncModel(),
        tokenizer=_TruncTokenizer(),
        max_new_tokens=8,
    )
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="t_trunc",
        title="Truncated Test",
        theme="Truncation handling",
        format_id="fun_fact",
    )
    with pytest.raises(ScriptTruncatedError, match="truncated"):
        provider.generate_script(
            topic=topic,
            format_cfg=fmt,
            bible=test_config.character_bible,
            audience=test_config.settings.audience,
        )
    assert provider.last_generation_truncated is True

    failure_dir = tmp_path / "failures"
    with pytest.raises(ScriptRejectedError) as rej_exc:
        generate_validated_script(
            topic=topic,
            config=test_config,
            llm_provider=provider,
            failure_dir=failure_dir,
        )
    assert rej_exc.value.reason_category == "truncated"
    assert any("[truncated]" in r for r in rej_exc.value.reasons)
    prompt_file = failure_dir / "_prompt.txt"
    assert prompt_file.exists()
    assert len(prompt_file.read_text(encoding="utf-8")) <= 200
    saved_attempt1 = (failure_dir / "t_trunc_attempt1.txt").read_text(encoding="utf-8")
    assert saved_attempt1.startswith('{"title": "Pipo Halfway"')
    assert "You are writing" not in saved_attempt1
