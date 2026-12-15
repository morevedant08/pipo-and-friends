"""Unit tests for KokoroTTSProvider with fake KPipeline objects (no downloads/GPU)."""

from __future__ import annotations

import builtins
import shutil
import sys
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from app.core.config import ConfigBundle
from app.providers.factory import build_providers
from app.providers.kokoro_tts import KokoroTTSProvider
from app.providers.mock_llm import MockLLMProvider
from app.schemas.pipeline import TopicCandidate


@dataclass
class _FakeToken:
    text: str
    start_ts: float
    end_ts: float


@dataclass
class _FakeChunk:
    audio: list[float]
    tokens: list[_FakeToken] | None = None


def _sample_script(test_config: ConfigBundle):
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="kokoro_test",
        title="Why Do Stars Twinkle?",
        theme="Air bends starlight",
        format_id="fun_fact",
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    return draft


def test_factory_registers_kokoro_without_eager_import(test_config: ConfigBundle) -> None:
    cfg = replace(
        test_config,
        env=test_config.env.model_copy(update={"tts_provider": "kokoro"}),
    )
    registry = build_providers(cfg)
    assert isinstance(registry.tts, KokoroTTSProvider)
    assert "kokoro" not in sys.modules


def test_kokoro_missing_espeak_or_kaggle_extra_errors_clearly(
    test_config: ConfigBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = _sample_script(test_config)
    provider = KokoroTTSProvider(languages=test_config.languages)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="espeak-ng"):
        provider.synthesize_script(draft, test_config.character_bible, tmp_path)

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/espeak-ng")
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"kokoro", "soundfile", "numpy"}:
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match=r"\.\[kaggle\]"):
        provider.synthesize_script(draft, test_config.character_bible, tmp_path)


def test_kokoro_synthesizes_each_line_separately_with_token_timings(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    draft = _sample_script(test_config)
    calls: list[tuple[str, str, float, str]] = []
    sample_rate = 24000

    def fake_factory(lang_code: str):
        def _pipe(text: str, voice: str, speed: float):
            calls.append((lang_code, voice, speed, text))
            words = text.split()
            dur_per_word = 0.45
            total_samples = int(len(words) * dur_per_word * sample_rate)
            tokens = [
                _FakeToken(
                    text=w,
                    start_ts=round(i * dur_per_word, 3),
                    end_ts=round((i + 1) * dur_per_word - 0.05, 3),
                )
                for i, w in enumerate(words)
            ]
            audio = [0.25 if (i % 12 < 6) else -0.25 for i in range(total_samples)]
            yield _FakeChunk(audio=audio, tokens=tokens)

        return _pipe

    provider = KokoroTTSProvider(
        languages=test_config.languages,
        pipeline_factory=fake_factory,
        sample_rate=sample_rate,
    )
    res = provider.synthesize_script(draft, test_config.character_bible, tmp_path)

    assert res.provider_name == "kokoro"
    assert len(calls) == 1 + len(draft.scenes)
    assert calls[0][0] == "a"  # English lang_code from languages.yaml
    # Check distinct voice IDs & speeds mapped from languages.yaml / character_bible.yaml
    voices_used = {c[1] for c in calls}
    assert len(voices_used) >= 2
    speeds_used = {c[2] for c in calls}
    assert any(s != 1.0 for s in speeds_used)

    wav_path = Path(res.combined_audio_path)
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == sample_rate
        assert wf.getnchannels() == 1

    assert len(res.word_timings) == draft.spoken_word_count
    for prev, curr in zip(res.word_timings, res.word_timings[1:], strict=False):
        assert curr.start_sec >= prev.start_sec


def test_kokoro_proportional_character_length_timing_fallback(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    draft = _sample_script(test_config)
    short_vs_long = draft.scenes[0].model_copy(
        update={"line": "Hi extraordinarily"}
    )
    custom_draft = draft.model_copy(
        update={
            "hook": "Look up!",
            "scenes": [short_vs_long, *draft.scenes[1:]],
        }
    )
    sample_rate = 24000

    def fake_tuple_pipeline(_lang_code: str):
        def _pipe(text: str, voice: str, speed: float):
            # Yield classic 3-tuple (gs, ps, audio) with NO token timestamps
            num_samples = int(2.0 * sample_rate)
            audio = [0.15 for _ in range(num_samples)]
            yield (text, "phonemes", audio)

        return _pipe

    provider = KokoroTTSProvider(
        languages=test_config.languages,
        pipeline_factory=fake_tuple_pipeline,
        sample_rate=sample_rate,
    )
    res = provider.synthesize_script(custom_draft, test_config.character_bible, tmp_path)

    assert len(res.word_timings) == custom_draft.spoken_word_count
    scene1_words = [w for w in res.word_timings if w.scene_number == 1]
    assert len(scene1_words) == 2
    short_dur = scene1_words[0].end_sec - scene1_words[0].start_sec
    long_dur = scene1_words[1].end_sec - scene1_words[1].start_sec
    # Longer word must receive proportionally larger duration from real line audio length
    assert long_dur > short_dur * 2.0
    assert res.duration_sec >= 30.0
