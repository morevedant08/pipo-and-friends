"""Kokoro-82M TTS provider with per-line synthesis and token/proportional word timings."""

from __future__ import annotations

import os
import re
import shutil
import struct
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.providers.base import TTSProvider
from app.schemas.config import CharacterBible, CharacterProfile, LanguagesCatalog
from app.schemas.pipeline import (
    SceneAudioTiming,
    ScriptDraft,
    VoiceSynthesisResult,
    WordTiming,
)

logger = get_logger(__name__)

DEFAULT_KOKORO_SAMPLE_RATE = 24000
_DEFAULT_LANG_CODES = {"en": "a", "hi": "h", "es": "e", "pt": "p"}


def _to_pcm16_samples(raw_audio: Any) -> list[int]:
    """Convert numpy/tensor/sequence float audio in [-1, 1] or int16 into int16 PCM list."""
    if raw_audio is None:
        return []
    if hasattr(raw_audio, "detach"):
        raw_audio = raw_audio.detach()
    if hasattr(raw_audio, "cpu"):
        raw_audio = raw_audio.cpu()
    if hasattr(raw_audio, "tolist"):
        values = raw_audio.tolist()
    else:
        values = list(raw_audio)

    if not values:
        return []
    # Handle 2D shape like (1, N)
    if isinstance(values[0], (list, tuple)):
        flat: list[Any] = []
        for sub in values:
            flat.extend(sub)
        values = flat

    pcm: list[int] = []
    for sample in values:
        if isinstance(sample, int) and not isinstance(sample, bool):
            pcm.append(max(-32767, min(32767, sample)))
        else:
            fval = float(sample)
            if abs(fval) > 1.5:
                pcm.append(int(max(-32767, min(32767, round(fval)))))
            else:
                pcm.append(int(max(-32767, min(32767, round(fval * 32767.0)))))
    return pcm


def _write_pcm16_wav(path: Path, samples: list[int], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        packed = struct.pack(f"<{len(samples)}h", *samples) if samples else b""
        wf.writeframes(packed)


def distribute_words_proportionally(
    words: list[str],
    line_start_sec: float,
    line_duration_sec: float,
    scene_number: int,
    speaker_id: str,
) -> list[WordTiming]:
    """Fallback alignment: distribute words across real line duration by character length."""
    if not words:
        return []
    safe_dur = max(line_duration_sec, 0.05 * len(words))
    weights = [max(len(re.sub(r"[^\w]", "", word)), 1) + 1 for word in words]
    total_weight = float(sum(weights))

    timings: list[WordTiming] = []
    cursor = line_start_sec
    for word, weight in zip(words, weights, strict=False):
        span = safe_dur * (weight / total_weight)
        end_sec = cursor + span
        timings.append(
            WordTiming(
                word=word,
                start_sec=round(cursor, 3),
                end_sec=round(max(end_sec, cursor + 0.01), 3),
                scene_number=scene_number,
                speaker_id=speaker_id,
            )
        )
        cursor = end_sec
    return timings


def _extract_chunk_audio_and_tokens(item: Any) -> tuple[Any, list[Any]]:
    """Support Kokoro Result objects (.audio, .tokens) and (gs, ps, audio) tuples."""
    if hasattr(item, "audio"):
        tokens = list(getattr(item, "tokens", None) or [])
        return item.audio, tokens
    if isinstance(item, tuple) and len(item) >= 3:
        return item[2], []
    if isinstance(item, dict) and "audio" in item:
        return item["audio"], list(item.get("tokens") or [])
    return item, []


def _align_kokoro_tokens_to_words(
    words: list[str],
    tokens: list[Any],
    line_start_sec: float,
    line_duration_sec: float,
    scene_number: int,
    speaker_id: str,
) -> list[WordTiming] | None:
    """Map Kokoro token timestamps (start_ts, end_ts) to words if complete/valid."""
    if not words or not tokens:
        return None

    timed_tokens: list[tuple[str, float, float]] = []
    for tok in tokens:
        start_ts = getattr(tok, "start_ts", None)
        end_ts = getattr(tok, "end_ts", None)
        text = str(getattr(tok, "text", "") or "").strip()
        if start_ts is None or end_ts is None or not text:
            continue
        if float(end_ts) < float(start_ts):
            continue
        timed_tokens.append((text, float(start_ts), float(end_ts)))

    if not timed_tokens:
        return None

    # Merge subword/punctuation tokens into word slots matching whitespace word count
    word_timings: list[WordTiming] = []
    if len(timed_tokens) >= len(words):
        tok_idx = 0
        for w_idx, word in enumerate(words):
            remaining_words = len(words) - w_idx
            remaining_toks = len(timed_tokens) - tok_idx
            take = 1
            if remaining_words == 1:
                take = remaining_toks
            else:
                norm_target = re.sub(r"[^\w]", "", word.lower())
                acc = re.sub(r"[^\w]", "", timed_tokens[tok_idx][0].lower())
                while (
                    norm_target
                    and len(acc) < len(norm_target)
                    and (len(timed_tokens) - (tok_idx + take)) >= remaining_words
                ):
                    acc += re.sub(r"[^\w]", "", timed_tokens[tok_idx + take][0].lower())
                    take += 1
            group = timed_tokens[tok_idx : tok_idx + take]
            tok_idx += take
            rel_start = max(0.0, min(line_duration_sec, group[0][1]))
            rel_end = max(rel_start + 0.02, min(line_duration_sec + 0.05, group[-1][2]))
            word_timings.append(
                WordTiming(
                    word=word,
                    start_sec=round(line_start_sec + rel_start, 3),
                    end_sec=round(line_start_sec + rel_end, 3),
                    scene_number=scene_number,
                    speaker_id=speaker_id,
                )
            )
        return word_timings

    return None


class KokoroTTSProvider(TTSProvider):
    """Kokoro-82M open-weights TTS provider with lazy [kaggle] dependency loading."""

    def __init__(
        self,
        model_id: str = "hexgrad/Kokoro-82M",
        models_dir: Path | None = None,
        languages: LanguagesCatalog | None = None,
        pipeline_factory: Callable[[str], Any] | None = None,
        sample_rate: int = DEFAULT_KOKORO_SAMPLE_RATE,
        require_espeak: bool = True,
    ) -> None:
        self._model_id = model_id
        self._models_dir = models_dir
        self._languages = languages
        self._pipeline_factory = pipeline_factory
        self._sample_rate = sample_rate
        self._require_espeak = require_espeak
        self._pipelines: dict[str, Any] = {}

    @property
    def provider_name(self) -> str:
        return "kokoro"

    def resolve_lang_code(self, language: str) -> str:
        if self._languages is not None and language in self._languages.languages:
            return self._languages.languages[language].kokoro_lang_code
        return _DEFAULT_LANG_CODES.get(language, "a")

    def resolve_voice_id(self, char: CharacterProfile, language: str) -> str:
        if self._languages is not None and language in self._languages.languages:
            lang_voice = self._languages.languages[language].kokoro_voices.get(char.id, "").strip()
            if lang_voice:
                return lang_voice
        if char.voice_style.kokoro_voice.strip():
            return char.voice_style.kokoro_voice.strip()
        return "af_heart"

    def resolve_speed(self, char: CharacterProfile) -> float:
        if char.voice_style.kokoro_speed is not None:
            return float(char.voice_style.kokoro_speed)
        raw = float(char.voice_style.speaking_rate_wpm) / 135.0
        return round(max(0.75, min(1.35, raw)), 2)

    def _resolve_repo_or_local_dir(self) -> str:
        base_dir = self._models_dir
        if base_dir is None:
            env_dir = os.environ.get("KIDSTUBE_MODELS_DIR", "").strip()
            if env_dir:
                base_dir = Path(env_dir)
        if base_dir is not None:
            local_dir = base_dir / "tts_kokoro"
            if local_dir.is_dir() and any(local_dir.iterdir()):
                return str(local_dir)
        return self._model_id

    def _get_pipeline(self, lang_code: str) -> Any:
        if lang_code in self._pipelines:
            return self._pipelines[lang_code]

        if self._pipeline_factory is not None:
            pipe = self._pipeline_factory(lang_code)
            self._pipelines[lang_code] = pipe
            return pipe

        if self._require_espeak and not shutil.which("espeak-ng"):
            raise RuntimeError(
                "System binary 'espeak-ng' was not found on PATH (required by Kokoro TTS). "
                "Install it with `apt-get install -y espeak-ng` on Kaggle/Linux or "
                "`brew install espeak-ng` on macOS."
            )

        try:
            import numpy  # noqa: F401
            import soundfile  # noqa: F401
            from kokoro import KPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Missing optional [kaggle] / Kokoro dependencies required for 'kokoro' TTS "
                "(kokoro, misaki, soundfile, numpy, torch). Install: pip install -e '.[kaggle]' "
                "and pip install --ignore-requires-python 'kokoro>=0.9.4' 'misaki[en]>=0.9.4' "
                "soundfile"
            ) from exc

        repo_id = self._resolve_repo_or_local_dir()
        logger.info(
            "Loading KokoroTTSProvider pipeline (lang_code=%s, repo=%s)", lang_code, repo_id
        )
        try:
            pipe = KPipeline(lang_code=lang_code, repo_id=repo_id)
        except TypeError:
            pipe = KPipeline(lang_code=lang_code)
        self._pipelines[lang_code] = pipe
        return pipe

    def _synthesize_line(
        self,
        pipeline: Any,
        text: str,
        voice_id: str,
        speed: float,
    ) -> tuple[list[int], list[Any]]:
        """Run Kokoro pipeline on one dialogue line and collect audio + optional tokens."""
        results = pipeline(text, voice=voice_id, speed=speed)
        line_samples: list[int] = []
        collected_tokens: list[Any] = []
        chunk_offset_sec = 0.0

        for item in results:
            raw_audio, chunk_tokens = _extract_chunk_audio_and_tokens(item)
            chunk_pcm = _to_pcm16_samples(raw_audio)
            if chunk_tokens:
                for tok in chunk_tokens:
                    if hasattr(tok, "start_ts") and tok.start_ts is not None:
                        tok_start = float(tok.start_ts) + chunk_offset_sec
                        tok_end = (
                            float(tok.end_ts) + chunk_offset_sec
                            if getattr(tok, "end_ts", None) is not None
                            else tok_start + 0.1
                        )
                        collected_tokens.append(
                            type(
                                "_OffsetTok",
                                (),
                                {
                                    "text": getattr(tok, "text", ""),
                                    "start_ts": tok_start,
                                    "end_ts": tok_end,
                                },
                            )()
                        )
                    else:
                        collected_tokens.append(tok)
            line_samples.extend(chunk_pcm)
            chunk_offset_sec += len(chunk_pcm) / float(self._sample_rate)

        return line_samples, collected_tokens

    def synthesize_script(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        output_dir: Path,
    ) -> VoiceSynthesisResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        lang_code = self.resolve_lang_code(script.language)
        pipeline = self._get_pipeline(lang_code)

        # Ordered segments: Scene 0 (hook) + Scenes 1..N
        segments: list[tuple[int, str, str]] = []
        hook_speaker_id = script.scenes[0].speaker_id if script.scenes else bible.characters[0].id
        segments.append((0, hook_speaker_id, script.hook))
        for scene in script.scenes:
            segments.append((scene.scene_number, scene.speaker_id, scene.line))

        combined_samples: list[int] = []
        word_timings: list[WordTiming] = []
        scene_timings: list[SceneAudioTiming] = []
        cursor_sec = 0.0
        last_word_end = 0.0

        for seg_idx, (scene_number, speaker_id, text) in enumerate(segments):
            char = bible.get_character(speaker_id)
            voice_id = self.resolve_voice_id(char, script.language)
            speed = self.resolve_speed(char)

            seg_start = cursor_sec
            line_samples, tokens = self._synthesize_line(
                pipeline=pipeline,
                text=text.strip(),
                voice_id=voice_id,
                speed=speed,
            )
            line_duration = len(line_samples) / float(self._sample_rate)
            words = [w for w in text.strip().split() if w]

            aligned = _align_kokoro_tokens_to_words(
                words=words,
                tokens=tokens,
                line_start_sec=seg_start,
                line_duration_sec=line_duration,
                scene_number=scene_number,
                speaker_id=speaker_id,
            )
            if aligned is None:
                aligned = distribute_words_proportionally(
                    words=words,
                    line_start_sec=seg_start,
                    line_duration_sec=line_duration,
                    scene_number=scene_number,
                    speaker_id=speaker_id,
                )

            # Enforce non-decreasing word timestamps across segments
            for wt in aligned:
                start = max(wt.start_sec, last_word_end)
                end = max(wt.end_sec, start + 0.01)
                last_word_end = end
                word_timings.append(
                    WordTiming(
                        word=wt.word,
                        start_sec=round(start, 3),
                        end_sec=round(end, 3),
                        scene_number=wt.scene_number,
                        speaker_id=wt.speaker_id,
                    )
                )

            pause_sec = 0.45 if seg_idx < len(segments) - 1 else 0.80
            pause_samples = [0] * int(round(pause_sec * self._sample_rate))
            seg_samples = [*line_samples, *pause_samples]
            seg_path = audio_dir / f"scene_{scene_number:02d}_{speaker_id}.wav"
            _write_pcm16_wav(seg_path, seg_samples, self._sample_rate)

            combined_samples.extend(seg_samples)
            cursor_sec = len(combined_samples) / float(self._sample_rate)

            scene_timings.append(
                SceneAudioTiming(
                    scene_number=scene_number,
                    speaker_id=speaker_id,
                    audio_path=str(seg_path),
                    start_sec=round(seg_start, 3),
                    end_sec=round(cursor_sec, 3),
                )
            )

        min_voice_sec = 30.5
        if cursor_sec < min_voice_sec:
            pad_count = int(round((min_voice_sec - cursor_sec) * self._sample_rate))
            combined_samples.extend([0] * pad_count)
            cursor_sec = len(combined_samples) / float(self._sample_rate)
            if scene_timings:
                scene_timings[-1].end_sec = round(cursor_sec, 3)

        combined_path = audio_dir / "combined_voice.wav"
        _write_pcm16_wav(combined_path, combined_samples, self._sample_rate)
        total_duration = round(len(combined_samples) / float(self._sample_rate), 3)

        logger.info(
            "KokoroTTSProvider synthesized %d words across %d segments (%.2fs total, lang=%s)",
            len(word_timings),
            len(scene_timings),
            total_duration,
            lang_code,
        )
        return VoiceSynthesisResult(
            combined_audio_path=str(combined_path),
            duration_sec=total_duration,
            word_timings=word_timings,
            scene_timings=scene_timings,
            provider_name=self.provider_name,
            language=script.language,
        )
