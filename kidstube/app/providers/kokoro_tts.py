"""Kokoro-82M TTS provider with per-line synthesis, local/HF loading, and audio guards."""

from __future__ import annotations

import math
import os
import re
import shutil
import struct
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.providers.base import TTSProvider
from app.render.audio_metrics import (
    AudioStats,
    AudioValidationError,
    compute_pcm16_stats,
)
from app.schemas.config import CharacterBible, CharacterProfile, LanguagesCatalog
from app.schemas.pipeline import (
    SceneAudioTiming,
    ScriptDraft,
    VoiceLineMetric,
    VoiceSynthesisResult,
    WordTiming,
)

logger = get_logger(__name__)

DEFAULT_KOKORO_SAMPLE_RATE = 24000
MIN_VOICE_PEAK = 0.02
MIN_VOICE_RMS = 0.003
MIN_SEC_PER_WORD = 0.09
_DEFAULT_LANG_CODES = {"en": "a", "hi": "h", "es": "e", "pt": "p"}
_EXPECTED_LOCAL_WEIGHTS = ("kokoro-v1_0.pth", "kokoro-v1_1-zh.pth")

EMOTION_PROSODY: dict[str, tuple[float, float, float]] = {
    # (speed_multiplier, pitch_semitones, energy_gain)
    "surprised": (1.08, 1.4, 1.10),
    "happy": (1.05, 0.8, 1.05),
    "naughty_grin": (1.04, 0.6, 1.04),
    "walking": (1.03, 0.4, 1.02),
    "talking": (1.00, 0.0, 1.00),
    "sad": (0.88, -1.3, 0.93),
}


def shape_text_for_emotion(text: str, emotion: str) -> str:
    """Nudge trailing punctuation so Kokoro matches emotion without altering word counts."""
    stripped = text.strip()
    if not stripped:
        return stripped
    if emotion == "surprised" and stripped.endswith("."):
        return stripped[:-1] + "!"
    if emotion == "sad" and stripped.endswith(".") and not stripped.endswith("..."):
        return stripped[:-1] + "..."
    return stripped


def shift_pcm16_pitch(
    samples: list[int],
    semitones: float,
    *,
    sample_rate: int = 24000,
    gain_scale: float = 1.0,
) -> list[int]:
    """Shift pitch by `semitones` with Hann WSOLA phase-aligned grains, keeping duration."""
    if not samples or (abs(semitones) < 0.05 and abs(gain_scale - 1.0) < 0.01):
        return samples
    if abs(semitones) < 0.05:
        return [max(-32767, min(32767, int(round(s * gain_scale)))) for s in samples]

    ratio = 2.0 ** (semitones / 12.0)
    n_total = len(samples)
    win = max(256, int(round(0.022 * sample_rate)))
    if win % 2 == 1:
        win += 1
    hop = max(64, win // 2)
    search_rad = max(24, int(round(0.003 * sample_rate)))
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / float(win - 1))) for i in range(win)]

    out = [0.0] * n_total
    norm = [0.0] * n_total
    half = win // 2

    def _read_resampled(center_src: float, grain_out: list[float]) -> None:
        for k in range(win):
            src_pos = center_src + (k - half) * ratio
            if 0.0 <= src_pos < n_total - 1:
                i0 = int(src_pos)
                frac = src_pos - i0
                grain_out[k] = samples[i0] * (1.0 - frac) + samples[i0 + 1] * frac
            elif 0.0 <= src_pos < n_total:
                grain_out[k] = float(samples[n_total - 1])
            else:
                grain_out[k] = 0.0

    grain = [0.0] * win
    pos = 0
    while pos < n_total:
        target_center = float(pos + half)
        best_center = target_center
        if pos > 0 and norm[min(n_total - 1, pos + hop // 2)] > 1e-6:
            best_corr = -1e18
            ov_len = min(hop, n_total - pos)
            for delta in range(-search_rad, search_rad + 1, 16):
                c_pos = target_center + delta
                corr = 0.0
                for j in range(0, ov_len, 12):
                    src_p = c_pos + (j - half) * ratio
                    if 0 <= int(src_p) < n_total:
                        corr += out[pos + j] * samples[int(src_p)]
                if corr > best_corr:
                    best_corr = corr
                    best_center = c_pos
        _read_resampled(best_center, grain)
        for k in range(win):
            dst = pos + k
            if dst >= n_total:
                break
            w = hann[k]
            out[dst] += grain[k] * w
            norm[dst] += w * w
        pos += hop

    pcm_out: list[int] = []
    for idx in range(n_total):
        val = out[idx] / norm[idx] if norm[idx] > 1e-6 else float(samples[idx])
        pcm_out.append(max(-32767, min(32767, int(round(val * gain_scale)))))
    return pcm_out


def _flatten_values(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        if raw and isinstance(raw[0], (list, tuple)):
            flat: list[Any] = []
            for sub in raw:
                flat.extend(_flatten_values(sub))
            return flat
        return raw
    if isinstance(raw, tuple):
        return _flatten_values(list(raw))
    return list(raw)


def _float_to_pcm16_list(values: list[Any]) -> list[int]:
    pcm: list[int] = []
    clipped_count = 0
    for sample in values:
        fval = float(sample)
        if not math.isfinite(fval):
            fval = 0.0
        elif fval > 1.0 or fval < -1.0:
            clipped_count += 1
            fval = max(-1.0, min(1.0, fval))
        pcm.append(int(max(-32767, min(32767, round(fval * 32767.0)))))
    if clipped_count > 0:
        logger.warning(
            "Clipped %d normalized float audio sample(s) exceeding [-1.0, 1.0].",
            clipped_count,
        )
    return pcm


def _to_pcm16_samples(raw_audio: Any) -> list[int]:
    """Convert GPU/CPU tensor, numpy array, or Python sequence to int16 PCM samples cleanly."""
    if raw_audio is None:
        return []
    if hasattr(raw_audio, "detach"):
        raw_audio = raw_audio.detach()
    if hasattr(raw_audio, "cpu"):
        raw_audio = raw_audio.cpu()

    dtype_attr = getattr(raw_audio, "dtype", None)
    dtype_str = str(dtype_attr).lower() if dtype_attr is not None else ""
    is_int_dtype = bool(dtype_attr is not None and "int" in dtype_str and "float" not in dtype_str)
    is_float_dtype = bool(dtype_attr is not None and "float" in dtype_str)

    if is_float_dtype and hasattr(raw_audio, "float"):
        raw_audio = raw_audio.float()

    if hasattr(raw_audio, "tolist"):
        values = _flatten_values(raw_audio.tolist())
    else:
        values = _flatten_values(list(raw_audio))

    if not values:
        return []

    if is_int_dtype or (
        not is_float_dtype
        and all(isinstance(v, int) and not isinstance(v, bool) for v in values)
    ):
        return [int(max(-32767, min(32767, int(v)))) for v in values]

    return _float_to_pcm16_list(values)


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


def validate_kokoro_local_dir(local_dir: Path) -> tuple[Path, Path]:
    """Verify local `tts_kokoro` folder has config.json, weights (.pth), and voices/*.pt."""
    if not local_dir.is_dir():
        raise RuntimeError(
            f"Kokoro local directory '{local_dir}' is missing or not a directory."
        )
    config_path = local_dir / "config.json"
    if not config_path.is_file():
        raise RuntimeError(
            f"Kokoro local directory '{local_dir}' is missing 'config.json'. "
            "Re-download 'hexgrad/Kokoro-82M' or remove the incomplete folder."
        )

    weights_path: Path | None = None
    for candidate_name in _EXPECTED_LOCAL_WEIGHTS:
        cand = local_dir / candidate_name
        if cand.is_file():
            weights_path = cand
            break
    if weights_path is None:
        pth_files = sorted(p for p in local_dir.glob("*.pth") if p.is_file())
        if pth_files:
            weights_path = pth_files[0]
    if weights_path is None:
        raise RuntimeError(
            f"Kokoro local directory '{local_dir}' is missing model weights "
            "('kokoro-v1_0.pth' or '*.pth')."
        )

    voices_dir = local_dir / "voices"
    if not voices_dir.is_dir() or not any(voices_dir.glob("*.pt")):
        raise RuntimeError(
            f"Kokoro local directory '{local_dir}' is missing voice embeddings in '{voices_dir}' "
            "(expected 'voices/*.pt')."
        )
    return config_path, weights_path


def _check_line_voice_guard(
    stats: AudioStats,
    *,
    word_count: int,
    scene_number: int,
    speaker_id: str,
) -> None:
    if stats.num_samples == 0 or stats.duration_sec <= 0.0:
        raise AudioValidationError(
            "silent_voice",
            f"Scene {scene_number} ({speaker_id}) produced 0 audio samples.",
        )
    if stats.peak < MIN_VOICE_PEAK:
        raise AudioValidationError(
            "silent_voice",
            f"Scene {scene_number} ({speaker_id}) peak={stats.peak:.4f} < {MIN_VOICE_PEAK:.2f} "
            "(speech is silent).",
        )
    if stats.rms < MIN_VOICE_RMS:
        raise AudioValidationError(
            "silent_voice",
            f"Scene {scene_number} ({speaker_id}) rms={stats.rms:.5f} < {MIN_VOICE_RMS:.3f} "
            "(speech energy is near-zero).",
        )
    if word_count > 0:
        min_dur = max(0.15, MIN_SEC_PER_WORD * word_count)
        if stats.duration_sec < min_dur:
            raise AudioValidationError(
                "silent_voice",
                f"Scene {scene_number} ({speaker_id}) duration={stats.duration_sec:.2f}s is "
                f"implausibly short for {word_count} words (need >= {min_dur:.2f}s).",
            )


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
        self._active_local_dir: Path | None = None
        self.last_model_load_sec: float | None = None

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

    def resolve_speed(self, char: CharacterProfile, multiplier: float = 1.0) -> float:
        if char.voice_style.kokoro_speed is not None:
            base = float(char.voice_style.kokoro_speed)
        else:
            base = float(char.voice_style.speaking_rate_wpm) / 135.0
        return round(max(0.70, min(1.35, base * multiplier)), 2)

    def _resolve_local_kokoro_dir(self) -> Path | None:
        base_dir = self._models_dir
        if base_dir is None:
            env_dir = os.environ.get("KIDSTUBE_MODELS_DIR", "").strip()
            if env_dir:
                base_dir = Path(env_dir)
        if base_dir is None:
            return None
        local_dir = base_dir / "tts_kokoro"
        if not local_dir.exists():
            return None
        validate_kokoro_local_dir(local_dir)
        return local_dir

    def _resolve_repo_or_local_dir(self) -> str:
        """Backward-compatible source label for logging/diagnostics."""
        local_dir = self._resolve_local_kokoro_dir()
        return str(local_dir) if local_dir is not None else self._model_id

    def _resolve_voice_arg(self, voice_id: str, local_dir: Path | None) -> str:
        if local_dir is None or self._pipeline_factory is not None:
            return voice_id
        voices_dir = local_dir / "voices"
        resolved_parts: list[str] = []
        for raw_part in voice_id.split(","):
            part = raw_part.strip()
            if not part:
                continue
            voice_pt = Path(part) if part.endswith(".pt") else (voices_dir / f"{part}.pt")
            if not voice_pt.is_file():
                available = sorted(p.stem for p in voices_dir.glob("*.pt"))[:12]
                raise RuntimeError(
                    f"Kokoro voice file not found at '{voice_pt}' for voice '{part}'. "
                    f"Available voices in '{voices_dir}': {available}"
                )
            resolved_parts.append(str(voice_pt))
        if not resolved_parts:
            raise RuntimeError(f"Empty Kokoro voice identifier: {voice_id!r}")
        return ",".join(resolved_parts)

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
            import kokoro as kokoro_pkg
            import numpy  # noqa: F401
            import soundfile  # noqa: F401
            from kokoro import KPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Missing optional [kaggle] / Kokoro dependencies required for 'kokoro' TTS "
                "(kokoro, misaki, soundfile, numpy, torch). Install: pip install -e '.[kaggle]' "
                "and pip install --no-deps --ignore-requires-python 'kokoro>=0.9.4' 'misaki>=0.9.4'"
            ) from exc

        local_dir = self._resolve_local_kokoro_dir()
        self._active_local_dir = local_dir
        t_load0 = time.perf_counter()
        if local_dir is not None:
            config_path, weights_path = validate_kokoro_local_dir(local_dir)
            kmodel_cls = getattr(kokoro_pkg, "KModel", None)
            if kmodel_cls is None:
                raise RuntimeError(
                    "Kokoro local weights require `kokoro.KModel(config=..., model=...)`, "
                    "which was not exported by the installed `kokoro` package."
                )
            logger.info(
                "Loading local KokoroTTSProvider from '%s' (config=%s, model=%s, lang_code=%s)",
                local_dir,
                config_path.name,
                weights_path.name,
                lang_code,
            )
            try:
                kmodel = kmodel_cls(
                    repo_id=self._model_id,
                    config=str(config_path),
                    model=str(weights_path),
                )
            except TypeError:
                kmodel = kmodel_cls(config=str(config_path), model=str(weights_path))
            try:
                import torch

                device = "cuda" if hasattr(torch, "cuda") and torch.cuda.is_available() else "cpu"
                if hasattr(kmodel, "to"):
                    kmodel = kmodel.to(device)
                if hasattr(kmodel, "eval"):
                    kmodel = kmodel.eval()
            except ImportError:
                pass
            pipe = KPipeline(lang_code=lang_code, repo_id=self._model_id, model=kmodel)
        else:
            logger.info(
                "Loading KokoroTTSProvider from Hugging Face repo (lang_code=%s, repo_id=%s)",
                lang_code,
                self._model_id,
            )
            try:
                pipe = KPipeline(lang_code=lang_code, repo_id=self._model_id)
            except TypeError:
                pipe = KPipeline(lang_code=lang_code)

        self.last_model_load_sec = round(time.perf_counter() - t_load0, 3)
        logger.info("Loaded KokoroTTSProvider model in %.2fs", self.last_model_load_sec)
        self._pipelines[lang_code] = pipe
        return pipe

    def _synthesize_line(
        self,
        pipeline: Any,
        text: str,
        voice_id: str,
        speed: float,
    ) -> tuple[list[int], list[Any], int]:
        """Run Kokoro pipeline on one dialogue line and concatenate all yielded chunks."""
        voice_arg = self._resolve_voice_arg(voice_id, self._active_local_dir)
        results = pipeline(text, voice=voice_arg, speed=speed)
        line_samples: list[int] = []
        collected_tokens: list[Any] = []
        chunk_offset_sec = 0.0
        chunk_count = 0

        for item in results:
            chunk_count += 1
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

        return line_samples, collected_tokens, chunk_count

    def synthesize_script(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        output_dir: Path,
        *,
        initial_silence_sec: float = 0.15,
        inter_speaker_pause_sec: float = 0.20,
        same_speaker_pause_sec: float = 0.10,
        final_pause_sec: float = 0.25,
        voice_speed_multiplier: float = 1.0,
        min_voice_sec: float = 30.5,
    ) -> VoiceSynthesisResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        lang_code = self.resolve_lang_code(script.language)
        pipeline = self._get_pipeline(lang_code)

        # Ordered segments: Scene 0 (hook) + Scenes 1..N with emotion prosody
        segments: list[tuple[int, str, str, str]] = []
        hook_speaker_id = script.scenes[0].speaker_id if script.scenes else bible.characters[0].id
        hook_emotion = script.scenes[0].emotion if script.scenes else "surprised"
        segments.append((0, hook_speaker_id, script.hook, hook_emotion))
        for scene in script.scenes:
            segments.append((scene.scene_number, scene.speaker_id, scene.line, scene.emotion))

        initial_samples = [0] * max(int(round(initial_silence_sec * self._sample_rate)), 0)
        combined_samples: list[int] = [*initial_samples]
        unpadded_speech_samples: list[int] = []
        word_timings: list[WordTiming] = []
        scene_timings: list[SceneAudioTiming] = []
        line_metrics: list[VoiceLineMetric] = []
        voice_ids_used: dict[str, str] = {}
        voice_speeds_used: dict[str, float] = {}
        cursor_sec = len(combined_samples) / float(self._sample_rate)
        last_word_end = cursor_sec
        total_words = 0

        for seg_idx, (scene_number, speaker_id, text, seg_emotion) in enumerate(segments):
            char = bible.get_character(speaker_id)
            voice_id = self.resolve_voice_id(char, script.language)
            sp_mult, pitch_st, gain_mult = EMOTION_PROSODY.get(seg_emotion, (1.0, 0.0, 1.0))
            base_spd = self.resolve_speed(char, multiplier=voice_speed_multiplier)
            speed = round(max(0.72, min(1.30, base_spd * sp_mult)), 3)
            voice_ids_used.setdefault(speaker_id, voice_id)
            voice_speeds_used.setdefault(speaker_id, speed)

            seg_start = cursor_sec
            shaped_text = shape_text_for_emotion(text, seg_emotion)
            line_samples, tokens, chunk_count = self._synthesize_line(
                pipeline=pipeline,
                text=shaped_text,
                voice_id=voice_id,
                speed=speed,
            )
            if abs(pitch_st) >= 0.05 or abs(gain_mult - 1.0) >= 0.01:
                line_samples = shift_pcm16_pitch(
                    line_samples,
                    pitch_st,
                    sample_rate=self._sample_rate,
                    gain_scale=gain_mult,
                )
            words = [w for w in text.strip().split() if w]
            total_words += len(words)

            line_stats = compute_pcm16_stats(line_samples, self._sample_rate)
            line_metric = VoiceLineMetric(
                scene_number=scene_number,
                speaker_id=speaker_id,
                voice_id=voice_id,
                word_count=len(words),
                duration_sec=round(line_stats.duration_sec, 3),
                peak=round(line_stats.peak, 4),
                rms=round(line_stats.rms, 5),
                peak_db=line_stats.peak_db,
                rms_db=line_stats.rms_db,
                sample_rate=self._sample_rate,
            )
            line_metrics.append(line_metric)
            logger.info(
                "Kokoro line scene=%d speaker=%s voice=%s chunks=%d dur=%.2fs peak=%.4f "
                "rms=%.4f (%d words)",
                scene_number,
                speaker_id,
                voice_id,
                chunk_count,
                line_stats.duration_sec,
                line_stats.peak,
                line_stats.rms,
                len(words),
            )
            _check_line_voice_guard(
                line_stats,
                word_count=len(words),
                scene_number=scene_number,
                speaker_id=speaker_id,
            )

            line_duration = len(line_samples) / float(self._sample_rate)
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

            unpadded_speech_samples.extend(line_samples)
            if seg_idx < len(segments) - 1:
                next_speaker_id = segments[seg_idx + 1][1]
                pause_sec = (
                    inter_speaker_pause_sec
                    if next_speaker_id != speaker_id
                    else same_speaker_pause_sec
                )
            else:
                pause_sec = final_pause_sec
            pause_samples = [0] * max(int(round(pause_sec * self._sample_rate)), 0)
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

        # Verify total unpadded speech BEFORE zero-padding to min_voice_sec
        speech_stats = compute_pcm16_stats(unpadded_speech_samples, self._sample_rate)
        min_total_speech = max(0.8, MIN_SEC_PER_WORD * max(total_words, 1))
        if (
            speech_stats.peak < MIN_VOICE_PEAK
            or speech_stats.rms < MIN_VOICE_RMS
            or speech_stats.duration_sec < min_total_speech
        ):
            raise AudioValidationError(
                "silent_voice",
                f"Combined unpadded speech failed guard (dur={speech_stats.duration_sec:.2f}s, "
                f"need >= {min_total_speech:.2f}s, peak={speech_stats.peak:.4f}, "
                f"rms={speech_stats.rms:.5f}).",
            )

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
            "KokoroTTSProvider synthesized %d words across %d segments "
            "(speech=%.2fs, padded=%.2fs, peak=%.3f, rms=%.4f, sr=%d, lang=%s)",
            len(word_timings),
            len(scene_timings),
            speech_stats.duration_sec,
            total_duration,
            speech_stats.peak,
            speech_stats.rms,
            self._sample_rate,
            lang_code,
        )
        return VoiceSynthesisResult(
            combined_audio_path=str(combined_path),
            duration_sec=total_duration,
            word_timings=word_timings,
            scene_timings=scene_timings,
            provider_name=self.provider_name,
            language=script.language,
            sample_rate=self._sample_rate,
            line_metrics=line_metrics,
            voice_ids_used=voice_ids_used,
            voice_speeds_used=voice_speeds_used,
        )


def run_kokoro_character_voice_check(
    *,
    bible: CharacterBible,
    languages: LanguagesCatalog,
    out_dir: Path,
    language: str = "en",
    provider: KokoroTTSProvider | None = None,
    model_id: str = "hexgrad/Kokoro-82M",
) -> dict[str, Any]:
    """Synthesize one test sentence per character voice and write WAVs + peak/RMS report."""
    import json

    active = provider or KokoroTTSProvider(model_id=model_id, languages=languages)
    out_dir.mkdir(parents=True, exist_ok=True)
    lang_code = active.resolve_lang_code(language)
    pipeline = active._get_pipeline(lang_code)

    results: list[dict[str, Any]] = []
    for char in bible.characters:
        voice_id = active.resolve_voice_id(char, language)
        speed = active.resolve_speed(char)
        sample_text = (
            f"Hello! I am {char.name}, checking my bright storybook voice for Pipo and Friends."
        )
        samples, _tokens, chunk_count = active._synthesize_line(
            pipeline=pipeline,
            text=sample_text,
            voice_id=voice_id,
            speed=speed,
        )
        stats = compute_pcm16_stats(samples, active._sample_rate)
        words = sample_text.split()
        _check_line_voice_guard(
            stats,
            word_count=len(words),
            scene_number=0,
            speaker_id=char.id,
        )
        wav_path = out_dir / f"{char.id}_{voice_id}.wav"
        _write_pcm16_wav(wav_path, samples, active._sample_rate)
        entry = {
            "character_id": char.id,
            "character_name": char.name,
            "voice_id": voice_id,
            "lang_code": lang_code,
            "speed": speed,
            "chunks": chunk_count,
            "sample_rate": active._sample_rate,
            "duration_sec": round(stats.duration_sec, 3),
            "peak": round(stats.peak, 4),
            "rms": round(stats.rms, 5),
            "peak_db": stats.peak_db,
            "rms_db": stats.rms_db,
            "wav_path": str(wav_path),
        }
        logger.info(
            "Voice check %s (%s): dur=%.2fs peak=%.4f (%.1f dB) rms=%.4f (%.1f dB) -> %s",
            char.id,
            voice_id,
            stats.duration_sec,
            stats.peak,
            stats.peak_db,
            stats.rms,
            stats.rms_db,
            wav_path,
        )
        results.append(entry)

    report = {
        "provider": active.provider_name,
        "language": language,
        "lang_code": lang_code,
        "sample_rate": active._sample_rate,
        "voice_count": len(results),
        "all_audible": all(
            r["peak"] >= MIN_VOICE_PEAK and r["rms"] >= MIN_VOICE_RMS for r in results
        ),
        "voices": results,
    }
    report_path = out_dir / "voice_check_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


_VOICE_LAB_SAMPLE_LINES: dict[str, str] = {
    "pipo": "Watch out! Can tiny puddles bounce sunshine back up to us?",
    "luna": "Fun fact time! Stars always shine steady high above Earth.",
    "bobo": "Oopsie! My fuzzy sunhat landed inside the pancake batter!",
    "grumpo": "Mine! Wait till our shared rainbow blocks reach the clouds!",
    "trixy": "Wasn't me... okay, it was me sniffing blueberry muffins!",
    "professor_hoot": "Hoo-hoo! Can you guess which night owl wears glasses?",
}


def run_voice_lab(
    *,
    bible: CharacterBible,
    languages: LanguagesCatalog,
    out_dir: Path,
    language: str = "en",
    provider: KokoroTTSProvider | None = None,
    model_id: str = "hexgrad/Kokoro-82M",
    use_mock: bool | None = None,
    voice_speed_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Render 1 sample sentence per character per voice option (`voice-lab`) for Mac listening."""
    import html
    import json
    import math

    out_dir.mkdir(parents=True, exist_ok=True)
    active_kokoro: KokoroTTSProvider | None = provider
    mode = "kokoro"

    if use_mock is True:
        mode = "mock"
    else:
        if active_kokoro is None:
            active_kokoro = KokoroTTSProvider(model_id=model_id, languages=languages)
        if use_mock is None:
            try:
                lang_code = active_kokoro.resolve_lang_code(language)
                active_kokoro._get_pipeline(lang_code)
            except Exception as exc:
                logger.info("Kokoro unavailable locally (%s); using mock voice-lab synth.", exc)
                mode = "mock"

    entries: list[dict[str, Any]] = []
    if mode == "kokoro" and active_kokoro is not None:
        lang_code = active_kokoro.resolve_lang_code(language)
        pipeline = active_kokoro._get_pipeline(lang_code)
        sr = active_kokoro._sample_rate
        for char in bible.characters:
            default_vid = active_kokoro.resolve_voice_id(char, language)
            candidates = list(
                dict.fromkeys([default_vid, *char.voice_style.kokoro_voice_options])
            )
            speed = active_kokoro.resolve_speed(char, multiplier=voice_speed_multiplier)
            sample_text = _VOICE_LAB_SAMPLE_LINES.get(
                char.id,
                f"Hello! I am {char.name}, speaking with {char.catchphrase}",
            )
            char_dir = out_dir / char.id
            char_dir.mkdir(parents=True, exist_ok=True)
            for opt_idx, vid in enumerate(candidates, start=1):
                samples, _tok, chunks = active_kokoro._synthesize_line(
                    pipeline=pipeline, text=sample_text, voice_id=vid, speed=speed
                )
                stats = compute_pcm16_stats(samples, sr)
                suffix = "_default" if vid == default_vid else ""
                wav_path = char_dir / f"{char.id}__opt{opt_idx}_{vid}{suffix}.wav"
                _write_pcm16_wav(wav_path, samples, sr)
                entries.append(
                    {
                        "character_id": char.id,
                        "character_name": char.name,
                        "option_index": opt_idx,
                        "voice_id": vid,
                        "is_default": vid == default_vid,
                        "tone": char.voice_style.tone,
                        "speed": speed,
                        "chunks": chunks,
                        "sample_text": sample_text,
                        "duration_sec": round(stats.duration_sec, 3),
                        "peak": round(stats.peak, 4),
                        "rms": round(stats.rms, 5),
                        "wav_path": str(wav_path),
                        "rel_wav_path": str(wav_path.relative_to(out_dir)),
                    }
                )
    else:
        sr = 24000
        for char in bible.characters:
            default_vid = (
                languages.languages[language].kokoro_voices.get(char.id, "")
                if language in languages.languages
                else ""
            ) or char.voice_style.kokoro_voice
            candidates = list(
                dict.fromkeys([default_vid, *char.voice_style.kokoro_voice_options])
            )
            speed = round(
                (char.voice_style.kokoro_speed or 0.92) * voice_speed_multiplier, 2
            )
            sample_text = _VOICE_LAB_SAMPLE_LINES.get(
                char.id,
                f"Hello! I am {char.name}, speaking with {char.catchphrase}",
            )
            words = sample_text.split()
            char_dir = out_dir / char.id
            char_dir.mkdir(parents=True, exist_ok=True)
            for opt_idx, vid in enumerate(candidates, start=1):
                pitch_shift = (opt_idx - 1) * (18.0 if opt_idx % 2 == 1 else -15.0)
                freq = max(130.0, float(char.voice_style.pitch_hz) + pitch_shift)
                samples = []
                for w_idx, word in enumerate(words):
                    dur = max(0.18, min(0.45, len(word) * 0.045 / max(speed, 0.6)))
                    n_s = int(dur * sr)
                    for i in range(n_s):
                        u = i / max(n_s - 1, 1)
                        env = math.sin(math.pi * u) ** 0.7
                        tone = 0.68 * math.sin(2.0 * math.pi * (freq + w_idx * 4.0) * (i / sr))
                        tone += 0.22 * math.sin(4.0 * math.pi * freq * (i / sr))
                        samples.append(max(-32767, min(32767, int(0.32 * env * tone * 32767))))
                    samples.extend([0] * int(0.06 * sr))
                stats = compute_pcm16_stats(samples, sr)
                suffix = "_default" if vid == default_vid else ""
                wav_path = char_dir / f"{char.id}__opt{opt_idx}_{vid}{suffix}.wav"
                _write_pcm16_wav(wav_path, samples, sr)
                entries.append(
                    {
                        "character_id": char.id,
                        "character_name": char.name,
                        "option_index": opt_idx,
                        "voice_id": vid,
                        "is_default": vid == default_vid,
                        "tone": char.voice_style.tone,
                        "speed": speed,
                        "chunks": 1,
                        "sample_text": sample_text,
                        "duration_sec": round(stats.duration_sec, 3),
                        "peak": round(stats.peak, 4),
                        "rms": round(stats.rms, 5),
                        "wav_path": str(wav_path),
                        "rel_wav_path": str(wav_path.relative_to(out_dir)),
                    }
                )

    html_cards = []
    for item in entries:
        badge = " <strong>[DEFAULT]</strong>" if item["is_default"] else ""
        rel_wav = html.escape(str(item["rel_wav_path"]))
        sample_txt = html.escape(str(item["sample_text"]))
        html_cards.append(
            "<div style='border:1px solid #ddd;border-radius:10px;padding:12px;margin:10px 0;'>"
            f"<div><strong>{html.escape(str(item['character_name']))}</strong> "
            f"<code>{html.escape(str(item['voice_id']))}</code>{badge} "
            f"(opt {item['option_index']}, speed={item['speed']}, "
            f"dur={item['duration_sec']}s)</div>"
            f"<div style='color:#555;margin:4px 0;'>{sample_txt}</div>"
            f"<audio controls preload='none' src='{rel_wav}'></audio>"
            "</div>"
        )
    html_path = out_dir / "index.html"
    body_style = "font-family:system-ui;max-width:820px;margin:24px auto;"
    html_path.write_text(
        f"<!doctype html><html><body style='{body_style}'>"
        f"<h1>Pipo &amp; Friends Voice Lab ({html.escape(mode)})</h1>"
        + "\n".join(html_cards)
        + "</body></html>",
        encoding="utf-8",
    )

    report = {
        "provider": mode,
        "language": language,
        "sample_rate": sr,
        "total_samples": len(entries),
        "characters": len(bible.characters),
        "html_index": str(html_path),
        "entries": entries,
    }
    report_path = out_dir / "voice_lab_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
