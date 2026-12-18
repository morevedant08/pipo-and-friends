"""Mock TTS provider synthesizing character-distinct WAV audio and exact word timings."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from app.core.logging import get_logger
from app.providers.base import TTSProvider
from app.render.audio_metrics import compute_pcm16_stats
from app.schemas.config import CharacterBible
from app.schemas.pipeline import (
    SceneAudioTiming,
    ScriptDraft,
    VoiceLineMetric,
    VoiceSynthesisResult,
    WordTiming,
)

logger = get_logger(__name__)

SAMPLE_RATE = 22050


def _write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        packed = struct.pack(f"<{len(samples)}h", *samples)
        wf.writeframes(packed)


def _synthesize_word_samples(
    word: str,
    base_pitch_hz: float,
    duration_sec: float,
    word_index: int,
) -> list[int]:
    """Generate a gentle harmonic storybook tone shaped like a spoken syllable."""
    num_samples = max(int(SAMPLE_RATE * duration_sec), 1)
    # Alternate pitch slightly across words for playful speech-like melody
    inflection = 1.0 + 0.08 * math.sin(word_index * 1.3)
    if word.endswith("?"):
        inflection *= 1.12
    elif word.endswith("!"):
        inflection *= 1.08

    freq = base_pitch_hz * inflection
    fade_len = min(int(SAMPLE_RATE * 0.02), num_samples // 4)
    amplitude = 9500.0
    output: list[int] = []

    for i in range(num_samples):
        t = i / SAMPLE_RATE
        # Smooth attack/decay envelope to avoid clicks
        env = 1.0
        if fade_len > 0:
            if i < fade_len:
                env = i / fade_len
            elif i > num_samples - fade_len:
                env = (num_samples - i) / fade_len

        # Warm fundamental + gentle 2nd harmonic
        val = 0.78 * math.sin(2.0 * math.pi * freq * t) + 0.22 * math.sin(
            2.0 * math.pi * (freq * 1.5) * t
        )
        sample = int(max(-32767, min(32767, amplitude * env * val)))
        output.append(sample)

    return output


def _silence_samples(duration_sec: float) -> list[int]:
    return [0] * max(int(SAMPLE_RATE * duration_sec), 0)


class MockTTSProvider(TTSProvider):
    """Zero-cost local TTS synthesizing distinct character voices and word timings."""

    @property
    def provider_name(self) -> str:
        return "mock_tts"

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

        # Build ordered segments: Scene 0 (hook) + Scenes 1..N
        segments: list[tuple[int, str, str]] = []
        hook_speaker_id = script.scenes[0].speaker_id if script.scenes else bible.characters[0].id
        segments.append((0, hook_speaker_id, script.hook))
        for scene in script.scenes:
            segments.append((scene.scene_number, scene.speaker_id, scene.line))

        combined_samples: list[int] = _silence_samples(initial_silence_sec)
        word_timings: list[WordTiming] = []
        scene_timings: list[SceneAudioTiming] = []
        line_metrics: list[VoiceLineMetric] = []
        voice_ids_used: dict[str, str] = {}
        voice_speeds_used: dict[str, float] = {}
        cursor_sec = len(combined_samples) / SAMPLE_RATE
        word_counter = 0

        for seg_idx, (scene_number, speaker_id, text) in enumerate(segments):
            char = bible.get_character(speaker_id)
            pitch_hz = float(char.voice_style.pitch_hz)
            speed_mult = max(0.70, min(1.30, float(voice_speed_multiplier)))
            effective_wpm = max(80.0, float(char.voice_style.speaking_rate_wpm) * speed_mult)
            sec_per_word = 60.0 / effective_wpm
            voice_ids_used.setdefault(speaker_id, f"mock_sine_{int(pitch_hz)}hz")
            base_spd = char.voice_style.kokoro_speed or (
                char.voice_style.speaking_rate_wpm / 135.0
            )
            voice_speeds_used.setdefault(speaker_id, round(base_spd * speed_mult, 2))

            seg_start = cursor_sec
            speech_samples: list[int] = []
            seg_samples: list[int] = []

            words = [w for w in text.strip().split() if w]
            for word in words:
                voiced_sec = max(0.20, sec_per_word * 0.80)
                gap_sec = max(0.05, sec_per_word * 0.20)
                w_samples = _synthesize_word_samples(word, pitch_hz, voiced_sec, word_counter)
                g_samples = _silence_samples(gap_sec)

                word_start = cursor_sec
                word_end = word_start + voiced_sec
                word_timings.append(
                    WordTiming(
                        word=word,
                        start_sec=round(word_start, 3),
                        end_sec=round(word_end, 3),
                        scene_number=scene_number,
                        speaker_id=speaker_id,
                    )
                )

                speech_samples.extend(w_samples)
                seg_samples.extend(w_samples)
                seg_samples.extend(g_samples)
                cursor_sec += (len(w_samples) + len(g_samples)) / SAMPLE_RATE
                word_counter += 1

            line_stats = compute_pcm16_stats(speech_samples, SAMPLE_RATE)
            line_metrics.append(
                VoiceLineMetric(
                    scene_number=scene_number,
                    speaker_id=speaker_id,
                    voice_id="mock_sine",
                    word_count=len(words),
                    duration_sec=round(line_stats.duration_sec, 3),
                    peak=round(line_stats.peak, 4),
                    rms=round(line_stats.rms, 5),
                    peak_db=line_stats.peak_db,
                    rms_db=line_stats.rms_db,
                    sample_rate=SAMPLE_RATE,
                )
            )

            # 150-250ms natural pause when speakers switch; brisk breath on same speaker
            if seg_idx < len(segments) - 1:
                next_speaker_id = segments[seg_idx + 1][1]
                pause_sec = (
                    inter_speaker_pause_sec
                    if next_speaker_id != speaker_id
                    else same_speaker_pause_sec
                )
            else:
                pause_sec = final_pause_sec
            pause_samples = _silence_samples(pause_sec)
            seg_samples.extend(pause_samples)
            cursor_sec += len(pause_samples) / SAMPLE_RATE

            seg_path = audio_dir / f"scene_{scene_number:02d}_{speaker_id}.wav"
            _write_wav(seg_path, seg_samples)
            combined_samples.extend(seg_samples)

            scene_timings.append(
                SceneAudioTiming(
                    scene_number=scene_number,
                    speaker_id=speaker_id,
                    audio_path=str(seg_path),
                    start_sec=round(seg_start, 3),
                    end_sec=round(cursor_sec, 3),
                )
            )

        # Guarantee Shorts 30-45s minimum floor gently if a short custom test script runs
        if cursor_sec < min_voice_sec:
            pad_samples = _silence_samples(min_voice_sec - cursor_sec)
            combined_samples.extend(pad_samples)
            cursor_sec += len(pad_samples) / SAMPLE_RATE
            if scene_timings:
                scene_timings[-1].end_sec = round(cursor_sec, 3)

        combined_path = audio_dir / "combined_voice.wav"
        _write_wav(combined_path, combined_samples)
        total_duration = round(len(combined_samples) / SAMPLE_RATE, 3)

        logger.info(
            "MockTTSProvider synthesized %d words across %d segments (%.2fs total)",
            len(word_timings),
            len(scene_timings),
            total_duration,
        )
        return VoiceSynthesisResult(
            combined_audio_path=str(combined_path),
            duration_sec=total_duration,
            word_timings=word_timings,
            scene_timings=scene_timings,
            provider_name=self.provider_name,
            language=script.language,
            sample_rate=SAMPLE_RATE,
            line_metrics=line_metrics,
            voice_ids_used=voice_ids_used,
            voice_speeds_used=voice_speeds_used,
        )
