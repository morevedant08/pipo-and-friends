"""Voice synthesis service delegating to configured TTSProvider with always-on guard."""

from __future__ import annotations

import inspect
from pathlib import Path

from app.core.config import ConfigBundle
from app.providers.base import TTSProvider
from app.render.audio_metrics import AudioValidationError, measure_wav_stats
from app.schemas.pipeline import ScriptDraft, VoiceSynthesisResult

_MIN_VOICE_PEAK = 0.02
_MIN_VOICE_RMS = 0.003
_MIN_SEC_PER_WORD = 0.09


def validate_voice_result(result: VoiceSynthesisResult, script: ScriptDraft) -> None:
    """Enforce [silent_voice] guard on per-line and combined WAV metrics."""
    for metric in result.line_metrics:
        if metric.peak < _MIN_VOICE_PEAK:
            raise AudioValidationError(
                "silent_voice",
                f"Scene {metric.scene_number} ({metric.speaker_id}) peak={metric.peak:.4f} < "
                f"{_MIN_VOICE_PEAK:.2f} (speech is silent).",
            )
        if metric.rms < _MIN_VOICE_RMS:
            raise AudioValidationError(
                "silent_voice",
                f"Scene {metric.scene_number} ({metric.speaker_id}) rms={metric.rms:.5f} < "
                f"{_MIN_VOICE_RMS:.3f} (speech energy is near-zero).",
            )
        if metric.word_count > 0:
            min_dur = max(0.15, _MIN_SEC_PER_WORD * metric.word_count)
            if metric.duration_sec < min_dur:
                raise AudioValidationError(
                    "silent_voice",
                    f"Scene {metric.scene_number} ({metric.speaker_id}) "
                    f"duration={metric.duration_sec:.2f}s is implausibly short for "
                    f"{metric.word_count} words (need >= {min_dur:.2f}s).",
                )

    combined_path = Path(result.combined_audio_path)
    if not combined_path.exists():
        raise AudioValidationError(
            "silent_voice",
            f"Combined voice WAV does not exist at '{combined_path}'.",
        )
    combined_stats = measure_wav_stats(combined_path)
    if combined_stats.peak < _MIN_VOICE_PEAK or combined_stats.rms < (_MIN_VOICE_RMS / 2.0):
        raise AudioValidationError(
            "silent_voice",
            f"Combined voice WAV '{combined_path}' failed energy check "
            f"(peak={combined_stats.peak:.4f}, rms={combined_stats.rms:.5f}).",
        )
    if not result.line_metrics:
        min_total_dur = max(0.8, _MIN_SEC_PER_WORD * max(script.spoken_word_count, 1))
        if result.duration_sec < min_total_dur:
            raise AudioValidationError(
                "silent_voice",
                f"Combined voice duration {result.duration_sec:.2f}s is implausibly short.",
            )


def synthesize_voice_track(
    script: ScriptDraft,
    config: ConfigBundle,
    tts_provider: TTSProvider,
    output_dir: Path,
) -> VoiceSynthesisResult:
    """Synthesize character narration audio, validate loudness/duration, and return timings."""
    ren = config.settings.render
    sig_params = inspect.signature(tts_provider.synthesize_script).parameters
    extra_kwargs: dict[str, float] = {}
    if "initial_silence_sec" in sig_params:
        extra_kwargs["initial_silence_sec"] = ren.initial_silence_sec
    if "inter_speaker_pause_sec" in sig_params:
        extra_kwargs["inter_speaker_pause_sec"] = ren.inter_speaker_pause_sec
    if "same_speaker_pause_sec" in sig_params:
        extra_kwargs["same_speaker_pause_sec"] = ren.same_speaker_pause_sec
    if "final_pause_sec" in sig_params:
        extra_kwargs["final_pause_sec"] = ren.final_pause_sec
    if "voice_speed_multiplier" in sig_params:
        extra_kwargs["voice_speed_multiplier"] = ren.voice_speed_multiplier
    if "min_voice_sec" in sig_params:
        extra_kwargs["min_voice_sec"] = max(
            30.2, float(ren.min_duration_sec) - float(ren.outro_card_sec) + 0.3
        )
    result = tts_provider.synthesize_script(
        script=script,
        bible=config.character_bible,
        output_dir=output_dir,
        **extra_kwargs,
    )
    validate_voice_result(result, script)
    return result
