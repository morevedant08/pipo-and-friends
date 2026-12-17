"""Voice synthesis service delegating to configured TTSProvider with always-on guard."""

from __future__ import annotations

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
    result = tts_provider.synthesize_script(
        script=script,
        bible=config.character_bible,
        output_dir=output_dir,
    )
    validate_voice_result(result, script)
    return result
