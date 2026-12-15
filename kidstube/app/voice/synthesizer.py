"""Voice synthesis service delegating to configured TTSProvider."""

from __future__ import annotations

from pathlib import Path

from app.core.config import ConfigBundle
from app.providers.base import TTSProvider
from app.schemas.pipeline import ScriptDraft, VoiceSynthesisResult


def synthesize_voice_track(
    script: ScriptDraft,
    config: ConfigBundle,
    tts_provider: TTSProvider,
    output_dir: Path,
) -> VoiceSynthesisResult:
    """Synthesize character narration audio and word timings."""
    return tts_provider.synthesize_script(
        script=script,
        bible=config.character_bible,
        output_dir=output_dir,
    )
