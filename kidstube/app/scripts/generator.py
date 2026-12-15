"""Script generation entrypoint wrapping LLMProvider and Phase 1 invariants."""

from __future__ import annotations

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.base import LLMProvider
from app.schemas.pipeline import ScriptDraft, TopicCandidate

logger = get_logger(__name__)


def validate_basic_script_invariants(draft: ScriptDraft, config: ConfigBundle) -> list[str]:
    """Verify core Phase 1 structural, cast, and length bounds."""
    errors: list[str] = []
    allowed_ids = config.character_bible.character_ids()
    for scene in draft.scenes:
        if scene.speaker_id not in allowed_ids:
            errors.append(f"Unknown speaker '{scene.speaker_id}' in scene {scene.scene_number}.")

    word_count = draft.spoken_word_count
    min_words = config.settings.audience.min_spoken_words
    max_words = config.settings.audience.max_spoken_words
    if not (min_words <= word_count <= max_words):
        errors.append(
            f"Spoken word count {word_count} outside configured range [{min_words}, {max_words}]."
        )

    min_dur = config.settings.render.min_duration_sec
    max_dur = config.settings.render.max_duration_sec
    if not (min_dur <= draft.estimated_duration_sec <= max_dur):
        errors.append(
            f"Estimated duration {draft.estimated_duration_sec}s outside [{min_dur}, {max_dur}]s."
        )
    return errors


def generate_script_draft(
    topic: TopicCandidate,
    config: ConfigBundle,
    llm_provider: LLMProvider,
) -> tuple[ScriptDraft, str]:
    """Generate a script draft for the topic and verify Phase 1 invariants."""
    format_cfg = config.formats.get_format(topic.format_id)
    draft, prompt_used = llm_provider.generate_script(
        topic=topic,
        format_cfg=format_cfg,
        bible=config.character_bible,
        audience=config.settings.audience,
        language=topic.language,
    )
    errors = validate_basic_script_invariants(draft, config)
    if errors:
        raise ValueError("Generated script failed basic invariants: " + "; ".join(errors))

    logger.info(
        "Script validated for Phase 1: '%s' (%d words, characters=%s)",
        draft.title,
        draft.spoken_word_count,
        draft.characters_used,
    )
    return draft, prompt_used
