"""Script generation with validation, variety guard, safety checks, and retries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.base import LLMProvider
from app.safety.checker import check_script_safety, extract_reason_category
from app.schemas.pipeline import (
    SafetyCheckResult,
    ScriptDraft,
    ScriptValidationResult,
    TopicCandidate,
)
from app.scripts.validator import validate_script_draft
from app.scripts.variety import StoredScriptRef, build_variety_notes

logger = get_logger(__name__)


class ScriptRejectedError(RuntimeError):
    """Raised when a topic fails script generation/validation/safety after max attempts."""

    def __init__(
        self,
        topic: TopicCandidate,
        attempts: int,
        reasons: list[str],
        primary_reason: str,
        reason_category: str,
    ) -> None:
        self.topic = topic
        self.attempts = attempts
        self.reasons = reasons
        self.primary_reason = primary_reason
        self.reason_category = reason_category
        super().__init__(
            f"Topic '{topic.topic_key}' rejected after {attempts} attempt(s): {primary_reason}"
        )


@dataclass(frozen=True)
class ScriptGenerationOutcome:
    """Validated and safety-checked script output along with retry metadata."""

    draft: ScriptDraft
    prompt_used: str
    attempt_number: int
    validation: ScriptValidationResult
    safety: SafetyCheckResult
    attempt_errors: list[str]


def validate_basic_script_invariants(draft: ScriptDraft, config: ConfigBundle) -> list[str]:
    """Verify core structural, cast, and length bounds (backward-compatible helper)."""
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


def _format_retry_feedback(errors: Sequence[str], attempt: int) -> str:
    bullet_list = "\n".join(f"- {err}" for err in errors)
    return (
        f"Attempt {attempt} was rejected. Fix ALL of the following issues and return valid JSON:\n"
        f"{bullet_list}"
    )


def generate_validated_script(
    topic: TopicCandidate,
    config: ConfigBundle,
    llm_provider: LLMProvider,
    recent_scripts: Sequence[StoredScriptRef] = (),
    run_safety: bool = True,
) -> ScriptGenerationOutcome:
    """Generate, validate, variety-check, and safety-check a script with up to max retries."""
    format_cfg = config.formats.get_format(topic.format_id)
    max_attempts = max(1, config.settings.safety.max_script_retries)

    variety_notes = build_variety_notes(
        recent_scripts=recent_scripts,
        hook_diversity_max_count=config.settings.safety.hook_diversity_max_count,
        hook_diversity_window=config.settings.safety.hook_diversity_window,
    )
    merged_meta = dict(topic.metadata or {})
    if variety_notes:
        existing_notes = list(merged_meta.get("variety_notes", []))
        merged_meta["variety_notes"] = [*existing_notes, *variety_notes]
    topic_for_prompt = topic.model_copy(update={"metadata": merged_meta})

    feedback: str | None = None
    attempt_errors: list[str] = []
    last_errors: list[str] = []

    for attempt in range(1, max_attempts + 1):
        try:
            draft, prompt_used = llm_provider.generate_script(
                topic=topic_for_prompt,
                format_cfg=format_cfg,
                bible=config.character_bible,
                audience=config.settings.audience,
                language=topic.language,
                feedback=feedback,
            )
        except (ValueError, ValidationError) as exc:
            err = f"[invalid_json] {exc}"
            logger.warning(
                "Script generation parse failure (topic=%s, attempt=%d/%d): %s",
                topic.topic_key,
                attempt,
                max_attempts,
                err,
            )
            attempt_errors.append(err)
            last_errors = [err]
            feedback = _format_retry_feedback(last_errors, attempt)
            continue

        validation = validate_script_draft(
            draft=draft,
            topic=topic,
            config=config,
            recent_scripts=recent_scripts,
        )
        if not validation.passed:
            logger.warning(
                "Script validation failed (topic=%s, attempt=%d/%d): %s",
                topic.topic_key,
                attempt,
                max_attempts,
                validation.hard_errors,
            )
            attempt_errors.extend(validation.hard_errors)
            last_errors = list(validation.hard_errors)
            feedback = _format_retry_feedback(last_errors, attempt)
            continue

        if run_safety:
            safety = check_script_safety(
                script=draft,
                config=config,
                llm_provider=llm_provider,
                extra_review_flags=validation.review_flags,
            )
            if not safety.passed:
                logger.warning(
                    "Script safety rejected (topic=%s, attempt=%d/%d): %s",
                    topic.topic_key,
                    attempt,
                    max_attempts,
                    safety.reasons,
                )
                attempt_errors.extend(safety.reasons)
                last_errors = list(safety.reasons)
                feedback = _format_retry_feedback(last_errors, attempt)
                continue
        else:
            safety = SafetyCheckResult(
                stage="script",
                passed=True,
                flagged_for_review=bool(validation.review_flags),
                reasons=list(validation.review_flags),
            )

        logger.info(
            "Script validated on attempt %d/%d: '%s' (%d words, sim=%.2f, flagged=%s)",
            attempt,
            max_attempts,
            draft.title,
            draft.spoken_word_count,
            validation.max_similarity,
            safety.flagged_for_review,
        )
        return ScriptGenerationOutcome(
            draft=draft,
            prompt_used=prompt_used,
            attempt_number=attempt,
            validation=validation,
            safety=safety,
            attempt_errors=attempt_errors,
        )

    primary = last_errors[0] if last_errors else "[rejected] Script failed after max attempts."
    raise ScriptRejectedError(
        topic=topic,
        attempts=max_attempts,
        reasons=attempt_errors or [primary],
        primary_reason=primary,
        reason_category=extract_reason_category(primary),
    )


def generate_script_draft(
    topic: TopicCandidate,
    config: ConfigBundle,
    llm_provider: LLMProvider,
) -> tuple[ScriptDraft, str]:
    """Generate a single script draft and verify Phase 1/2 invariants."""
    outcome = generate_validated_script(
        topic=topic,
        config=config,
        llm_provider=llm_provider,
        recent_scripts=(),
        run_safety=True,
    )
    return outcome.draft, outcome.prompt_used
