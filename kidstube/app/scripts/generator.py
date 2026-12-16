"""Script generation with validation, variety guard, safety checks, and retries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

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
from app.scripts.parser import (
    ScriptParseError,
    ScriptTruncatedError,
    assign_render_defaults,
    parse_script_draft_json,
    redact_secrets,
    strip_echoed_prompt,
)
from app.scripts.prompts import build_script_prompt
from app.scripts.validator import validate_script_draft
from app.scripts.variety import StoredScriptRef, build_variety_notes

logger = get_logger(__name__)

_FAILURE_MAX_CHARS = 4000
_FAILURE_PREVIEW_CHARS = 300


def _sanitize_topic_slug(topic_key: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in topic_key).strip("_")
    return (cleaned or "topic")[:80]


def _save_failure_artifact(
    failure_dir: Path | None,
    topic_key: str,
    attempt: int,
    stage: str,
    raw_text: str,
    reason: str,
    prompt_text: str | None = None,
) -> tuple[dict[str, str] | None, str]:
    completion_only, prompt_detected = strip_echoed_prompt(raw_text)
    effective_raw = completion_only if prompt_detected else raw_text
    sanitized = redact_secrets(effective_raw)[:_FAILURE_MAX_CHARS]
    preview = sanitized[:_FAILURE_PREVIEW_CHARS]
    if failure_dir is None:
        return None, preview

    failure_dir.mkdir(parents=True, exist_ok=True)
    prompt_path_str = ""
    if prompt_text and prompt_text.strip():
        prompt_file = failure_dir / "_prompt.txt"
        if not prompt_file.exists():
            prompt_file.write_text(redact_secrets(prompt_text)[:200], encoding="utf-8")
        prompt_path_str = str(prompt_file)

    file_path = failure_dir / f"{_sanitize_topic_slug(topic_key)}_attempt{attempt}.txt"
    file_path.write_text(sanitized, encoding="utf-8")
    artifact = {
        "attempt": str(attempt),
        "stage": stage,
        "path": str(file_path),
        "preview": preview,
        "reason": redact_secrets(reason),
    }
    if prompt_path_str:
        artifact["prompt_path"] = prompt_path_str
    return artifact, preview


class ScriptRejectedError(RuntimeError):
    """Raised when a topic fails script generation/validation/safety after max attempts."""

    def __init__(
        self,
        topic: TopicCandidate,
        attempts: int,
        reasons: list[str],
        primary_reason: str,
        reason_category: str,
        failure_artifacts: Sequence[dict[str, str]] = (),
    ) -> None:
        self.topic = topic
        self.attempts = attempts
        self.reasons = reasons
        self.primary_reason = primary_reason
        self.reason_category = reason_category
        self.failure_artifacts = list(failure_artifacts)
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
    failure_artifacts: list[dict[str, str]] = field(default_factory=list)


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


def _format_retry_feedback(
    errors: Sequence[str],
    attempt: int,
    config: ConfigBundle | None = None,
) -> str:
    from app.scripts.parser import ALLOWED_HOOK_TYPES, get_allowed_emotions, get_allowed_locations

    bullet_list = "\n".join(f"- {err}" for err in errors)
    lines = [
        f"Attempt {attempt} was rejected. Fix ALL of the following issues and return valid JSON:",
        bullet_list,
    ]
    if config is not None:
        speakers = ", ".join(sorted(config.character_bible.character_ids()))
        emotions = ", ".join(get_allowed_emotions(config.assets))
        locations = ", ".join(get_allowed_locations(config.assets))
        hooks = ", ".join(ALLOWED_HOOK_TYPES)
        lines.extend(
            [
                "",
                "Allowed fixed-list field values (exact IDs):",
                f"- speaker: {speakers}",
                f"- emotion: {emotions}",
                f"- location: {locations}",
                f"- hook_type: {hooks}",
                "Do NOT include render-only fields "
                "(motion_effect, scale, position, flip, transition).",
            ]
        )
    return "\n".join(lines)


def generate_validated_script(
    topic: TopicCandidate,
    config: ConfigBundle,
    llm_provider: LLMProvider,
    recent_scripts: Sequence[StoredScriptRef] = (),
    run_safety: bool = True,
    failure_dir: Path | None = None,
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
    failure_artifacts: list[dict[str, str]] = []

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
            is_truncated = isinstance(exc, ScriptTruncatedError) or bool(
                getattr(exc, "truncated", False)
                or getattr(llm_provider, "last_generation_truncated", False)
            )
            tag = "truncated" if is_truncated else "invalid_json"
            err = f"[{tag}] {redact_secrets(str(exc))}"
            raw_output: str | None = (
                exc.raw_text
                if isinstance(exc, ScriptParseError) and exc.raw_text is not None
                else getattr(llm_provider, "last_raw_output", None)
            )
            if raw_output is None:
                raw_output = str(exc)

            prompt_for_file: str | None = getattr(llm_provider, "last_prompt_used", None)
            if (
                prompt_for_file is None
                and failure_dir is not None
                and not (failure_dir / "_prompt.txt").exists()
            ):
                prompt_for_file = build_script_prompt(
                    topic=topic_for_prompt,
                    format_cfg=format_cfg,
                    bible=config.character_bible,
                    audience=config.settings.audience,
                    language=topic.language,
                    feedback=feedback,
                    config_dir=config.config_dir,
                )

            artifact, preview = _save_failure_artifact(
                failure_dir=failure_dir,
                topic_key=topic.topic_key,
                attempt=attempt,
                stage=tag,
                raw_text=raw_output,
                reason=err,
                prompt_text=prompt_for_file,
            )
            if artifact is not None:
                failure_artifacts.append(artifact)
            logger.warning(
                "Script generation parse failure (topic=%s, attempt=%d/%d, artifact=%s): "
                "%s | preview=%r",
                topic.topic_key,
                attempt,
                max_attempts,
                artifact["path"] if artifact else "none",
                err,
                preview,
            )
            attempt_errors.append(err)
            retry_items = (
                [
                    e if e.startswith("[") else f"[{tag}] {redact_secrets(e)}"
                    for e in exc.errors
                ]
                if isinstance(exc, ScriptParseError) and exc.errors
                else [err]
            )
            last_errors = [err]
            feedback = _format_retry_feedback(retry_items, attempt, config=config)
            continue

        validation = validate_script_draft(
            draft=draft,
            topic=topic,
            config=config,
            recent_scripts=recent_scripts,
        )
        if not validation.passed:
            last_raw = getattr(llm_provider, "last_raw_output", None)
            raw_output = last_raw if last_raw is not None else draft.model_dump_json(indent=2)
            primary_val_err = (
                validation.hard_errors[0] if validation.hard_errors else "validation_failed"
            )
            artifact, preview = _save_failure_artifact(
                failure_dir=failure_dir,
                topic_key=topic.topic_key,
                attempt=attempt,
                stage="validation",
                raw_text=raw_output,
                reason=primary_val_err,
                prompt_text=prompt_used,
            )
            if artifact is not None:
                failure_artifacts.append(artifact)
            logger.warning(
                "Script validation failed (topic=%s, attempt=%d/%d, artifact=%s): %s | preview=%r",
                topic.topic_key,
                attempt,
                max_attempts,
                artifact["path"] if artifact else "none",
                validation.hard_errors,
                preview,
            )
            attempt_errors.extend(validation.hard_errors)
            last_errors = list(validation.hard_errors)
            feedback = _format_retry_feedback(last_errors, attempt, config=config)
            continue

        # Assign render-only layout defaults deterministically in code after story validation.
        draft = assign_render_defaults(draft)

        if run_safety:
            safety = check_script_safety(
                script=draft,
                config=config,
                llm_provider=llm_provider,
                extra_review_flags=validation.review_flags,
            )
            if not safety.passed:
                last_raw = getattr(llm_provider, "last_raw_output", None)
                raw_output = (
                    last_raw if last_raw is not None else draft.model_dump_json(indent=2)
                )
                primary_safety_err = safety.reasons[0] if safety.reasons else "safety_failed"
                artifact, preview = _save_failure_artifact(
                    failure_dir=failure_dir,
                    topic_key=topic.topic_key,
                    attempt=attempt,
                    stage="safety",
                    raw_text=raw_output,
                    reason=primary_safety_err,
                    prompt_text=prompt_used,
                )
                if artifact is not None:
                    failure_artifacts.append(artifact)
                logger.warning(
                    "Script safety rejected (topic=%s, attempt=%d/%d, artifact=%s): "
                    "%s | preview=%r",
                    topic.topic_key,
                    attempt,
                    max_attempts,
                    artifact["path"] if artifact else "none",
                    safety.reasons,
                    preview,
                )
                attempt_errors.extend(safety.reasons)
                last_errors = list(safety.reasons)
                feedback = _format_retry_feedback(last_errors, attempt, config=config)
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
            failure_artifacts=failure_artifacts,
        )

    primary = last_errors[0] if last_errors else "[rejected] Script failed after max attempts."
    raise ScriptRejectedError(
        topic=topic,
        attempts=max_attempts,
        reasons=attempt_errors or [primary],
        primary_reason=primary,
        reason_category=extract_reason_category(primary),
        failure_artifacts=failure_artifacts,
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


@dataclass(frozen=True)
class ScriptReplayResult:
    """Result of running parse + validate + optional rule safety on a saved raw output file."""

    passed: bool
    stage: str
    parse_errors: list[str] = field(default_factory=list)
    draft: ScriptDraft | None = None
    validation: ScriptValidationResult | None = None
    safety: SafetyCheckResult | None = None


def replay_raw_script(
    raw_text: str,
    config: ConfigBundle,
    format_id: str | None = None,
    run_safety: bool = True,
) -> ScriptReplayResult:
    """Parse and validate a saved raw LLM script output on Mac with zero model dependencies."""
    expected_fmt = format_id
    if expected_fmt is not None:
        config.formats.get_format(expected_fmt)
    else:
        expected_fmt = config.formats.formats[0].id

    try:
        draft = parse_script_draft_json(
            raw_text,
            bible=config.character_bible,
            assets=config.assets,
            expected_format_id=expected_fmt,
            config_dir=config.config_dir,
        )
    except ScriptParseError as exc:
        return ScriptReplayResult(
            passed=False,
            stage="parse",
            parse_errors=list(exc.errors),
        )
    except ValueError as exc:
        return ScriptReplayResult(
            passed=False,
            stage="parse",
            parse_errors=[str(exc)],
        )

    known_format_ids = {fmt.id for fmt in config.formats.formats}
    topic_fmt = format_id or (
        draft.format_id if draft.format_id in known_format_ids else expected_fmt
    )
    topic = TopicCandidate(
        topic_key="script_replay",
        title=draft.title,
        theme="script_replay",
        format_id=topic_fmt,
        category="evergreen",
        source="script_replay",
        score=1.0,
        language=draft.language or config.settings.channel.default_language,
    )
    validation = validate_script_draft(
        draft=draft,
        topic=topic,
        config=config,
        recent_scripts=(),
    )
    if not validation.passed:
        return ScriptReplayResult(
            passed=False,
            stage="validation",
            draft=draft,
            validation=validation,
        )

    safety: SafetyCheckResult | None = None
    if run_safety:
        safety = check_script_safety(
            script=draft,
            config=config,
            llm_provider=None,
            extra_review_flags=validation.review_flags,
        )
        if not safety.passed:
            return ScriptReplayResult(
                passed=False,
                stage="safety",
                draft=draft,
                validation=validation,
                safety=safety,
            )

    return ScriptReplayResult(
        passed=True,
        stage="passed",
        draft=draft,
        validation=validation,
        safety=safety,
    )


def format_script_replay_report(result: ScriptReplayResult, source_name: str = "<raw>") -> str:
    """Format a human-readable summary of a `script-replay` run."""
    lines = [
        f"Script Replay: {source_name}",
        f"Result: {'PASS' if result.passed else 'FAIL'} (stage={result.stage})",
    ]
    if result.parse_errors:
        lines.append("Parse errors:")
        lines.extend(f"  - {err}" for err in result.parse_errors)
    if result.draft is not None:
        d = result.draft
        lines.extend(
            [
                f"Title: {d.title}",
                (
                    f"Format: {d.format_id} | Hook: {d.hook_type} | "
                    f"Words: {d.spoken_word_count} | Duration: {d.estimated_duration_sec}s"
                ),
                f"Scenes ({len(d.scenes)}):",
            ]
        )
        for scene in d.scenes:
            lines.append(
                f"  {scene.scene_number}. {scene.speaker_id} "
                f"[{scene.emotion} @ {scene.location} -> {scene.motion_effect}]: {scene.line}"
            )
    if result.validation is not None:
        if result.validation.hard_errors:
            lines.append("Validation errors:")
            lines.extend(f"  - {err}" for err in result.validation.hard_errors)
        if result.validation.review_flags:
            lines.append("Review flags:")
            lines.extend(f"  - {flag}" for flag in result.validation.review_flags)
    if result.safety is not None and (not result.safety.passed or result.safety.reasons):
        lines.append("Safety notes:")
        lines.extend(f"  - {reason}" for reason in result.safety.reasons)
    return "\n".join(lines)
