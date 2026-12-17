"""Environment-agnostic single-video pipeline runner (topic -> script -> voice -> MP4)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.analytics.tagger import build_content_attributes
from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import RenderJob, SafetyResult, Script, Topic, Video
from app.providers.factory import ProviderRegistry, build_providers
from app.render.audio_metrics import AudioValidationError
from app.render.ffmpeg_renderer import render_short_video
from app.safety.checker import (
    BasicFrameSafetyChecker,
    FrameSafetyChecker,
    extract_reason_category,
)
from app.schemas.pipeline import (
    MockRunSummary,
    RenderResult,
    ScriptDraft,
    TopicCandidate,
)
from app.scripts.generator import ScriptRejectedError, generate_validated_script
from app.scripts.variety import StoredScriptRef, load_recent_script_refs
from app.topics.selector import select_mock_topic
from app.visuals.generator import generate_visual_assets
from app.voice.synthesizer import synthesize_voice_track

logger = get_logger(__name__)


class TopicSkippedError(RuntimeError):
    """Raised when a topic is skipped after failing validation or safety checks."""

    def __init__(
        self,
        topic_id: int,
        topic_key: str,
        skip_reason: str,
        skip_category: str,
        attempts: int,
        failure_artifacts: Sequence[dict[str, str]] = (),
    ) -> None:
        self.topic_id = topic_id
        self.topic_key = topic_key
        self.skip_reason = skip_reason
        self.skip_category = skip_category
        self.attempts = attempts
        self.failure_artifacts = list(failure_artifacts)
        super().__init__(
            f"Topic '{topic_key}' skipped ({skip_category}) after {attempts} attempt(s): "
            f"{skip_reason}"
        )


@dataclass(frozen=True)
class SingleVideoExecution:
    """Complete execution output from one video generation run."""

    summary: MockRunSummary
    topic: TopicCandidate
    script: ScriptDraft
    render: RenderResult
    providers: ProviderRegistry
    work_dir: Path
    safety_flagged: bool = False
    safety_reasons: list[str] = field(default_factory=list)
    stage_timings: dict[str, float] = field(default_factory=dict)
    failure_artifacts: list[dict[str, str]] = field(default_factory=list)
    too_short_expanded_count: int = 0
    render_provider: str = "ffmpeg"


def execute_single_video_job(
    config: ConfigBundle,
    session: Session,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
    work_root_dir: Path | None = None,
    providers: ProviderRegistry | None = None,
    recent_scripts: Sequence[StoredScriptRef] | None = None,
    frame_checker: FrameSafetyChecker | None = None,
    failure_dir: Path | None = None,
) -> SingleVideoExecution:
    """Execute one video pipeline job using the active configured providers."""
    job_t0 = time.perf_counter()
    run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    run_dir = (work_root_dir or config.artifacts_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    active_providers = providers or build_providers(config)
    logger.info(
        "Starting pipeline job run_id=%s (llm=%s, tts=%s, image=%s) -> %s",
        run_id,
        active_providers.llm.provider_name,
        active_providers.tts.provider_name,
        active_providers.image.provider_name,
        run_dir,
    )

    # 1. Select topic
    topic_candidate = select_mock_topic(
        config=config,
        topic_seed_id=topic_seed_id,
        format_override=format_override,
        unique_suffix=run_id,
    )
    topic_row = Topic(
        topic_key=topic_candidate.topic_key,
        title=topic_candidate.title,
        theme=topic_candidate.theme,
        format_id=topic_candidate.format_id,
        category=topic_candidate.category,
        source=topic_candidate.source,
        language=topic_candidate.language,
        score=topic_candidate.score,
        status="selected",
        metadata_json=topic_candidate.metadata,
    )
    session.add(topic_row)
    session.flush()

    # 2. Generate, validate, variety-check, and safety-check script (max 3 attempts)
    t_script0 = time.perf_counter()
    history = (
        list(recent_scripts)
        if recent_scripts is not None
        else load_recent_script_refs(session, limit=config.settings.safety.similarity_window)
    )
    try:
        outcome = generate_validated_script(
            topic=topic_candidate,
            config=config,
            llm_provider=active_providers.llm,
            recent_scripts=history,
            run_safety=True,
            failure_dir=failure_dir or (run_dir / "failures"),
        )
    except ScriptRejectedError as exc:
        topic_row.status = "skipped"
        topic_row.metadata_json = {
            **(topic_row.metadata_json or {}),
            "skip_reason": exc.primary_reason,
            "skip_category": exc.reason_category,
            "skip_attempts": exc.attempts,
            "rejection_reasons": exc.reasons,
            "failure_artifacts": exc.failure_artifacts,
        }
        session.add(
            SafetyResult(
                script_id=None,
                video_id=None,
                stage="script",
                passed=False,
                flagged_for_review=True,
                reasons_json=exc.reasons,
            )
        )
        session.commit()
        raise TopicSkippedError(
            topic_id=topic_row.id,
            topic_key=topic_candidate.topic_key,
            skip_reason=exc.primary_reason,
            skip_category=exc.reason_category,
            attempts=exc.attempts,
            failure_artifacts=exc.failure_artifacts,
        ) from exc

    script_draft = outcome.draft
    prompt_used = outcome.prompt_used
    script_safety = outcome.safety

    script_row = Script(
        topic_id=topic_row.id,
        title=script_draft.title,
        format_id=script_draft.format_id,
        language=script_draft.language,
        hook=script_draft.hook,
        hook_type=script_draft.hook_type,
        scenes_json=[s.model_dump() for s in script_draft.scenes],
        lesson_or_fact=script_draft.lesson_or_fact,
        description=script_draft.description,
        hashtags_json=script_draft.hashtags,
        prompt_used=prompt_used,
        provider_name=active_providers.llm.provider_name,
        attempt_number=outcome.attempt_number,
        spoken_word_count=script_draft.spoken_word_count,
        estimated_duration_sec=script_draft.estimated_duration_sec,
        status="flagged_for_review" if script_safety.flagged_for_review else "validated",
    )
    session.add(script_row)
    session.flush()

    # 3. Record script safety outcome (hard failures never proceed past here)
    script_safety_row = SafetyResult(
        script_id=script_row.id,
        video_id=None,
        stage=script_safety.stage,
        passed=script_safety.passed,
        flagged_for_review=script_safety.flagged_for_review,
        reasons_json=script_safety.reasons,
    )
    session.add(script_safety_row)
    if not script_safety.passed:
        topic_row.status = "skipped"
        primary = (
            script_safety.reasons[0]
            if script_safety.reasons
            else "Script failed safety check."
        )
        category = extract_reason_category(primary)
        topic_row.metadata_json = {
            **(topic_row.metadata_json or {}),
            "skip_reason": primary,
            "skip_category": category,
            "skip_attempts": outcome.attempt_number,
        }
        script_row.status = "rejected"
        session.commit()
        raise TopicSkippedError(
            topic_id=topic_row.id,
            topic_key=topic_candidate.topic_key,
            skip_reason=primary,
            skip_category=category,
            attempts=outcome.attempt_number,
        )

    script_sec = round(time.perf_counter() - t_script0, 3)

    # 4. Synthesize voice + word timings (enforces [silent_voice] guard)
    t_voice0 = time.perf_counter()
    try:
        voice_result = synthesize_voice_track(
            script=script_draft,
            config=config,
            tts_provider=active_providers.tts,
            output_dir=run_dir,
        )
    except AudioValidationError as exc:
        topic_row.status = "skipped"
        topic_row.metadata_json = {
            **(topic_row.metadata_json or {}),
            "skip_reason": str(exc),
            "skip_category": exc.category,
            "skip_attempts": outcome.attempt_number,
        }
        script_row.status = "rejected"
        session.add(
            SafetyResult(
                script_id=script_row.id,
                video_id=None,
                stage=exc.category,
                passed=False,
                flagged_for_review=True,
                reasons_json=[str(exc)],
            )
        )
        session.commit()
        raise TopicSkippedError(
            topic_id=topic_row.id,
            topic_key=topic_candidate.topic_key,
            skip_reason=str(exc),
            skip_category=exc.category,
            attempts=outcome.attempt_number,
        ) from exc
    voice_sec = round(time.perf_counter() - t_voice0, 3)

    # 5. Compose scene visuals from approved assets (or ephemeral mock assets) + frame safety
    t_compose0 = time.perf_counter()
    title_asset, scene_assets = generate_visual_assets(
        script=script_draft,
        config=config,
        image_provider=active_providers.image,
        output_dir=run_dir,
    )

    # 5b. Pre-render frame safety check (failures never proceed to render)
    active_frame_checker = frame_checker or BasicFrameSafetyChecker()
    frame_safety = active_frame_checker.check_frames(
        title_asset=title_asset,
        scene_assets=scene_assets,
        script=script_draft,
        config=config,
    )
    compose_sec = round(time.perf_counter() - t_compose0, 3)
    frame_safety_row = SafetyResult(
        script_id=script_row.id,
        video_id=None,
        stage=frame_safety.stage,
        passed=frame_safety.passed,
        flagged_for_review=frame_safety.flagged_for_review,
        reasons_json=frame_safety.reasons,
    )
    session.add(frame_safety_row)
    if not frame_safety.passed:
        primary_frame = (
            frame_safety.reasons[0] if frame_safety.reasons else "Frame safety check failed."
        )
        frame_category = extract_reason_category(primary_frame)
        topic_row.status = "skipped"
        topic_row.metadata_json = {
            **(topic_row.metadata_json or {}),
            "skip_reason": primary_frame,
            "skip_category": frame_category,
            "skip_attempts": outcome.attempt_number,
        }
        script_row.status = "rejected"
        session.commit()
        raise TopicSkippedError(
            topic_id=topic_row.id,
            topic_key=topic_candidate.topic_key,
            skip_reason=primary_frame,
            skip_category=frame_category,
            attempts=outcome.attempt_number,
        )

    # 6. Render real 9:16 MP4 with captions, BGM mix & [voice_inaudible] guard
    t_render0 = time.perf_counter()
    started_at = datetime.now(UTC)
    try:
        render_result, caption_overlays = render_short_video(
            title_asset=title_asset,
            scene_assets=scene_assets,
            voice=voice_result,
            config=config,
            output_dir=run_dir,
        )
    except AudioValidationError as exc:
        topic_row.status = "skipped"
        topic_row.metadata_json = {
            **(topic_row.metadata_json or {}),
            "skip_reason": str(exc),
            "skip_category": exc.category,
            "skip_attempts": outcome.attempt_number,
        }
        script_row.status = "rejected"
        session.add(
            SafetyResult(
                script_id=script_row.id,
                video_id=None,
                stage=exc.category,
                passed=False,
                flagged_for_review=True,
                reasons_json=[str(exc)],
            )
        )
        session.commit()
        raise TopicSkippedError(
            topic_id=topic_row.id,
            topic_key=topic_candidate.topic_key,
            skip_reason=str(exc),
            skip_category=exc.category,
            attempts=outcome.attempt_number,
        ) from exc
    completed_at = datetime.now(UTC)
    render_sec = round(time.perf_counter() - t_render0, 3)
    render_provider_name = (
        "mock_ffmpeg_tiny"
        if config.settings.render.test_max_duration_sec is not None
        else "ffmpeg"
    )

    # 7. Persist Video, RenderJob, and ContentAttribute rows (no uploads here)
    video_row = Video(
        run_id=run_id,
        script_id=script_row.id,
        title=script_draft.title,
        format_id=script_draft.format_id,
        language=script_draft.language,
        video_path=render_result.video_path,
        thumbnail_path=render_result.thumbnail_path,
        combined_audio_path=voice_result.combined_audio_path,
        duration_sec=render_result.duration_sec,
        width=render_result.width,
        height=render_result.height,
        fps=render_result.fps,
        status="rendered_local",
    )
    session.add(video_row)
    session.flush()

    script_safety_row.video_id = video_row.id
    frame_safety_row.video_id = video_row.id

    combined_flagged = script_safety.flagged_for_review or frame_safety.flagged_for_review
    combined_reasons = [*script_safety.reasons, *frame_safety.reasons]

    render_job = RenderJob(
        video_id=video_row.id,
        status="completed",
        tts_provider=active_providers.tts.provider_name,
        image_provider=active_providers.image.provider_name,
        audio_path=voice_result.combined_audio_path,
        bgm_path=render_result.bgm_audio_path,
        word_timings_json=[w.model_dump() for w in voice_result.word_timings],
        scene_assets_json=[a.model_dump() for a in [title_asset, *scene_assets]],
        captions_json=[
            {
                "text": c.text,
                "speaker_name": c.speaker_name,
                "start_sec": c.start_sec,
                "end_sec": c.end_sec,
                "image_path": c.image_path,
            }
            for c in caption_overlays
        ],
        ffmpeg_command=render_result.ffmpeg_command,
        started_at=started_at,
        completed_at=completed_at,
    )
    session.add(render_job)
    session.flush()

    attr_row = build_content_attributes(
        video_id=video_row.id,
        topic=topic_candidate,
        script=script_draft,
        render=render_result,
        voice_provider_name=active_providers.tts.provider_name,
    )
    attr_row.extra_tags_json = {
        **(attr_row.extra_tags_json or {}),
        "providers": {
            "llm": active_providers.llm.provider_name,
            "tts": active_providers.tts.provider_name,
            "image": active_providers.image.provider_name,
            "render": render_provider_name,
        },
        "audio_debug_dir": render_result.audio_debug_dir,
    }
    session.add(attr_row)
    session.commit()

    summary = MockRunSummary(
        run_id=run_id,
        topic_id=topic_row.id,
        script_id=script_row.id,
        video_id=video_row.id,
        render_job_id=render_job.id,
        title=script_draft.title,
        format_id=script_draft.format_id,
        language=script_draft.language,
        spoken_word_count=script_draft.spoken_word_count,
        video_path=render_result.video_path,
        thumbnail_path=render_result.thumbnail_path,
        combined_audio_path=voice_result.combined_audio_path,
        duration_sec=render_result.duration_sec,
        width=render_result.width,
        height=render_result.height,
        characters_used=script_draft.characters_used,
        upload_status="not_uploaded_phase_1",
    )
    total_sec = round(time.perf_counter() - job_t0, 3)
    stage_timings = {
        "script_sec": script_sec,
        "voice_sec": voice_sec,
        "compose_sec": compose_sec,
        "render_sec": render_sec,
        "total_sec": total_sec,
    }
    logger.info(
        "Pipeline job completed: run_id=%s, timings=%s, video=%s",
        run_id,
        stage_timings,
        render_result.video_path,
    )
    return SingleVideoExecution(
        summary=summary,
        topic=topic_candidate,
        script=script_draft,
        render=render_result,
        providers=active_providers,
        work_dir=run_dir,
        safety_flagged=combined_flagged,
        safety_reasons=combined_reasons,
        stage_timings=stage_timings,
        failure_artifacts=outcome.failure_artifacts,
        too_short_expanded_count=outcome.too_short_expanded_count,
        render_provider=render_provider_name,
    )


def run_mock_pipeline(
    config: ConfigBundle,
    session: Session,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
) -> MockRunSummary:
    """Execute one local single-video pipeline run and return its summary."""
    return execute_single_video_job(
        config=config,
        session=session,
        topic_seed_id=topic_seed_id,
        format_override=format_override,
    ).summary
