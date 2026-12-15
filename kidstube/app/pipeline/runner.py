"""Environment-agnostic single-video pipeline runner (topic -> script -> voice -> MP4)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.analytics.tagger import build_content_attributes
from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import RenderJob, SafetyResult, Script, Topic, Video
from app.providers.factory import ProviderRegistry, build_providers
from app.render.ffmpeg_renderer import render_short_video
from app.safety.checker import run_phase1_script_safety_stub
from app.schemas.pipeline import (
    MockRunSummary,
    RenderResult,
    ScriptDraft,
    TopicCandidate,
)
from app.scripts.generator import generate_script_draft
from app.topics.selector import select_mock_topic
from app.visuals.generator import generate_visual_assets
from app.voice.synthesizer import synthesize_voice_track

logger = get_logger(__name__)


@dataclass(frozen=True)
class SingleVideoExecution:
    """Complete execution output from one video generation run."""

    summary: MockRunSummary
    topic: TopicCandidate
    script: ScriptDraft
    render: RenderResult
    providers: ProviderRegistry
    work_dir: Path


def execute_single_video_job(
    config: ConfigBundle,
    session: Session,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
    work_root_dir: Path | None = None,
    providers: ProviderRegistry | None = None,
) -> SingleVideoExecution:
    """Execute one video pipeline job using the active configured providers."""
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

    # 2. Generate structured script
    script_draft, prompt_used = generate_script_draft(
        topic=topic_candidate,
        config=config,
        llm_provider=active_providers.llm,
    )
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
        attempt_number=1,
        spoken_word_count=script_draft.spoken_word_count,
        estimated_duration_sec=script_draft.estimated_duration_sec,
        status="generated",
    )
    session.add(script_row)
    session.flush()

    # 3. Baseline safety record
    safety_check = run_phase1_script_safety_stub(script_draft)
    session.add(
        SafetyResult(
            script_id=script_row.id,
            video_id=None,
            stage=safety_check.stage,
            passed=safety_check.passed,
            flagged_for_review=safety_check.flagged_for_review,
            reasons_json=safety_check.reasons,
        )
    )
    if not safety_check.passed:
        session.commit()
        raise RuntimeError(f"Script failed safety check: {safety_check.reasons}")

    # 4. Synthesize voice + word timings
    voice_result = synthesize_voice_track(
        script=script_draft,
        config=config,
        tts_provider=active_providers.tts,
        output_dir=run_dir,
    )

    # 5. Generate character-consistent 9:16 visuals
    title_asset, scene_assets = generate_visual_assets(
        script=script_draft,
        config=config,
        image_provider=active_providers.image,
        output_dir=run_dir,
    )

    # 6. Render real 9:16 MP4 with captions & procedural BGM
    started_at = datetime.now(UTC)
    render_result, caption_overlays = render_short_video(
        title_asset=title_asset,
        scene_assets=scene_assets,
        voice=voice_result,
        config=config,
        output_dir=run_dir,
    )
    completed_at = datetime.now(UTC)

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
    logger.info("Pipeline job completed: run_id=%s, video=%s", run_id, render_result.video_path)
    return SingleVideoExecution(
        summary=summary,
        topic=topic_candidate,
        script=script_draft,
        render=render_result,
        providers=active_providers,
        work_dir=run_dir,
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
