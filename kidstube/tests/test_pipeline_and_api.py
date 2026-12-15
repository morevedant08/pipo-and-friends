"""End-to-end Phase 1 mock pipeline and FastAPI integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.core.config import ConfigBundle
from app.db.models import ContentAttribute, RenderJob, SafetyResult, Script, Topic, Upload, Video
from app.pipeline.runner import run_mock_pipeline
from app.render.ffmpeg_renderer import probe_video_metadata


@pytest.mark.slow
def test_end_to_end_mock_pipeline_renders_valid_9_16_mp4(
    test_config: ConfigBundle, db_session: Session
) -> None:
    summary = run_mock_pipeline(config=test_config, session=db_session)

    video_path = Path(summary.video_path)
    thumb_path = Path(summary.thumbnail_path)
    audio_path = Path(summary.combined_audio_path)

    assert video_path.exists() and video_path.stat().st_size > 10_000
    assert thumb_path.exists()
    assert audio_path.exists()
    assert summary.upload_status == "not_uploaded_phase_1"

    # Probe rendered MP4 via ffprobe
    meta = probe_video_metadata(video_path)
    streams = meta["streams"]
    assert isinstance(streams, list)
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    assert len(video_streams) == 1
    assert len(audio_streams) == 1
    assert video_streams[0]["width"] == 1080
    assert video_streams[0]["height"] == 1920

    duration = float(meta["format"]["duration"])  # type: ignore[index]
    assert 30.0 <= duration <= 60.0

    # Verify DB persistence & zero upload rows
    assert db_session.scalar(select(Topic).where(Topic.id == summary.topic_id)) is not None
    assert db_session.scalar(select(Script).where(Script.id == summary.script_id)) is not None
    assert db_session.scalar(select(Video).where(Video.id == summary.video_id)) is not None
    assert db_session.scalar(
        select(RenderJob).where(RenderJob.id == summary.render_job_id)
    )
    assert db_session.scalar(
        select(SafetyResult).where(SafetyResult.script_id == summary.script_id)
    )
    assert db_session.scalar(
        select(ContentAttribute).where(ContentAttribute.video_id == summary.video_id)
    )
    assert db_session.scalars(select(Upload)).all() == []


@pytest.mark.slow
def test_fastapi_routes_and_mock_run_endpoint(tiny_test_config: ConfigBundle) -> None:
    app = create_app(config=tiny_test_config)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["channel"] == "Pipo & Friends"
        assert health["publish_guardrails"]["default_privacy_status"] == "private"
        assert health["publish_guardrails"]["self_declared_made_for_kids"] is True

        chars_resp = client.get("/characters")
        assert chars_resp.status_code == 200
        assert len(chars_resp.json()["characters"]) == 6

        formats_resp = client.get("/formats")
        assert formats_resp.status_code == 200
        assert len(formats_resp.json()["formats"]) == 7

        run_resp = client.post("/runs/mock", json={"topic_seed_id": "why_stars_twinkle"})
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert Path(run_data["video_path"]).exists()
        assert 0.5 < run_data["duration_sec"] <= 3.5

        videos_resp = client.get("/videos")
        assert videos_resp.status_code == 200
        assert len(videos_resp.json()) == 1


@pytest.mark.slow
def test_render_handles_spaces_and_apostrophes_in_output_path(
    tiny_test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    special_artifacts = tmp_path / "Pipo and Friend's Dir" / "artifacts"
    updated_storage = tiny_test_config.settings.storage.model_copy(
        update={"artifacts_dir": str(special_artifacts)}
    )
    updated_settings = tiny_test_config.settings.model_copy(update={"storage": updated_storage})
    from dataclasses import replace

    special_cfg = replace(tiny_test_config, settings=updated_settings)
    summary = run_mock_pipeline(
        config=special_cfg,
        session=db_session,
        topic_seed_id="hoot_animal_quiz",
    )
    assert Path(summary.video_path).exists()
    assert Path(summary.video_path).stat().st_size > 2_000
