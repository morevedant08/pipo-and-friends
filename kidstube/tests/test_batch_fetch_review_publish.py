"""Tests for compute-split batch resumability, Kaggle config, fetch, review, and publish."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.db.models import Upload
from app.pipeline.batch import run_batch_pipeline
from app.providers.base import YouTubeProvider
from app.providers.factory import build_providers
from app.providers.flux_image import Flux2KleinImageProvider
from app.providers.kokoro_tts import KokoroTTSProvider
from app.providers.local_hf_llm import LocalHF4BitLLMProvider
from app.providers.mock_youtube import MockYouTubeProvider
from app.providers.youtube_api import YouTubeAPIProvider
from app.publish.kaggle_fetch import fetch_kaggle_batch
from app.publish.publisher import publish_approved_videos
from app.publish.review_queue import list_review_items, set_review_decision
from app.schemas.pipeline import BatchVideoMetadata, UploadRequest, UploadResult


class _FakeKaggleClient:
    """Test double simulating `kaggle kernels output` by copying a batch directory tree."""

    def __init__(self, source_dir: Path) -> None:
        self._source_dir = source_dir

    def download_outputs(self, kernel_slug: str, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self._source_dir, dest_dir, dirs_exist_ok=True)


class _RecordingYouTubeProvider(YouTubeProvider):
    """Captures upload requests to verify Private + Made-for-Kids guardrails."""

    def __init__(self) -> None:
        self.requests: list[UploadRequest] = []

    @property
    def provider_name(self) -> str:
        return "recording_youtube"

    def upload_video(self, request: UploadRequest) -> UploadResult:
        self.requests.append(request)
        return UploadResult(
            external_video_id=f"yt_{len(self.requests)}",
            status="uploaded_private",
            privacy_status=request.privacy_status,
            self_declared_made_for_kids=request.self_declared_made_for_kids,
            provider_name=self.provider_name,
        )

    def fetch_analytics(self, external_video_id: str) -> dict[str, object]:
        return {"external_video_id": external_video_id}


def test_settings_kaggle_yaml_selects_real_providers() -> None:
    env = EnvSettings(_env_file=None)  # type: ignore[call-arg]
    kaggle_cfg = load_config(
        root_dir=PACKAGE_ROOT,
        env_settings=env,
        settings_file=PACKAGE_ROOT / "config" / "settings.kaggle.yaml",
    )
    assert kaggle_cfg.effective_llm_provider == "local_hf_4bit"
    assert kaggle_cfg.effective_tts_provider == "kokoro"
    assert kaggle_cfg.effective_image_provider == "flux2_klein"
    assert kaggle_cfg.effective_youtube_provider == "mock"
    assert kaggle_cfg.settings.kaggle.llm_load_in_4bit is True
    assert kaggle_cfg.settings.kaggle.tts_model_id == "hexgrad/Kokoro-82M"
    assert kaggle_cfg.settings.kaggle.image_model_id == "black-forest-labs/FLUX.2-klein-4B"

    registry = build_providers(kaggle_cfg)
    assert isinstance(registry.llm, LocalHF4BitLLMProvider)
    assert isinstance(registry.tts, KokoroTTSProvider)
    assert isinstance(registry.image, Flux2KleinImageProvider)
    assert isinstance(registry.youtube, MockYouTubeProvider)

    yt_real_cfg = load_config(
        root_dir=PACKAGE_ROOT,
        env_settings=EnvSettings(_env_file=None, youtube_provider="youtube_api"),  # type: ignore[call-arg]
    )
    assert isinstance(build_providers(yt_real_cfg).youtube, YouTubeAPIProvider)

    yt_unknown_cfg = load_config(
        root_dir=PACKAGE_ROOT,
        env_settings=EnvSettings(_env_file=None, youtube_provider="unknown_youtube"),  # type: ignore[call-arg]
    )
    with pytest.raises(NotImplementedError):
        build_providers(yt_unknown_cfg)


@pytest.mark.slow
def test_resumable_batch_writes_mp4_metadata_and_resumes(
    tiny_test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    out_dir = tmp_path / "batch_out"
    first = run_batch_pipeline(config=tiny_test_config, session=db_session, n=2, out_dir=out_dir)
    assert first.requested_n == 2
    assert first.newly_rendered == 2
    assert first.resumed_skipped == 0
    assert first.total_completed == 2
    assert Path(first.checkpoint_path).exists()
    assert first.stage_timings_sec["total_script_sec"] >= 0.0
    assert first.stage_timings_sec["total_voice_sec"] >= 0.0
    assert first.stage_timings_sec["total_compose_sec"] >= 0.0
    assert first.stage_timings_sec["total_render_sec"] > 0.0

    for item in first.items:
        assert Path(item.video_path).exists()
        assert Path(item.thumbnail_path).exists()
        meta = BatchVideoMetadata.model_validate_json(
            Path(item.metadata_path).read_text(encoding="utf-8")
        )
        assert meta.privacy_status == "private"
        assert meta.self_declared_made_for_kids is True
        assert meta.width == 270 and meta.height == 480
        assert "render_sec" in meta.stage_timings

    # Immediate re-run resumes cleanly and skips both completed items
    second = run_batch_pipeline(config=tiny_test_config, session=db_session, n=2, out_dir=out_dir)
    assert second.newly_rendered == 0
    assert second.resumed_skipped == 2
    assert second.total_completed == 2

    # Simulate partial loss of item 1 and confirm targeted resume of only index 1
    Path(second.items[1].video_path).unlink()
    third = run_batch_pipeline(config=tiny_test_config, session=db_session, n=2, out_dir=out_dir)
    assert third.resumed_skipped == 1
    assert third.newly_rendered == 1
    assert third.total_completed == 2


@pytest.mark.slow
def test_fetch_review_ui_and_publish_guardrails(
    tiny_test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    # Produce a 1-video mock batch + a simulated real-provider metadata item in kaggle_working
    kaggle_out = tmp_path / "kaggle_working"
    batch_res = run_batch_pipeline(
        config=tiny_test_config, session=db_session, n=1, out_dir=kaggle_out
    )
    assert len(batch_res.items) == 1
    mock_stem = Path(batch_res.items[0].video_path).stem
    assert (kaggle_out / "audio_debug" / mock_stem / "voice.wav").exists()
    assert (kaggle_out / "audio_debug" / mock_stem / "bgm.wav").exists()
    assert (kaggle_out / "audio_debug" / mock_stem / "audio_report.json").exists()

    # Add a second item tagged with real production providers to test approve + publish flow
    real_mp4 = kaggle_out / "video_002_real_run_001.mp4"
    real_thumb = kaggle_out / "video_002_real_run_001_thumb.png"
    shutil.copy2(batch_res.items[0].video_path, real_mp4)
    shutil.copy2(batch_res.items[0].thumbnail_path, real_thumb)
    real_meta = BatchVideoMetadata.model_validate_json(
        Path(batch_res.items[0].metadata_path).read_text(encoding="utf-8")
    ).model_copy(
        update={
            "batch_index": 1,
            "run_id": "real_run_001",
            "topic_key": "real_topic_001",
            "video_filename": real_mp4.name,
            "thumbnail_filename": real_thumb.name,
            "providers": {
                "llm": "local_hf_4bit",
                "tts": "kokoro",
                "image": "flux2_klein",
                "render": "ffmpeg",
                "youtube": "mock",
            },
        }
    )
    (kaggle_out / "video_002_real_run_001.json").write_text(
        real_meta.model_dump_json(indent=2), encoding="utf-8"
    )

    # Use a fresh Mac database to simulate fetching Kaggle artifacts onto the Mac
    mac_db_path = tmp_path / "mac_review.db"
    mac_env = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=f"sqlite:///{mac_db_path.as_posix()}",
    )
    mac_cfg = load_config(root_dir=PACKAGE_ROOT, env_settings=mac_env)
    from app.db.session import create_db_engine, create_session_factory, init_db

    mac_engine = create_db_engine(mac_cfg.env.database_url)
    init_db(mac_engine)
    MacSession = create_session_factory(mac_engine)

    fetch_dest = tmp_path / "mac_fetched"
    with MacSession() as mac_session:
        fetched = fetch_kaggle_batch(
            config=mac_cfg,
            session=mac_session,
            kernel_slug="demo/pipo-batch",
            out_dir=fetch_dest,
            client=_FakeKaggleClient(kaggle_out),
        )
        assert fetched.imported_count == 2
        assert fetched.audio_debug_count == 1
        assert (fetch_dest / "audio_debug" / mock_stem / "voice.wav").exists()

        queue = list_review_items(mac_session, status_filter="pending_review")
        assert len(queue) == 2
        mock_item = next(item for item in queue if item["is_mock"])
        real_item = next(item for item in queue if not item["is_mock"])
        v_mock_id = int(mock_item["video_id"])
        v_real_id = int(real_item["video_id"])

        # Mock-made video refuses approval & publish; unapproved real video refuses publish
        with pytest.raises(ValueError, match="MOCK - test audio/art"):
            set_review_decision(mac_session, v_mock_id, "approved")
        with pytest.raises(ValueError, match="MOCK - test audio/art"):
            publish_approved_videos(config=mac_cfg, session=mac_session, video_id=v_mock_id)
        with pytest.raises(ValueError, match="Only approved videos"):
            publish_approved_videos(config=mac_cfg, session=mac_session, video_id=v_real_id)

        empty_pub = publish_approved_videos(config=mac_cfg, session=mac_session)
        assert empty_pub.attempted_count == 0

    # Approve v_real via FastAPI Review UI endpoints & confirm mock refusal returns HTTP 400
    app = create_app(config=mac_cfg)
    with TestClient(app) as client:
        html_resp = client.get("/review")
        assert html_resp.status_code == 200
        assert "Pipo &amp; Friends" in html_resp.text
        assert "MOCK - test audio/art" in html_resp.text

        items_resp = client.get("/review/items")
        assert items_resp.status_code == 200
        assert len(items_resp.json()) == 2

        bad_approve = client.post(f"/review/{v_mock_id}/approve", json={"notes": "Nope"})
        assert bad_approve.status_code == 400
        assert "MOCK - test audio/art" in bad_approve.json()["detail"]

        video_resp = client.get(f"/review/media/{v_real_id}/video")
        assert video_resp.status_code == 200
        thumb_resp = client.get(f"/review/media/{v_real_id}/thumb")
        assert thumb_resp.status_code == 200

        approve_resp = client.post(f"/review/{v_real_id}/approve", json={"notes": "Looks great"})
        assert approve_resp.status_code == 200
        assert approve_resp.json()["review_status"] == "approved"

    # Publish approved videos -> only v_real uploads, strictly Private + Made for Kids
    recorder = _RecordingYouTubeProvider()
    with MacSession() as mac_session:
        pub_summary = publish_approved_videos(
            config=mac_cfg, session=mac_session, youtube_provider=recorder
        )
        assert pub_summary.attempted_count == 1
        assert pub_summary.published_count == 1
        assert len(recorder.requests) == 1
        req = recorder.requests[0]
        assert req.privacy_status == "private"
        assert req.self_declared_made_for_kids is True

        v_real_upload = mac_session.scalar(select(Upload).where(Upload.video_id == v_real_id))
        assert v_real_upload is not None
        assert v_real_upload.external_video_id == "yt_1"

    mac_engine.dispose()


def test_kaggle_script_and_notebook_valid() -> None:
    script_path = PACKAGE_ROOT / "kaggle" / "run_batch_kaggle.py"
    nb_path = PACKAGE_ROOT / "kaggle" / "pipo_friends_batch.ipynb"

    script_src = script_path.read_text(encoding="utf-8")
    ast.parse(script_src)
    assert "Kokoro-82M" in script_src
    assert "FLUX.2-klein-4B" in script_src
    assert "/kaggle/working" in script_src
    assert "batch" in script_src
    assert "MODE" in script_src
    assert "HF_TOKEN" in script_src

    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert len(nb_data["cells"]) >= 5
