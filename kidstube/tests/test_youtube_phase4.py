"""Phase 4 offline tests for Desktop OAuth, YouTubeAPIProvider, guardrails, and CLI/UI."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sqlite3
import stat
import struct
import subprocess
import wave
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.cli import main as cli_main
from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.db.models import RenderJob, SafetyResult, Script, Topic, Upload, Video
from app.db.session import create_db_engine, create_session_factory, init_db
from app.providers.factory import build_providers
from app.providers.youtube_api import YouTubeAPIProvider, YouTubeUploadError
from app.publish.publisher import PublishRefusedError, publish_approved_videos
from app.publish.review_queue import (
    MockVideoError,
    list_review_items,
    set_review_decision,
)
from app.publish.youtube_auth import (
    YOUTUBE_SCOPES,
    YouTubeTokenExpiredError,
    get_authenticated_channel,
    load_valid_credentials,
    run_oauth_local_flow,
    run_youtube_doctor,
    scrub_oauth_secrets,
)
from app.publish.youtube_metadata import (
    SYNTHETIC_MEDIA_DISCLOSURE_LINE,
    build_videos_insert_body,
    prepare_upload_request,
)
from app.schemas.pipeline import UploadRequest


class _FakeHttpResp:
    def __init__(self, status: int) -> None:
        self.status = status


class _FakeHttpError(Exception):
    def __init__(self, status: int, content: bytes | str) -> None:
        self.resp = _FakeHttpResp(status)
        self.content = content.encode("utf-8") if isinstance(content, str) else content
        super().__init__(f"HTTP {status}: {content}")


class _FakeMediaUpload:
    def __init__(
        self,
        filename: str,
        *,
        mimetype: str = "video/mp4",
        chunksize: int = 4 * 1024 * 1024,
        resumable: bool = True,
    ) -> None:
        self.filename = filename
        self.mimetype = mimetype
        self.chunksize = chunksize
        self.resumable = resumable


class _FakeUploadStatus:
    def __init__(self, pct: float) -> None:
        self._pct = pct

    def progress(self) -> float:
        return self._pct


class _FakeExecute:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def execute(self) -> Any:
        return self._fn()


class _FakeResumableInsert:
    def __init__(
        self,
        steps: list[Any],
        *,
        uri: str = "https://upload.example/resumable/abc",
    ) -> None:
        self._steps = list(steps)
        self.resumable_uri = uri
        self.calls = 0

    def next_chunk(self) -> tuple[Any, Any]:
        self.calls += 1
        item = self._steps.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeYouTubeService:
    def __init__(
        self,
        *,
        insert_steps: list[Any] | None = None,
        channel_items: list[dict[str, Any]] | None = None,
        thumb_exc: Exception | None = None,
        video_list_items: list[dict[str, Any]] | None = None,
    ) -> None:
        self.insert_body: dict[str, Any] | None = None
        self.insert_media: Any = None
        self.insert_req: _FakeResumableInsert | None = None
        self.insert_steps = insert_steps or [(_FakeUploadStatus(1.0), {"id": "yt_abc_123"})]
        self.channel_items = (
            channel_items
            if channel_items is not None
            else [
                {
                    "id": "UC_PIPO_REAL",
                    "snippet": {"title": "Pipo & Friends", "customUrl": "@PipoAndFriends"},
                    "status": {"madeForKids": True},
                }
            ]
        )
        self.thumb_calls: list[dict[str, Any]] = []
        self.thumb_exc = thumb_exc
        self.caption_calls: list[dict[str, Any]] = []
        self.video_list_items = video_list_items or [
            {
                "id": "yt_abc_123",
                "snippet": {"title": "Sharing Towers with Grumpo"},
                "status": {
                    "privacyStatus": "private",
                    "selfDeclaredMadeForKids": True,
                    "uploadStatus": "processed",
                },
                "processingDetails": {"processingStatus": "succeeded"},
            }
        ]

    def videos(self) -> Any:
        outer = self

        class _VideosResource:
            def insert(self, *, part: str, body: dict[str, Any], media_body: Any) -> Any:
                assert "snippet" in part and "status" in part
                outer.insert_body = body
                outer.insert_media = media_body
                outer.insert_req = _FakeResumableInsert(outer.insert_steps)
                return outer.insert_req

            def list(self, *, part: str, id: str) -> Any:
                return _FakeExecute(lambda: {"items": outer.video_list_items})

        return _VideosResource()

    def channels(self) -> Any:
        outer = self

        class _ChannelsResource:
            def list(self, *, part: str, mine: bool) -> Any:
                assert mine is True
                return _FakeExecute(lambda: {"items": outer.channel_items})

        return _ChannelsResource()

    def thumbnails(self) -> Any:
        outer = self

        class _ThumbnailsResource:
            def set(self, *, videoId: str, media_body: Any) -> Any:
                def _run() -> dict[str, Any]:
                    outer.thumb_calls.append({"videoId": videoId, "media_body": media_body})
                    if outer.thumb_exc is not None:
                        raise outer.thumb_exc
                    return {"items": [{"default": {"url": "https://img.example/t.png"}}]}

                return _FakeExecute(_run)

        return _ThumbnailsResource()

    def captions(self) -> Any:
        outer = self

        class _CaptionsResource:
            def insert(self, *, part: str, body: dict[str, Any], media_body: Any) -> Any:
                def _run() -> dict[str, Any]:
                    outer.caption_calls.append(
                        {"part": part, "body": body, "media_body": media_body}
                    )
                    return {"id": "cap_1"}

                return _FakeExecute(_run)

        return _CaptionsResource()


def _make_lavfi_mp4(
    path: Path,
    *,
    width: int = 270,
    height: int = 480,
    duration: float = 2.0,
    color: str = "skyblue",
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r=2:d={duration:.2f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:sample_rate=24000:duration={duration:.2f}",
            "-filter_complex",
            "[1:a]volume=1.0[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "24000",
            "-ac",
            "1",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


_TAG_COLORS = {
    "v1": "skyblue",
    "mock": "orange",
    "pend": "pink",
    "flag": "gold",
    "silent": "plum",
    "long": "coral",
    "wide": "khaki",
    "good": "lightgreen",
    "third": "lavender",
    "cli": "wheat",
}


def _seed_real_video_record(
    session: Session,
    tmp_path: Path,
    *,
    tag: str = "v1",
    duration_sec: float = 2.0,
    width: int = 270,
    height: int = 480,
    llm_provider: str = "local_hf_4bit",
    tts_provider: str = "kokoro",
    image_provider: str = "flux2_klein",
    review_status: str = "approved",
    safety_flagged: bool = False,
    safety_passed: bool = True,
    safety_cleared: bool = False,
    create_audio_debug: bool = True,
    line_peak: float = 0.35,
    bgm_amp: int = 400,
    copy_mp4_from: Path | None = None,
) -> tuple[Video, Upload]:
    vid_dir = tmp_path / f"media_{tag}"
    vid_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = vid_dir / f"video_{tag}.mp4"
    thumb_path = vid_dir / f"video_{tag}_thumb.png"
    if copy_mp4_from is not None:
        shutil.copy2(copy_mp4_from, mp4_path)
    else:
        _make_lavfi_mp4(
            mp4_path,
            width=width,
            height=height,
            duration=min(duration_sec, 4.0),
            color=_TAG_COLORS.get(tag, "skyblue"),
        )
    Image.new("RGB", (180, 320), (255, 200, 0)).save(thumb_path)

    debug_dir = vid_dir / "audio_debug" / mp4_path.stem
    if create_audio_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        sr = 24000
        voice_pcm = [int(4500 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(sr)]
        bgm_pcm = [int(bgm_amp * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr)]
        for wav_p, pcm in ((debug_dir / "voice.wav", voice_pcm), (debug_dir / "bgm.wav", bgm_pcm)):
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
        (debug_dir / "audio_report.json").write_text(
            json.dumps(
                {
                    "line_metrics": [
                        {
                            "scene_number": 0,
                            "speaker_id": "pipo",
                            "duration_sec": 2.0,
                            "peak": line_peak,
                            "rms": 0.08 if line_peak >= 0.02 else 0.0005,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    topic = Topic(
        topic_key=f"topic_{tag}",
        title=f"Sharing Towers {tag}",
        theme="Sharing is fun",
        format_id="moral_mini_story",
        category="evergreen",
        language="en",
    )
    session.add(topic)
    session.flush()

    script = Script(
        topic_id=topic.id,
        title=f"Sharing Towers {tag}",
        format_id="moral_mini_story",
        language="en",
        hook="Who wants the tallest block tower?",
        scenes_json=[],
        lesson_or_fact="Sharing makes towers taller!",
        description="Pipo and Grumpo learn to share.",
        hashtags_json=["#PipoAndFriends", "#Sharing"],
        provider_name=llm_provider,
        spoken_word_count=90,
        estimated_duration_sec=min(duration_sec, 60.0),
    )
    session.add(script)
    session.flush()

    video = Video(
        run_id=f"run_{tag}",
        script_id=script.id,
        title=f"Sharing Towers {tag}",
        format_id="moral_mini_story",
        language="en",
        video_path=str(mp4_path),
        thumbnail_path=str(thumb_path),
        combined_audio_path="",
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=30,
        status="rendered",
    )
    session.add(video)
    session.flush()

    session.add(
        RenderJob(
            video_id=video.id,
            status="completed",
            tts_provider=tts_provider,
            image_provider=image_provider,
            audio_path="",
        )
    )
    if safety_flagged or not safety_passed:
        session.add(
            SafetyResult(
                script_id=script.id,
                video_id=video.id,
                stage="script",
                passed=safety_passed,
                flagged_for_review=safety_flagged,
                reasons_json=["[factual_review] Check science claim"],
            )
        )

    upload = Upload(
        video_id=video.id,
        provider_name="mock",
        privacy_status="private",
        self_declared_made_for_kids=True,
        made_for_kids=True,
        synthetic_media_flag=True,
        review_status=review_status,
        safety_cleared=safety_cleared,
        metadata_json={
            "providers": {
                "llm": llm_provider,
                "tts": tts_provider,
                "image": image_provider,
                "render": "ffmpeg",
            },
            "audio_debug_dir": str(debug_dir) if create_audio_debug else "",
        },
    )
    session.add(upload)
    session.commit()
    return video, upload


def _yt_cfg(
    tmp_path: Path,
    db_url: str = "sqlite:///:memory:",
    *,
    daily_cap: int = 3,
    enable_captions: bool = False,
    enable_thumb: bool = True,
    contains_synthetic: bool = True,
) -> ConfigBundle:
    cred_dir = tmp_path / "ext_creds"
    secret_file = cred_dir / "client_secret.json"
    token_file = cred_dir / "token.json"
    env = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=db_url,
        youtube_provider="youtube_api",
        youtube_client_secrets_file=str(secret_file),
        youtube_token_file=str(token_file),
    )
    cfg = load_config(root_dir=PACKAGE_ROOT, env_settings=env)
    return replace(
        cfg,
        settings=cfg.settings.model_copy(
            update={
                "publish": cfg.settings.publish.model_copy(
                    update={
                        "daily_upload_cap": daily_cap,
                        "enable_caption_track_upload": enable_captions,
                        "enable_thumbnail_upload": enable_thumb,
                        "contains_synthetic_media": contains_synthetic,
                    }
                )
            }
        ),
    )


def test_oauth_flow_permissions_expiry_and_secret_scrubbing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    cfg = _yt_cfg(tmp_path)
    secret_path = Path(cfg.env.youtube_client_secrets_file)
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    secret_payload = {
        "installed": {
            "client_id": "123.apps.googleusercontent.com",
            "client_secret": "GOCSPX-topsecretclientvalue",
        }
    }
    secret_path.write_text(json.dumps(secret_payload), encoding="utf-8")

    captured_flow_args: dict[str, Any] = {}

    class _FakeCreds:
        valid = True
        expired = False
        refresh_token = "1//supersecretrefreshtoken"

        def to_json(self) -> str:
            return json.dumps(
                {
                    "token": "ya29.supersecretaccesstoken",
                    "refresh_token": self.refresh_token,
                    "client_secret": "GOCSPX-topsecretclientvalue",
                    "scopes": list(YOUTUBE_SCOPES),
                }
            )

    class _FakeFlow:
        def run_local_server(self, **kwargs: Any) -> _FakeCreds:
            captured_flow_args["kwargs"] = kwargs
            return _FakeCreds()

    def _flow_factory(path: str, *, scopes: list[str]) -> _FakeFlow:
        captured_flow_args["path"] = path
        captured_flow_args["scopes"] = scopes
        return _FakeFlow()

    saved_token = run_oauth_local_flow(cfg, flow_factory=_flow_factory, port=0, open_browser=False)
    assert saved_token.exists()
    assert captured_flow_args["scopes"] == [
        "https://www.googleapis.com/auth/youtube.upload",
        "https://www.googleapis.com/auth/youtube.readonly",
    ]
    assert stat.S_IMODE(saved_token.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(saved_token.stat().st_mode) == 0o600

    # Refresh-token expiry (`invalid_grant`) surfaces actionable message without raw secrets
    class _ExpiredCreds:
        valid = False
        expired = True
        refresh_token = "1//supersecretrefreshtoken"

        def refresh(self, _req: Any) -> None:
            raise RuntimeError("invalid_grant: Token has been expired or revoked. GOCSPX-secret")

    with pytest.raises(YouTubeTokenExpiredError, match="kidstube youtube auth"):
        load_valid_credentials(
            cfg,
            credentials_factory=lambda _p, scopes=None: _ExpiredCreds(),
            request_factory=lambda: object(),
        )

    # Channel identity (whoami) and doctor diagnostics with fake API service
    fake_service = _FakeYouTubeService()
    who = get_authenticated_channel(cfg, service=fake_service)
    assert who["channel_title"] == "Pipo & Friends"
    assert who["matches_expected_channel"] is True

    doc = run_youtube_doctor(cfg, service=fake_service)
    assert doc["healthy"] is True
    assert all(item["ok"] for item in doc["checks"])

    # Secret scrubber & logs must never leak OAuth credentials
    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "GOCSPX-topsecretclientvalue" not in joined_logs
    assert "ya29.supersecretaccesstoken" not in joined_logs
    assert "1//supersecretrefreshtoken" not in joined_logs
    scrubbed = scrub_oauth_secrets(saved_token.read_text(encoding="utf-8"))
    assert "ya29." not in scrubbed and "1//" not in scrubbed and "GOCSPX-" not in scrubbed


def test_youtube_metadata_limits_schedule_and_synthetic_disclosure(tmp_path: Path) -> None:
    cfg = _yt_cfg(tmp_path, contains_synthetic=True)
    future_dt = datetime.now(UTC) + timedelta(days=3)
    long_title = "<Fun> " + ("Amazing Educational Block Adventure " * 5) + ">"
    huge_desc = "Great kids story! " * 400
    many_tags = [f"#KidsTag{i:02d}" for i in range(60)]

    req = prepare_upload_request(
        video_path=str(tmp_path / "missing_ok.mp4"),
        thumbnail_path=None,
        title=long_title,
        description=huge_desc,
        hashtags=many_tags,
        language="en",
        config=cfg,
        scheduled_publish_at=future_dt,
        video_sha256="deadbeef",
    )
    assert len(req.title) <= 100
    assert "<" not in req.title and ">" not in req.title
    assert len(req.description.encode("utf-8")) <= 5000
    assert "#Shorts" in req.description
    assert len(",".join(req.tags)) <= 500
    assert req.category_id == "27"
    assert req.language == "en"
    assert req.privacy_status == "private"
    assert req.self_declared_made_for_kids is True
    assert req.contains_synthetic_media is True
    assert req.api_body["status"]["containsSyntheticMedia"] is True
    assert req.api_body["status"]["selfDeclaredMadeForKids"] is True
    assert req.api_body["status"]["privacyStatus"] == "private"
    assert req.api_body["status"]["publishAt"].endswith("Z")

    # Fallback disclosure sentence added when containsSyntheticMedia=False
    fallback_body = build_videos_insert_body(
        title="Stars",
        description="Learn why stars twinkle.",
        tags=["Stars"],
        language="en",
        category_id="27",
        contains_synthetic_media=False,
    )
    assert fallback_body["status"]["containsSyntheticMedia"] is False
    assert SYNTHETIC_MEDIA_DISCLOSURE_LINE in fallback_body["snippet"]["description"]

    # Enforce strict private + Made-for-Kids + future schedule rejections
    with pytest.raises(ValueError, match="self_declared_made_for_kids"):
        UploadRequest(
            video_path="x.mp4",
            title="Test",
            description="Desc",
            self_declared_made_for_kids=False,
        )
    with pytest.raises(ValueError, match="private"):
        UploadRequest(
            video_path="x.mp4",
            title="Test",
            description="Desc",
            privacy_status="public",
        )
    with pytest.raises(ValueError, match="past"):
        publish_approved_videos(
            config=cfg,
            session=None,  # type: ignore[arg-type]
            schedule_at="2020-01-01T00:00:00Z",
        )


def test_youtube_api_provider_resumable_retries_thumb_soft_fail_and_captions(
    tmp_path: Path,
) -> None:
    mp4 = tmp_path / "short.mp4"
    thumb = tmp_path / "thumb.png"
    srt = tmp_path / "subs.srt"
    mp4.write_bytes(b"fake-mp4-bytes")
    thumb.write_bytes(b"fake-png-bytes")
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello!\n", encoding="utf-8")

    sleeps: list[float] = []
    # Fail twice (503, then network error) -> resume from same session -> progress 50% -> done
    fake_service = _FakeYouTubeService(
        insert_steps=[
            _FakeHttpError(503, '{"error":{"errors":[{"reason":"backendError"}]}}'),
            ConnectionError("temporary socket drop"),
            (_FakeUploadStatus(0.5), None),
            (_FakeUploadStatus(1.0), {"id": "yt_resumed_999"}),
        ],
        thumb_exc=_FakeHttpError(403, '{"error":{"errors":[{"reason":"forbidden"}]}}'),
    )
    cfg = _yt_cfg(tmp_path, enable_captions=False, enable_thumb=True)
    provider = YouTubeAPIProvider(
        cfg,
        service=fake_service,
        media_upload_cls=_FakeMediaUpload,
        http_error_cls=_FakeHttpError,
        sleep_fn=sleeps.append,
    )
    req = prepare_upload_request(
        video_path=str(mp4),
        thumbnail_path=str(thumb),
        title="Resumable Test",
        description="Testing chunk resume",
        hashtags=["#Kids"],
        language="en",
        config=cfg,
        video_sha256="abc123",
    )
    res = provider.upload_video(req)
    assert res.youtube_video_id == "yt_resumed_999"
    assert res.url == "https://www.youtube.com/watch?v=yt_resumed_999"
    assert res.status == "uploaded_private"
    assert res.synthetic_media_flag is True
    assert sleeps == [1.0, 2.0]
    assert provider.last_resumable_uri == "https://upload.example/resumable/abc"
    assert fake_service.insert_req is not None and fake_service.insert_req.calls == 4
    assert fake_service.insert_media.resumable is True
    assert fake_service.insert_media.chunksize == 4 * 1024 * 1024
    # Unverified channel thumbnail error was handled softly without failing the upload
    assert res.thumbnail_uploaded is False
    assert any("phone-verified" in w for w in res.warnings)
    # Captions stay off by default
    assert res.caption_uploaded is False
    assert fake_service.caption_calls == []

    # When caption track upload is explicitly enabled, captions.insert runs cleanly
    cfg_cap = _yt_cfg(tmp_path, enable_captions=True, enable_thumb=True)
    cap_service = _FakeYouTubeService(insert_steps=[(_FakeUploadStatus(1.0), {"id": "yt_cap_1"})])
    provider_cap = YouTubeAPIProvider(
        cfg_cap,
        service=cap_service,
        media_upload_cls=_FakeMediaUpload,
        http_error_cls=_FakeHttpError,
        sleep_fn=lambda _s: None,
    )
    req_cap = req.model_copy(
        update={"enable_caption_track_upload": True, "caption_srt_path": str(srt)}
    )
    res_cap = provider_cap.upload_video(req_cap)
    assert res_cap.caption_uploaded is True
    assert res_cap.thumbnail_uploaded is True
    assert len(cap_service.caption_calls) == 1

    # Non-retriable quotaExceeded fails cleanly without burning retries
    quota_sleeps: list[float] = []
    quota_service = _FakeYouTubeService(
        insert_steps=[_FakeHttpError(403, '{"error":{"errors":[{"reason":"quotaExceeded"}]}}')]
    )
    quota_provider = YouTubeAPIProvider(
        cfg,
        service=quota_service,
        media_upload_cls=_FakeMediaUpload,
        http_error_cls=_FakeHttpError,
        sleep_fn=quota_sleeps.append,
    )
    with pytest.raises(YouTubeUploadError, match="quotaExceeded"):
        quota_provider.upload_video(req)
    assert quota_sleeps == []


def test_publish_guardrails_refusals_idempotency_dry_run_and_schedule(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "phase4_guardrails.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _yt_cfg(tmp_path, db_url=db_url, daily_cap=2)
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)

    with SessionLocal() as session:
        # 1. Mock-made -> refused
        v_mock, _ = _seed_real_video_record(session, tmp_path, tag="mock", llm_provider="mock_llm")
        with pytest.raises(MockVideoError, match="MOCK - test audio/art"):
            publish_approved_videos(config=cfg, session=session, video_id=v_mock.id, dry_run=True)

        # 2. Not approved -> refused
        v_pend, _ = _seed_real_video_record(
            session, tmp_path, tag="pend", review_status="pending_review"
        )
        with pytest.raises(PublishRefusedError, match="Only approved videos"):
            publish_approved_videos(config=cfg, session=session, video_id=v_pend.id, dry_run=True)

        # 3. Safety-flagged not cleared -> refused; clearing allows dry-run!
        v_flag, _ = _seed_real_video_record(
            session, tmp_path, tag="flag", safety_flagged=True, safety_cleared=False
        )
        with pytest.raises(PublishRefusedError, match="safety-flagged and not cleared"):
            publish_approved_videos(config=cfg, session=session, video_id=v_flag.id, dry_run=True)
        set_review_decision(session, v_flag.id, "approved", clear_safety_flag=True)
        dry_flag = publish_approved_videos(
            config=cfg, session=session, video_id=v_flag.id, dry_run=True
        )
        assert dry_flag.dry_run is True and dry_flag.published_count == 0
        assert dry_flag.results[0]["request_body"]["status"]["containsSyntheticMedia"] is True

        # 4. Failed audio check (`silent_voice`) -> refused
        v_silent, _ = _seed_real_video_record(session, tmp_path, tag="silent", line_peak=0.005)
        with pytest.raises(PublishRefusedError, match="silent_voice"):
            publish_approved_videos(
                config=cfg, session=session, video_id=v_silent.id, dry_run=True
            )

        # 5. Duration > 60s -> refused; Non-9:16 -> refused
        v_long, _ = _seed_real_video_record(session, tmp_path, tag="long", duration_sec=62.5)
        with pytest.raises(PublishRefusedError, match="<=60s"):
            publish_approved_videos(config=cfg, session=session, video_id=v_long.id, dry_run=True)

        v_wide, _ = _seed_real_video_record(
            session, tmp_path, tag="wide", width=480, height=270
        )
        with pytest.raises(PublishRefusedError, match="not 9:16"):
            publish_approved_videos(config=cfg, session=session, video_id=v_wide.id, dry_run=True)

        # 6. Good real video -> `--dry-run` uploads nothing, builds exact body, then uploads!
        v_good, u_good = _seed_real_video_record(session, tmp_path, tag="good")
        fake_svc = _FakeYouTubeService()
        provider = YouTubeAPIProvider(
            cfg,
            service=fake_svc,
            media_upload_cls=_FakeMediaUpload,
            http_error_cls=_FakeHttpError,
        )
        dry = publish_approved_videos(
            config=cfg,
            session=session,
            video_id=v_good.id,
            youtube_provider=provider,
            dry_run=True,
        )
        assert dry.published_count == 0
        assert fake_svc.insert_body is None
        assert u_good.uploaded_at is None

        # Scheduled private upload persists DB columns & refuses duplicate re-upload (idempotent)
        sched_ts = (datetime.now(UTC) + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        pub_res = publish_approved_videos(
            config=cfg,
            session=session,
            video_id=v_good.id,
            youtube_provider=provider,
            schedule_at=sched_ts,
        )
        assert pub_res.published_count == 1
        session.refresh(u_good)
        assert u_good.youtube_video_id == "yt_abc_123"
        assert u_good.url == "https://www.youtube.com/watch?v=yt_abc_123"
        assert u_good.privacy_status == "private"
        assert u_good.publish_at is not None
        assert u_good.made_for_kids is True
        assert u_good.synthetic_media_flag is True
        assert u_good.request_hash

        # Re-upload by same video_id -> refused
        with pytest.raises(PublishRefusedError, match="already uploaded"):
            publish_approved_videos(
                config=cfg, session=session, video_id=v_good.id, youtube_provider=provider
            )

        # Separate video row pointing to identical MP4 content bytes -> refused by hash check!
        v_dup, _ = _seed_real_video_record(
            session,
            tmp_path,
            tag="dup",
            copy_mp4_from=Path(v_good.video_path),
        )
        with pytest.raises(PublishRefusedError, match="content hash already uploaded"):
            publish_approved_videos(
                config=cfg, session=session, video_id=v_dup.id, youtube_provider=provider
            )

        # Daily upload cap (cap=2): upload #2 succeeds, #3 refused
        fake_svc2 = _FakeYouTubeService(
            insert_steps=[(_FakeUploadStatus(1.0), {"id": "yt_second_456"})]
        )
        provider2 = YouTubeAPIProvider(
            cfg,
            service=fake_svc2,
            media_upload_cls=_FakeMediaUpload,
            http_error_cls=_FakeHttpError,
        )
        res2 = publish_approved_videos(
            config=cfg, session=session, video_id=v_flag.id, youtube_provider=provider2
        )
        assert res2.published_count == 1

        v_third, _ = _seed_real_video_record(session, tmp_path, tag="third")
        with pytest.raises(PublishRefusedError, match="Daily upload cap reached"):
            publish_approved_videos(
                config=cfg, session=session, video_id=v_third.id, youtube_provider=provider2
            )

        # Review queue & `/review` API expose upload badges cleanly
        q_items = list_review_items(session)
        good_item = next(i for i in q_items if i["video_id"] == v_good.id)
        assert good_item["upload_status"] == "scheduled"
        assert good_item["youtube_video_id"] == "yt_abc_123"
        assert good_item["safety_cleared"] is False

    app = create_app(config=cfg)
    with TestClient(app) as client:
        html_text = client.get("/review").text
        assert "YT: Scheduled" in html_text or "upload-sched" in html_text
        assert "clear-flag-" in html_text

    assert isinstance(build_providers(cfg).youtube, YouTubeAPIProvider)
    _ = capsys.readouterr()


def test_init_db_upgrades_legacy_uploads_table_and_cli_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "legacy.db"
    # Create an older Phase-3 `uploads` schema lacking Phase-4 columns
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE topics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic_key VARCHAR(128) UNIQUE,
            title VARCHAR(256),
            theme TEXT,
            format_id VARCHAR(64),
            category VARCHAR(32),
            source VARCHAR(64),
            language VARCHAR(16),
            score FLOAT,
            status VARCHAR(32),
            metadata_json JSON,
            created_at DATETIME
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE scripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic_id INTEGER,
            title VARCHAR(256),
            format_id VARCHAR(64),
            language VARCHAR(16),
            hook TEXT,
            hook_type VARCHAR(64),
            scenes_json JSON,
            lesson_or_fact TEXT,
            description TEXT,
            hashtags_json JSON,
            prompt_used TEXT,
            provider_name VARCHAR(64),
            attempt_number INTEGER,
            spoken_word_count INTEGER,
            estimated_duration_sec FLOAT,
            status VARCHAR(32),
            created_at DATETIME
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id VARCHAR(64) UNIQUE,
            script_id INTEGER,
            title VARCHAR(256),
            format_id VARCHAR(64),
            language VARCHAR(16),
            video_path TEXT,
            thumbnail_path TEXT,
            combined_audio_path TEXT,
            duration_sec FLOAT,
            width INTEGER,
            height INTEGER,
            fps INTEGER,
            status VARCHAR(32),
            created_at DATETIME
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER,
            provider_name VARCHAR(64),
            external_video_id VARCHAR(128),
            privacy_status VARCHAR(32),
            self_declared_made_for_kids BOOLEAN,
            publish_mode VARCHAR(32),
            review_status VARCHAR(32),
            scheduled_for DATETIME,
            uploaded_at DATETIME,
            metadata_json JSON,
            created_at DATETIME
        )
        """
    )
    conn.execute(
        "INSERT INTO uploads (id, video_id, provider_name, external_video_id, privacy_status, "
        "self_declared_made_for_kids, publish_mode, review_status, metadata_json, created_at) "
        "VALUES (1, 1, 'mock', 'legacy_id_1', 'private', 1, 'review_required', 'approved', "
        "'{}', '2026-12-16')"
    )
    conn.commit()
    conn.close()

    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as session:
        migrated = session.scalar(select(Upload).where(Upload.id == 1))
        assert migrated is not None
        assert migrated.youtube_video_id == "legacy_id_1"
        assert migrated.made_for_kids is True
        assert migrated.synthetic_media_flag is True
        assert migrated.safety_cleared is False

    # Test CLI publish --dry-run on a fresh DB via env overrides
    cli_db = tmp_path / "cli_dry.db"
    cli_url = f"sqlite:///{cli_db.as_posix()}"
    cli_engine = create_db_engine(cli_url)
    init_db(cli_engine)
    CliSession = create_session_factory(cli_engine)
    with CliSession() as session:
        v_cli, _ = _seed_real_video_record(session, tmp_path, tag="cli")

    monkeypatch.setenv("DATABASE_URL", cli_url)
    monkeypatch.setenv("YOUTUBE_PROVIDER", "youtube_api")
    _ = capsys.readouterr()
    rc = cli_main(["publish", "--video-id", str(v_cli.id), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["published_count"] == 0
    assert out["results"][0]["request_body"]["status"]["privacyStatus"] == "private"
    assert out["results"][0]["request_body"]["status"]["containsSyntheticMedia"] is True

    # Also test `kidstube youtube whoami|doctor|status` CLI commands offline with fake service
    import app.cli as cli_mod
    import app.providers.youtube_api as yt_api_mod
    import app.publish.youtube_auth as yt_auth_mod

    cred_dir = tmp_path / "ext_creds"
    cred_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(cred_dir, 0o700)
    sec_p = cred_dir / "client_secret.json"
    tok_p = cred_dir / "token.json"
    sec_p.write_text('{"installed":{"client_id":"1"}}', encoding="utf-8")
    tok_p.write_text('{"token":"x","refresh_token":"r"}', encoding="utf-8")
    os.chmod(sec_p, 0o600)
    os.chmod(tok_p, 0o600)
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRETS_FILE", str(sec_p))
    monkeypatch.setenv("YOUTUBE_TOKEN_FILE", str(tok_p))

    fake_svc = _FakeYouTubeService()
    monkeypatch.setattr(yt_auth_mod, "build_youtube_service", lambda _c, **_k: fake_svc)
    monkeypatch.setattr(yt_api_mod, "build_youtube_service", lambda _c, **_k: fake_svc)

    _ = capsys.readouterr()
    assert cli_main(["youtube", "whoami", "--json"]) == 0
    who_out = json.loads(capsys.readouterr().out)
    assert who_out["channel_title"] == "Pipo & Friends"

    assert cli_main(["youtube", "status", "--json"]) == 0
    _ = capsys.readouterr()

    # Verify token-expiry message surfaces cleanly as exit code 1 without traceback
    def _raise_expired(*_a: Any, **_k: Any) -> Any:
        raise YouTubeTokenExpiredError("Expired refresh token. Re-run `kidstube youtube auth`.")

    monkeypatch.setattr(cli_mod, "get_authenticated_channel", _raise_expired)
    assert cli_main(["youtube", "whoami"]) == 1
    err_text = capsys.readouterr().err
    assert "kidstube youtube auth" in err_text


def test_explicit_public_publish_opt_in_and_guardrails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    future_dt = datetime.now(UTC) + timedelta(days=1)
    # Combining explicit allow_explicit_public with scheduled publishAt is rejected
    with pytest.raises(ValueError, match="Scheduled uploads"):
        UploadRequest(
            video_path="x.mp4",
            title="Scheduled Test",
            description="Desc",
            privacy_status="public",
            allow_explicit_public=True,
            scheduled_publish_at=future_dt,
        )

    db_path = tmp_path / "phase4_explicit_public.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _yt_cfg(tmp_path, db_url=db_url, daily_cap=1)
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)

    with SessionLocal() as session:
        v1, u1 = _seed_real_video_record(session, tmp_path, tag="good")
        v2, u2 = _seed_real_video_record(session, tmp_path, tag="third")

        # Cannot combine --public with --schedule
        with pytest.raises(PublishRefusedError, match="Cannot combine --public"):
            publish_approved_videos(
                config=cfg,
                session=session,
                video_id=v1.id,
                public=True,
                schedule_at=future_dt,
                dry_run=True,
            )

        # CLI --public dry-run keeps Made-for-Kids and AI disclosure enabled
        monkeypatch.setenv("DATABASE_URL", db_url)
        monkeypatch.setenv("YOUTUBE_PROVIDER", "youtube_api")
        _ = capsys.readouterr()
        assert cli_main(["publish", "--video-id", str(v1.id), "--public", "--dry-run"]) == 0
        dry_out = json.loads(capsys.readouterr().out)
        assert dry_out["results"][0]["privacy_status"] == "public"
        assert dry_out["results"][0]["request_body"]["status"] == {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": True,
            "containsSyntheticMedia": True,
        }

        # Real upload with public=True + daily_cap_override persists uploaded_public badge
        fake_svc_1 = _FakeYouTubeService(
            insert_steps=[(_FakeUploadStatus(1.0), {"id": "yt_pub_1"})]
        )
        prov_1 = YouTubeAPIProvider(
            cfg,
            service=fake_svc_1,
            media_upload_cls=_FakeMediaUpload,
            http_error_cls=_FakeHttpError,
        )
        res_1 = publish_approved_videos(
            config=cfg,
            session=session,
            video_id=v1.id,
            youtube_provider=prov_1,
            public=True,
        )
        assert res_1.published_count == 1
        assert res_1.results[0]["status"] == "uploaded_public"
        assert fake_svc_1.insert_body is not None
        assert fake_svc_1.insert_body["status"]["privacyStatus"] == "public"

        # Default cap=1 blocks v2 unless explicit daily_cap_override=2 is supplied
        with pytest.raises(PublishRefusedError, match="Daily upload cap reached"):
            publish_approved_videos(
                config=cfg, session=session, video_id=v2.id, youtube_provider=prov_1, public=True
            )
        fake_svc_2 = _FakeYouTubeService(
            insert_steps=[(_FakeUploadStatus(1.0), {"id": "yt_pub_2"})]
        )
        prov_2 = YouTubeAPIProvider(
            cfg,
            service=fake_svc_2,
            media_upload_cls=_FakeMediaUpload,
            http_error_cls=_FakeHttpError,
        )
        res_2 = publish_approved_videos(
            config=cfg,
            session=session,
            video_id=v2.id,
            youtube_provider=prov_2,
            public=True,
            daily_cap_override=2,
        )
        assert res_2.published_count == 1
        session.refresh(u1)
        session.refresh(u2)
        assert u1.privacy_status == "public"
        assert u2.privacy_status == "public"
        q_items = list_review_items(session)
        v1_item = next(i for i in q_items if i["video_id"] == v1.id)
        assert v1_item["upload_status"] == "uploaded_public"
