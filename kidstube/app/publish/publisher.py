"""Publish guardrails, dry-run inspection, idempotency checks, and YouTube upload runner."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import ContentAttribute, RenderJob, SafetyResult, Script, Upload, Video
from app.providers.base import YouTubeProvider
from app.providers.factory import build_providers
from app.publish.review_queue import (
    MOCK_BADGE_LABEL,
    MockVideoError,
    mock_provider_reasons,
    resolve_video_providers,
)
from app.publish.youtube_auth import count_uploads_today_utc, scrub_oauth_secrets
from app.publish.youtube_metadata import (
    compute_file_sha256,
    parse_schedule_utc,
    prepare_upload_request,
)
from app.render.audio_metrics import (
    measure_media_audio_stats,
    measure_wav_stats,
    probe_audio_stream,
)
from app.render.ffmpeg_renderer import probe_video_metadata
from app.schemas.pipeline import PublishBatchSummary, UploadRequest

logger = get_logger(__name__)

_MIN_AUDIO_PEAK = 0.02
_MIN_AUDIO_RMS = 0.003
_MIN_MP4_MEAN_VOL_DB = -55.0
_SHORTS_ASPECT_RATIO = 9.0 / 16.0


class PublishRefusedError(ValueError):
    """Raised when a video violates safety, approval, media, quota, or idempotency guardrails."""


def build_safe_upload_request(
    video_path: str,
    thumbnail_path: str | None,
    title: str,
    description: str,
    hashtags: list[str],
    language: str,
    config: ConfigBundle,
    *,
    privacy_status: str = "private",
    allow_public: bool = False,
    scheduled_publish_at: datetime | None = None,
    video_sha256: str | None = None,
) -> UploadRequest:
    """Build a normalized YouTube upload payload enforcing Private + Made-for-Kids defaults."""
    return prepare_upload_request(
        video_path=video_path,
        thumbnail_path=thumbnail_path,
        title=title,
        description=description,
        hashtags=hashtags,
        language=language,
        config=config,
        privacy_status=privacy_status,
        allow_public=allow_public,
        scheduled_publish_at=scheduled_publish_at,
        video_sha256=video_sha256,
    )


def _check_safety_clearance(session: Session, video: Video, upload: Upload) -> None:
    safety_rows = session.scalars(
        select(SafetyResult).where(
            or_(
                SafetyResult.video_id == video.id,
                SafetyResult.script_id == video.script_id,
            )
        )
    ).all()
    failed = [row for row in safety_rows if not row.passed]
    if failed:
        reasons = "; ".join(r for row in failed for r in (row.reasons_json or ["safety_failed"]))
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id} ('{video.title}'): "
            f"failed safety check ({reasons})."
        )
    flagged = [row for row in safety_rows if row.flagged_for_review]
    if flagged and not upload.safety_cleared:
        reasons = "; ".join(
            r for row in flagged for r in (row.reasons_json or ["flagged_for_review"])
        )
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id} ('{video.title}'): "
            f"safety-flagged and not cleared ({reasons}). "
            f"Approve with `kidstube review --approve {video.id} --clear-safety-flag` "
            "or tick the safety clearance box in `/review`."
        )


def _verify_media_and_audio(
    session: Session,
    video: Video,
    upload: Upload,
    config: ConfigBundle,
) -> None:
    mp4_path = Path(video.video_path)
    if not mp4_path.exists():
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: MP4 file missing at '{mp4_path}'."
        )

    meta = upload.metadata_json if isinstance(upload.metadata_json, dict) else {}
    if meta.get("verify_passed") is False:
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: marked verify_passed=False in metadata."
        )

    render_job = session.scalar(
        select(RenderJob).where(RenderJob.video_id == video.id).order_by(RenderJob.id.desc())
    )
    if render_job is not None and (render_job.status != "completed" or render_job.error_message):
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: render job failed "
            f"(status={render_job.status}, err={render_job.error_message})."
        )

    try:
        v_meta = probe_video_metadata(mp4_path)
        a_stream = probe_audio_stream(mp4_path)
        mp4_stats = measure_media_audio_stats(mp4_path)
    except Exception as exc:
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: media/audio probe failed ({exc})."
        ) from exc

    probed_duration = float((v_meta.get("format") or {}).get("duration") or video.duration_sec)
    if probed_duration <= 0.0 or probed_duration > 60.0 or video.duration_sec > 60.0:
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: duration {probed_duration:.2f}s "
            f"must be >0s and <=60s for YouTube Shorts."
        )

    v_streams = [
        s
        for s in v_meta.get("streams", [])
        if isinstance(s, dict) and s.get("codec_type") == "video"
    ]
    vw = int(v_streams[0].get("width", 0)) if v_streams else int(video.width)
    vh = int(v_streams[0].get("height", 0)) if v_streams else int(video.height)
    if vw <= 0 or vh <= 0 or vh <= vw or abs((vw / vh) - _SHORTS_ASPECT_RATIO) > 0.02:
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: resolution {vw}x{vh} is not 9:16 portrait."
        )

    if not a_stream or not a_stream.get("codec_name"):
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: MP4 has no audio stream."
        )

    mean_vol = float(mp4_stats.get("mean_volume_db", -120.0))
    if mean_vol <= _MIN_MP4_MEAN_VOL_DB:
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id}: MP4 audio mix is silent "
            f"(mean_volume={mean_vol:.1f} dB)."
        )

    # When batch audio_debug artifacts exist alongside fetched MP4s, enforce full audio guardrails
    debug_candidates = []
    if meta.get("audio_debug_dir"):
        debug_candidates.append(Path(str(meta["audio_debug_dir"])))
    debug_candidates.append(mp4_path.parent / "audio_debug" / mp4_path.stem)

    debug_dir = next((d for d in debug_candidates if d.is_dir()), None)
    if debug_dir is not None:
        voice_wav = debug_dir / "voice.wav"
        bgm_wav = debug_dir / "bgm.wav"
        report_json = debug_dir / "audio_report.json"
        if not (voice_wav.exists() and bgm_wav.exists() and report_json.exists()):
            raise PublishRefusedError(
                f"Refusing to publish video id {video.id}: incomplete audio_debug in '{debug_dir}'."
            )
        report_data = json.loads(report_json.read_text(encoding="utf-8"))
        line_metrics = list(report_data.get("line_metrics") or [])
        if not line_metrics:
            raise PublishRefusedError(
                f"Refusing to publish video id {video.id}: audio_report.json has 0 spoken lines."
            )
        for m in line_metrics:
            pk = float(m.get("peak", 0.0))
            rms = float(m.get("rms", 0.0))
            if pk < _MIN_AUDIO_PEAK or rms < _MIN_AUDIO_RMS:
                raise PublishRefusedError(
                    f"Refusing to publish video id {video.id}: [silent_voice] line peak={pk:.4f}, "
                    f"rms={rms:.5f} failed audio check."
                )
        v_stats = measure_wav_stats(voice_wav)
        b_stats = measure_wav_stats(bgm_wav)
        speech_db = v_stats.active_rms_db if v_stats.active_rms_db is not None else v_stats.rms_db
        diff_db = speech_db - b_stats.rms_db
        min_delta = float(config.settings.render.min_voice_over_bgm_db)
        if diff_db < min_delta:
            raise PublishRefusedError(
                f"Refusing to publish video id {video.id}: [voice_inaudible] speech_over_bgm="
                f"{diff_db:.2f}dB < {min_delta:.1f}dB."
            )


def _check_idempotency(
    session: Session,
    video: Video,
    upload: Upload,
    *,
    video_sha256: str,
    request_hash: str,
) -> None:
    existing_yt = upload.youtube_video_id or upload.external_video_id
    if existing_yt or upload.uploaded_at is not None:
        fallback_url = f"https://www.youtube.com/watch?v={existing_yt}" if existing_yt else ""
        url = upload.url or fallback_url
        raise PublishRefusedError(
            f"Refusing duplicate upload for video id {video.id} ('{video.title}'): "
            f"already uploaded (youtube_video_id={existing_yt}, url={url})."
        )

    other_uploaded = session.scalars(
        select(Upload).where(
            or_(
                Upload.youtube_video_id.is_not(None),
                Upload.external_video_id.is_not(None),
                Upload.uploaded_at.is_not(None),
            )
        )
    ).all()
    for row in other_uploaded:
        other_sha = (
            row.metadata_json.get("video_sha256")
            if isinstance(row.metadata_json, dict)
            else None
        )
        if row.request_hash == request_hash or (other_sha and other_sha == video_sha256):
            dup_id = row.youtube_video_id or row.external_video_id
            raise PublishRefusedError(
                f"Refusing duplicate content upload for video id {video.id} ('{video.title}'): "
                f"content hash already uploaded in Upload #{row.id} (video_id={row.video_id}, "
                f"youtube_video_id={dup_id})."
            )


def _enforce_single_video_guardrails(
    session: Session,
    video: Video,
    upload: Upload,
    config: ConfigBundle,
    *,
    public: bool = False,
    scheduled_dt: datetime | None,
) -> tuple[UploadRequest, str]:
    providers = resolve_video_providers(session, video, upload)
    mock_reasons = mock_provider_reasons(providers)
    if mock_reasons:
        raise MockVideoError(
            f"Refusing to publish video id {video.id} ('{video.title}'): "
            f"{MOCK_BADGE_LABEL} ({', '.join(mock_reasons)}). "
            "Mock-made videos cannot be approved or published."
        )

    if upload.review_status != "approved":
        raise PublishRefusedError(
            f"Refusing to publish video id {video.id} has review_status='{upload.review_status}'. "
            "Only approved videos can be published."
        )

    _check_safety_clearance(session, video, upload)
    _verify_media_and_audio(session, video, upload, config)

    video_sha256 = compute_file_sha256(Path(video.video_path))
    script = session.get(Script, video.script_id)
    request = build_safe_upload_request(
        video_path=video.video_path,
        thumbnail_path=video.thumbnail_path,
        title=video.title,
        description=script.description if script else video.title,
        hashtags=script.hashtags_json if script else ["#PipoAndFriends", "#Shorts"],
        language=video.language,
        config=config,
        privacy_status="public" if public else "private",
        allow_public=public,
        scheduled_publish_at=scheduled_dt,
        video_sha256=video_sha256,
    )
    _check_idempotency(
        session,
        video,
        upload,
        video_sha256=video_sha256,
        request_hash=request.request_hash,
    )
    return request, video_sha256


def publish_approved_videos(
    config: ConfigBundle,
    session: Session,
    video_id: int | None = None,
    youtube_provider: YouTubeProvider | None = None,
    *,
    dry_run: bool = False,
    schedule_at: str | datetime | None = None,
    public: bool = False,
    daily_cap_override: int | None = None,
) -> PublishBatchSummary:
    """Validate every guardrail and upload approved videos (or print exact body in `--dry-run`)."""
    scheduled_dt: datetime | None = None
    if isinstance(schedule_at, str):
        scheduled_dt = parse_schedule_utc(schedule_at)
    elif isinstance(schedule_at, datetime):
        scheduled_dt = parse_schedule_utc(schedule_at.isoformat())

    if public and scheduled_dt is not None:
        raise PublishRefusedError(
            "Cannot combine --public with --schedule; scheduled uploads stay 'private' "
            "until publishAt."
        )

    if not config.settings.publish.self_declared_made_for_kids:
        raise PublishRefusedError("selfDeclaredMadeForKids must be True.")
    if config.settings.publish.default_privacy_status != "private":
        raise PublishRefusedError("default_privacy_status must stay 'private'.")

    yt: YouTubeProvider | None = None
    if not dry_run:
        yt = youtube_provider or build_providers(config).youtube

    if video_id is not None:
        upload = session.scalar(select(Upload).where(Upload.video_id == video_id))
        if upload is None:
            raise PublishRefusedError(
                f"Video id {video_id} is not in the review queue. Run `review` first."
            )
        targets = [upload]
    else:
        targets = list(
            session.scalars(
                select(Upload)
                .where(Upload.review_status == "approved")
                .where(Upload.uploaded_at.is_(None))
                .where(Upload.youtube_video_id.is_(None))
                .where(Upload.external_video_id.is_(None))
                .order_by(Upload.id.asc())
            ).all()
        )

    daily_cap = (
        max(1, int(daily_cap_override))
        if daily_cap_override is not None
        else config.settings.publish.daily_upload_cap
    )
    used_today = count_uploads_today_utc(session)
    results: list[dict[str, Any]] = []
    published_count = 0

    for upload in targets:
        video = session.get(Video, upload.video_id)
        if video is None:
            continue

        if used_today + published_count >= daily_cap:
            msg = (
                f"Daily upload cap reached ({used_today + published_count}/{daily_cap} today UTC). "
                "Stopping further uploads to protect YouTube quota."
            )
            if video_id is not None:
                raise PublishRefusedError(msg)
            logger.warning("%s", msg)
            break

        request, video_sha256 = _enforce_single_video_guardrails(
            session,
            video,
            upload,
            config,
            public=public,
            scheduled_dt=scheduled_dt,
        )

        if dry_run:
            results.append(
                {
                    "video_id": video.id,
                    "title": request.title,
                    "status": "dry_run",
                    "privacy_status": request.privacy_status,
                    "self_declared_made_for_kids": request.self_declared_made_for_kids,
                    "contains_synthetic_media": request.contains_synthetic_media,
                    "publish_at": (
                        scheduled_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if scheduled_dt else None
                    ),
                    "request_hash": request.request_hash,
                    "video_sha256": video_sha256,
                    "thumbnail_path": (
                        request.thumbnail_path if request.enable_thumbnail_upload else None
                    ),
                    "caption_track_enabled": request.enable_caption_track_upload,
                    "request_body": request.api_body,
                    "provider": config.effective_youtube_provider,
                }
            )
            continue

        assert yt is not None
        try:
            res = yt.upload_video(request)
        except Exception as exc:
            err_text = scrub_oauth_secrets(str(exc))
            upload.error = err_text
            upload.request_hash = request.request_hash
            meta = dict(upload.metadata_json or {})
            meta["last_upload_status"] = "failed"
            upload.metadata_json = meta
            session.commit()
            raise

        yt_vid = res.youtube_video_id or res.external_video_id
        vid_url = res.url or (f"https://www.youtube.com/watch?v={yt_vid}" if yt_vid else None)

        upload.provider_name = res.provider_name
        upload.privacy_status = res.privacy_status
        upload.self_declared_made_for_kids = res.self_declared_made_for_kids
        upload.made_for_kids = res.self_declared_made_for_kids
        upload.synthetic_media_flag = res.synthetic_media_flag
        upload.request_hash = res.request_hash or request.request_hash
        upload.error = None
        if scheduled_dt is not None:
            upload.publish_at = scheduled_dt
            upload.scheduled_for = scheduled_dt

        if res.status in {"uploaded_private", "uploaded_public", "scheduled"} and yt_vid:
            upload.youtube_video_id = yt_vid
            upload.external_video_id = yt_vid
            upload.url = vid_url
            now_utc = datetime.now(UTC)
            upload.uploaded_at = now_utc
            attr_row = session.scalar(
                select(ContentAttribute).where(ContentAttribute.video_id == video.id)
            )
            if attr_row is not None:
                attr_row.posting_hour_utc = (scheduled_dt or now_utc).hour
            published_count += 1

        meta = dict(upload.metadata_json or {})
        meta["last_upload_status"] = res.status
        meta["video_sha256"] = video_sha256
        if res.warnings:
            meta["upload_warnings"] = res.warnings
        upload.metadata_json = meta
        session.commit()

        logger.info(
            "Publish video_id=%d title='%s' -> status=%s youtube_id=%s privacy=%s made_for_kids=%s",
            video.id,
            request.title,
            res.status,
            yt_vid,
            res.privacy_status,
            res.self_declared_made_for_kids,
        )
        results.append(
            {
                "video_id": video.id,
                "title": request.title,
                "status": res.status,
                "privacy_status": res.privacy_status,
                "self_declared_made_for_kids": res.self_declared_made_for_kids,
                "synthetic_media_flag": res.synthetic_media_flag,
                "publish_at": (
                    scheduled_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if scheduled_dt else None
                ),
                "youtube_video_id": yt_vid,
                "external_video_id": yt_vid,
                "url": vid_url,
                "request_hash": upload.request_hash,
                "thumbnail_uploaded": res.thumbnail_uploaded,
                "warnings": res.warnings,
                "provider": res.provider_name,
            }
        )

    return PublishBatchSummary(
        attempted_count=len(results),
        published_count=published_count,
        dry_run=dry_run,
        results=results,
    )
