"""Lightweight Mac review queue operations, mock provenance checks, and mock cleanup."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.db.models import (
    ContentAttribute,
    Metric,
    RenderJob,
    SafetyResult,
    Script,
    Topic,
    Upload,
    Video,
)
from app.schemas.pipeline import MockPurgeSummary, ReviewDecisionResult

MOCK_BADGE_LABEL = "MOCK - test audio/art"
_CONTENT_PROVIDER_KEYS = ("llm", "tts", "image", "render")


class MockVideoError(ValueError):
    """Raised when attempting to approve or publish a mock-generated video."""


def resolve_video_providers(
    session: Session,
    video: Video,
    upload: Upload | None = None,
) -> dict[str, str]:
    """Resolve llm/tts/image/render providers that produced a Video across DB records."""
    script = session.get(Script, video.script_id)
    render_job = session.scalar(
        select(RenderJob).where(RenderJob.video_id == video.id).order_by(RenderJob.id.desc())
    )
    attr = session.scalar(select(ContentAttribute).where(ContentAttribute.video_id == video.id))

    resolved: dict[str, str] = {}
    if upload and isinstance(upload.metadata_json, dict):
        meta_providers = upload.metadata_json.get("providers")
        if isinstance(meta_providers, dict):
            for key in _CONTENT_PROVIDER_KEYS:
                val = str(meta_providers.get(key, "") or "").strip()
                if val:
                    resolved[key] = val

    if attr and isinstance(attr.extra_tags_json, dict):
        tag_providers = attr.extra_tags_json.get("providers")
        if isinstance(tag_providers, dict):
            for key in _CONTENT_PROVIDER_KEYS:
                if key not in resolved:
                    val = str(tag_providers.get(key, "") or "").strip()
                    if val:
                        resolved[key] = val

    if "llm" not in resolved and script is not None and script.provider_name:
        resolved["llm"] = str(script.provider_name).strip()
    if "tts" not in resolved:
        if render_job is not None and render_job.tts_provider:
            resolved["tts"] = str(render_job.tts_provider).strip()
        elif attr is not None and attr.voice_profile:
            resolved["tts"] = str(attr.voice_profile).strip()
    if "image" not in resolved and render_job is not None and render_job.image_provider:
        resolved["image"] = str(render_job.image_provider).strip()
    if "render" not in resolved:
        resolved["render"] = "ffmpeg"

    return {key: resolved.get(key, "unknown") for key in _CONTENT_PROVIDER_KEYS}


def mock_provider_reasons(providers: Mapping[str, str]) -> list[str]:
    """Return any content provider fields (`llm`/`tts`/`image`/`render`) marked as mock."""
    reasons: list[str] = []
    for key in _CONTENT_PROVIDER_KEYS:
        val = str(providers.get(key, "") or "").strip()
        if "mock" in val.lower():
            reasons.append(f"{key}={val}")
    return reasons


def is_mock_video(providers: Mapping[str, str]) -> bool:
    """True when any of llm/tts/image/render came from a mock/test provider."""
    return bool(mock_provider_reasons(providers))


def ensure_upload_record(session: Session, video: Video) -> Upload:
    """Return an existing Upload row for a video or create a pending_review row."""
    upload = session.scalar(select(Upload).where(Upload.video_id == video.id))
    if upload is None:
        upload = Upload(
            video_id=video.id,
            provider_name="mock",
            privacy_status="private",
            self_declared_made_for_kids=True,
            made_for_kids=True,
            synthetic_media_flag=True,
            publish_mode="review_required",
            review_status="pending_review",
            safety_cleared=False,
            metadata_json={},
        )
        session.add(upload)
        session.flush()
    return upload


def _derive_upload_status(upload: Upload) -> str:
    yt_id = upload.youtube_video_id or upload.external_video_id
    if upload.error and not yt_id and upload.uploaded_at is None:
        return "error"
    if yt_id or upload.uploaded_at is not None:
        if upload.publish_at is not None or upload.scheduled_for is not None:
            return "scheduled"
        if upload.privacy_status == "public":
            return "uploaded_public"
        return "uploaded_private"
    meta = upload.metadata_json if isinstance(upload.metadata_json, dict) else {}
    if meta.get("last_upload_status") == "skipped_phase_1":
        return "mock_skipped"
    return "not_uploaded"


def list_review_items(
    session: Session, status_filter: str | None = None
) -> list[dict[str, Any]]:
    """Return all videos in the review queue with provider, safety, and upload badges."""
    videos = session.scalars(select(Video).order_by(Video.id.desc())).all()
    items: list[dict[str, Any]] = []
    for video in videos:
        upload = ensure_upload_record(session, video)
        if status_filter and upload.review_status != status_filter:
            continue
        script = session.get(Script, video.script_id)
        safety_rows = session.scalars(
            select(SafetyResult).where(
                or_(
                    SafetyResult.video_id == video.id,
                    SafetyResult.script_id == video.script_id,
                )
            )
        ).all()
        safety_flagged = any(row.flagged_for_review or not row.passed for row in safety_rows)
        safety_reasons: list[str] = []
        for row in safety_rows:
            for reason in row.reasons_json or []:
                if reason not in safety_reasons:
                    safety_reasons.append(reason)

        providers = resolve_video_providers(session, video, upload)
        mock_reasons = mock_provider_reasons(providers)
        is_mock = bool(mock_reasons)
        yt_id = upload.youtube_video_id or upload.external_video_id
        pub_at = upload.publish_at or upload.scheduled_for

        items.append(
            {
                "video_id": video.id,
                "run_id": video.run_id,
                "title": video.title,
                "format_id": video.format_id,
                "language": video.language,
                "duration_sec": video.duration_sec,
                "video_path": video.video_path,
                "thumbnail_path": video.thumbnail_path,
                "review_status": upload.review_status,
                "privacy_status": upload.privacy_status,
                "made_for_kids": bool(upload.made_for_kids and upload.self_declared_made_for_kids),
                "synthetic_media_flag": bool(upload.synthetic_media_flag),
                "external_video_id": yt_id,
                "youtube_video_id": yt_id,
                "upload_url": (
                    upload.url
                    or (f"https://www.youtube.com/watch?v={yt_id}" if yt_id else None)
                ),
                "upload_status": _derive_upload_status(upload),
                "publish_at": pub_at.isoformat() if pub_at is not None else None,
                "uploaded_at": upload.uploaded_at.isoformat() if upload.uploaded_at else None,
                "upload_error": upload.error,
                "safety_cleared": bool(upload.safety_cleared),
                "providers": providers,
                "is_mock": is_mock,
                "mock_reasons": mock_reasons,
                "mock_badge_label": MOCK_BADGE_LABEL if is_mock else "",
                "safety_flagged": safety_flagged,
                "safety_reasons": safety_reasons,
                "lesson_or_fact": script.lesson_or_fact if script else "",
                "description": script.description if script else "",
                "hashtags": script.hashtags_json if script else [],
                "created_at": video.created_at.isoformat(),
            }
        )
    session.commit()
    return items


def set_review_decision(
    session: Session,
    video_id: int,
    decision: Literal["approved", "rejected"],
    notes: str = "",
    *,
    clear_safety_flag: bool = False,
) -> ReviewDecisionResult:
    """Mark a video as approved or rejected; refuses approval on mock-made videos."""
    video = session.get(Video, video_id)
    if video is None:
        raise ValueError(f"Video id {video_id} not found.")

    upload = ensure_upload_record(session, video)
    if decision == "approved":
        providers = resolve_video_providers(session, video, upload)
        mock_reasons = mock_provider_reasons(providers)
        if mock_reasons:
            raise MockVideoError(
                f"Cannot approve video id {video_id} ('{video.title}'): {MOCK_BADGE_LABEL} "
                f"({', '.join(mock_reasons)}). Mock-made videos cannot be approved or published."
            )

    upload.review_status = decision
    if clear_safety_flag and decision == "approved":
        upload.safety_cleared = True
    elif decision == "rejected":
        upload.safety_cleared = False

    meta = dict(upload.metadata_json or {})
    if notes:
        meta["review_notes"] = notes
    if clear_safety_flag and decision == "approved":
        meta["safety_cleared"] = True
    upload.metadata_json = meta
    session.commit()

    return ReviewDecisionResult(
        video_id=video.id,
        run_id=video.run_id,
        title=video.title,
        review_status=decision,
        safety_cleared=bool(upload.safety_cleared),
        notes=notes,
    )


def clear_video_safety_flag(
    session: Session,
    video_id: int,
    *,
    notes: str = "",
) -> ReviewDecisionResult:
    """Explicitly mark a video's review-queue safety flag as cleared by human review."""
    video = session.get(Video, video_id)
    if video is None:
        raise ValueError(f"Video id {video_id} not found.")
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
        raise ValueError(
            f"Cannot clear safety flag for video id {video_id}: hard safety check failed "
            f"({'; '.join(r for row in failed for r in (row.reasons_json or []))})."
        )

    upload = ensure_upload_record(session, video)
    upload.safety_cleared = True
    meta = dict(upload.metadata_json or {})
    meta["safety_cleared"] = True
    if notes:
        meta["safety_clear_notes"] = notes
    upload.metadata_json = meta
    session.commit()

    return ReviewDecisionResult(
        video_id=video.id,
        run_id=video.run_id,
        title=video.title,
        review_status=upload.review_status,  # type: ignore[arg-type]
        safety_cleared=True,
        notes=notes,
    )


def find_mock_videos(
    session: Session,
) -> list[tuple[Video, dict[str, str], list[str]]]:
    """Identify all mock-generated Video rows in the database cleanly without mutating rows."""
    videos = session.scalars(select(Video).order_by(Video.id.asc())).all()
    matches: list[tuple[Video, dict[str, str], list[str]]] = []
    for video in videos:
        upload = session.scalar(select(Upload).where(Upload.video_id == video.id))
        providers = resolve_video_providers(session, video, upload)
        reasons = mock_provider_reasons(providers)
        if reasons:
            matches.append((video, providers, reasons))
    return matches


def purge_mock_videos(
    session: Session,
    *,
    dry_run: bool = False,
) -> MockPurgeSummary:
    """Delete all mock-made videos and dependent queue/render/script records from the DB."""
    matches = find_mock_videos(session)
    video_ids = [video.id for video, _p, _r in matches]
    titles = [video.title for video, _p, _r in matches]
    if dry_run or not video_ids:
        return MockPurgeSummary(
            dry_run=dry_run,
            confirmed=not dry_run,
            matched_count=len(video_ids),
            deleted_video_ids=[] if dry_run else video_ids,
            deleted_titles=[] if dry_run else titles,
        )

    candidate_script_ids = sorted({video.script_id for video, _p, _r in matches})
    candidate_topic_ids: list[int] = []
    for sid in candidate_script_ids:
        script_row = session.get(Script, sid)
        if script_row is not None and script_row.topic_id not in candidate_topic_ids:
            candidate_topic_ids.append(script_row.topic_id)

    session.execute(delete(Upload).where(Upload.video_id.in_(video_ids)))
    session.execute(delete(RenderJob).where(RenderJob.video_id.in_(video_ids)))
    session.execute(delete(Metric).where(Metric.video_id.in_(video_ids)))
    session.execute(delete(ContentAttribute).where(ContentAttribute.video_id.in_(video_ids)))
    session.execute(delete(SafetyResult).where(SafetyResult.video_id.in_(video_ids)))
    session.execute(delete(Video).where(Video.id.in_(video_ids)))

    for sid in candidate_script_ids:
        remaining_vids = session.scalar(select(Video.id).where(Video.script_id == sid))
        if remaining_vids is None:
            session.execute(delete(SafetyResult).where(SafetyResult.script_id == sid))
            session.execute(delete(Script).where(Script.id == sid))

    for tid in candidate_topic_ids:
        remaining_scripts = session.scalar(select(Script.id).where(Script.topic_id == tid))
        if remaining_scripts is None:
            session.execute(delete(Topic).where(Topic.id == tid))

    session.commit()
    return MockPurgeSummary(
        dry_run=False,
        confirmed=True,
        matched_count=len(video_ids),
        deleted_video_ids=video_ids,
        deleted_titles=titles,
    )
