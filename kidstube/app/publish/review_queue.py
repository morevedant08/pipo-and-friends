"""Lightweight Mac review queue operations for approve/reject workflow."""

from __future__ import annotations

from typing import Any, Literal

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db.models import SafetyResult, Script, Upload, Video
from app.schemas.pipeline import ReviewDecisionResult


def ensure_upload_record(session: Session, video: Video) -> Upload:
    """Return an existing Upload row for a video or create a pending_review row."""
    upload = session.scalar(select(Upload).where(Upload.video_id == video.id))
    if upload is None:
        upload = Upload(
            video_id=video.id,
            provider_name="mock",
            privacy_status="private",
            self_declared_made_for_kids=True,
            publish_mode="review_required",
            review_status="pending_review",
            metadata_json={},
        )
        session.add(upload)
        session.flush()
    return upload


def list_review_items(
    session: Session, status_filter: str | None = None
) -> list[dict[str, Any]]:
    """Return all videos in the review queue with safe defaults and script metadata."""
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
        safety_flagged = any(row.flagged_for_review for row in safety_rows)
        safety_reasons: list[str] = []
        for row in safety_rows:
            for reason in row.reasons_json or []:
                if reason not in safety_reasons:
                    safety_reasons.append(reason)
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
                "made_for_kids": upload.self_declared_made_for_kids,
                "external_video_id": upload.external_video_id,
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
) -> ReviewDecisionResult:
    """Mark a video as approved or rejected before any YouTube upload can run."""
    video = session.get(Video, video_id)
    if video is None:
        raise ValueError(f"Video id {video_id} not found.")

    upload = ensure_upload_record(session, video)
    upload.review_status = decision
    meta = dict(upload.metadata_json or {})
    if notes:
        meta["review_notes"] = notes
    upload.metadata_json = meta
    session.commit()

    return ReviewDecisionResult(
        video_id=video.id,
        run_id=video.run_id,
        title=video.title,
        review_status=decision,
        notes=notes,
    )
