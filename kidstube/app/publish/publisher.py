"""Publish preparation & approved-video upload runner enforcing Private + Made-for-Kids."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Script, Upload, Video
from app.providers.base import YouTubeProvider
from app.providers.factory import build_providers
from app.publish.review_queue import (
    MOCK_BADGE_LABEL,
    MockVideoError,
    mock_provider_reasons,
    resolve_video_providers,
)
from app.schemas.pipeline import PublishBatchSummary, UploadRequest

logger = get_logger(__name__)


def build_safe_upload_request(
    video_path: str,
    thumbnail_path: str,
    title: str,
    description: str,
    hashtags: list[str],
    language: str,
    config: ConfigBundle,
) -> UploadRequest:
    """Build a YouTube upload payload strictly enforcing Private + Made-for-Kids defaults."""
    privacy: Literal["private", "unlisted", "public"] = "private"
    _ = config.settings.publish.default_privacy_status
    return UploadRequest(
        video_path=video_path,
        thumbnail_path=thumbnail_path,
        title=title,
        description=description,
        tags=[tag.lstrip("#") for tag in hashtags],
        language=language,
        privacy_status=privacy,
        self_declared_made_for_kids=True,
    )


def publish_approved_videos(
    config: ConfigBundle,
    session: Session,
    video_id: int | None = None,
    youtube_provider: YouTubeProvider | None = None,
) -> PublishBatchSummary:
    """Upload approved videos to YouTube via the configured YouTubeProvider."""
    yt = youtube_provider or build_providers(config).youtube

    if video_id is not None:
        upload = session.scalar(select(Upload).where(Upload.video_id == video_id))
        if upload is None:
            raise ValueError(
                f"Video id {video_id} is not in the review queue. Run `review` first."
            )
        video_row = session.get(Video, video_id)
        if video_row is not None:
            providers = resolve_video_providers(session, video_row, upload)
            mock_reasons = mock_provider_reasons(providers)
            if mock_reasons:
                raise MockVideoError(
                    f"Refusing to publish video id {video_id} ('{video_row.title}'): "
                    f"{MOCK_BADGE_LABEL} ({', '.join(mock_reasons)}). "
                    "Mock-made videos cannot be approved or published."
                )
        if upload.review_status != "approved":
            raise ValueError(
                f"Video id {video_id} has review_status='{upload.review_status}'. "
                "Only approved videos can be published."
            )
        targets = [upload]
    else:
        targets = list(
            session.scalars(
                select(Upload)
                .where(Upload.review_status == "approved")
                .where(Upload.uploaded_at.is_(None))
                .order_by(Upload.id.asc())
            ).all()
        )
        for upload in targets:
            video_row = session.get(Video, upload.video_id)
            if video_row is None:
                continue
            providers = resolve_video_providers(session, video_row, upload)
            mock_reasons = mock_provider_reasons(providers)
            if mock_reasons:
                raise MockVideoError(
                    f"Refusing to publish video id {video_row.id} ('{video_row.title}'): "
                    f"{MOCK_BADGE_LABEL} ({', '.join(mock_reasons)}). "
                    "Run `kidstube purge-mock` to remove mock test videos."
                )

    results: list[dict[str, Any]] = []
    published_count = 0

    for upload in targets:
        video = session.get(Video, upload.video_id)
        if video is None:
            continue
        script = session.get(Script, video.script_id)
        request = build_safe_upload_request(
            video_path=video.video_path,
            thumbnail_path=video.thumbnail_path,
            title=video.title,
            description=script.description if script else video.title,
            hashtags=script.hashtags_json if script else ["#PipoAndFriends", "#Shorts"],
            language=video.language,
            config=config,
        )
        res = yt.upload_video(request)
        upload.provider_name = res.provider_name
        upload.privacy_status = res.privacy_status
        upload.self_declared_made_for_kids = res.self_declared_made_for_kids

        if res.status in {"uploaded_private", "scheduled"}:
            upload.external_video_id = res.external_video_id
            upload.uploaded_at = datetime.now(UTC)
            published_count += 1

        meta = dict(upload.metadata_json or {})
        meta["last_upload_status"] = res.status
        upload.metadata_json = meta
        session.commit()

        logger.info(
            "Publish attempt video_id=%d title='%s' -> status=%s privacy=%s made_for_kids=%s",
            video.id,
            video.title,
            res.status,
            res.privacy_status,
            res.self_declared_made_for_kids,
        )
        results.append(
            {
                "video_id": video.id,
                "title": video.title,
                "status": res.status,
                "privacy_status": res.privacy_status,
                "self_declared_made_for_kids": res.self_declared_made_for_kids,
                "external_video_id": res.external_video_id,
                "provider": res.provider_name,
            }
        )

    return PublishBatchSummary(
        attempted_count=len(results),
        published_count=published_count,
        results=results,
    )
