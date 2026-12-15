"""Mock YouTube provider stub (uploads disabled in Phase 1)."""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.providers.base import YouTubeProvider
from app.schemas.pipeline import UploadRequest, UploadResult

logger = get_logger(__name__)


class MockYouTubeProvider(YouTubeProvider):
    """Local mock YouTube provider enforcing Private + Made-for-Kids metadata."""

    @property
    def provider_name(self) -> str:
        return "mock_youtube"

    def upload_video(self, request: UploadRequest) -> UploadResult:
        logger.info(
            "MockYouTubeProvider received upload request for '%s' "
            "(privacy=%s, made_for_kids=%s) — skipping upload in Phase 1.",
            request.title,
            request.privacy_status,
            request.self_declared_made_for_kids,
        )
        return UploadResult(
            external_video_id=None,
            status="skipped_phase_1",
            privacy_status=request.privacy_status,
            self_declared_made_for_kids=request.self_declared_made_for_kids,
            provider_name=self.provider_name,
        )

    def fetch_analytics(self, external_video_id: str) -> dict[str, Any]:
        return {
            "external_video_id": external_video_id,
            "views": 0,
            "avg_view_duration_sec": 0.0,
            "pct_viewed": 0.0,
            "pct_swiped_away": 0.0,
            "subs_gained_per_1k": 0.0,
            "shares": 0,
        }
