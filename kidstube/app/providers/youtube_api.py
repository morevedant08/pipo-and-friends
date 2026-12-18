"""Real YouTube Data API v3 upload, thumbnail/caption helper, and status provider."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.base import YouTubeProvider
from app.publish.youtube_auth import (
    YouTubeAuthError,
    build_youtube_analytics_service,
    build_youtube_service,
    scrub_oauth_secrets,
)
from app.publish.youtube_metadata import build_videos_insert_body
from app.schemas.pipeline import UploadRequest, UploadResult

logger = get_logger(__name__)

_RETRIABLE_HTTP_STATUSES = {500, 502, 503, 504}


class YouTubeUploadError(RuntimeError):
    """Raised when YouTube Data API v3 upload fails after guardrails/retries."""


def _import_google_http_types() -> tuple[Any, Any]:
    """Lazily import Google API upload/error helpers so Mac/mock environments stay decoupled."""
    try:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise YouTubeAuthError(
            "Missing optional [youtube] dependencies (google-api-python-client, "
            "google-auth-oauthlib, google-auth-httplib2). Install them with: "
            "pip install -e \".[youtube]\""
        ) from exc
    return MediaFileUpload, HttpError


def _extract_http_error_info(exc: Exception) -> tuple[int | None, str]:
    status_code = getattr(getattr(exc, "resp", None), "status", None)
    raw_content = getattr(exc, "content", b"")
    if isinstance(raw_content, bytes):
        text = raw_content.decode("utf-8", errors="replace")
    else:
        text = str(raw_content or exc)
    reason = ""
    try:
        parsed = json.loads(text)
        err_block = parsed.get("error") or {}
        if isinstance(err_block, dict):
            errors_list = err_block.get("errors") or []
            if errors_list and isinstance(errors_list[0], dict):
                reason = str(errors_list[0].get("reason") or "")
            if not reason:
                reason = str(err_block.get("message") or "")
    except Exception:
        reason = text[:300]
    return (int(status_code) if status_code is not None else None), scrub_oauth_secrets(
        reason or str(exc)
    )


def _is_retriable_exception(exc: Exception, http_error_cls: type[Exception]) -> bool:
    if isinstance(exc, (OSError, ConnectionError, TimeoutError, BrokenPipeError)):
        return True
    if exc.__class__.__name__ in {"HttpLib2Error", "ServerNotFoundError", "SSLError"}:
        return True
    if isinstance(exc, http_error_cls):
        status_code, _ = _extract_http_error_info(exc)
        return status_code in _RETRIABLE_HTTP_STATUSES
    status_attr = getattr(getattr(exc, "resp", None), "status", None)
    return isinstance(status_attr, int) and status_attr in _RETRIABLE_HTTP_STATUSES


def _map_non_retriable_http_error(exc: Exception) -> YouTubeUploadError:
    status_code, reason = _extract_http_error_info(exc)
    lowered = reason.lower()
    if "quotaexceeded" in lowered or ("quota" in lowered and status_code == 403):
        return YouTubeUploadError(
            "YouTube API daily quota exceeded (`quotaExceeded`). Wait until Pacific Time "
            "midnight reset or check `kidstube youtube doctor` (details in docs/YOUTUBE_SETUP.md)."
        )
    if "uploadlimitexceeded" in lowered or "upload limit" in lowered:
        return YouTubeUploadError(
            "YouTube channel upload limit reached (`uploadLimitExceeded`). Retry later or "
            "reduce daily upload volume."
        )
    if "accessnotconfigured" in lowered or "access_denied" in lowered:
        return YouTubeUploadError(
            f"YouTube Data API access denied or not enabled ({status_code}): {reason}"
        )
    return YouTubeUploadError(
        f"YouTube API upload failed (HTTP {status_code or 'unknown'}): {reason}"
    )


class YouTubeAPIProvider(YouTubeProvider):
    """YouTube Data API v3 resumable upload provider enforcing Private + Made-for-Kids."""

    def __init__(
        self,
        config: ConfigBundle,
        *,
        service: Any | None = None,
        service_factory: Callable[[ConfigBundle], Any] | None = None,
        analytics_service: Any | None = None,
        analytics_service_factory: Callable[[ConfigBundle], Any] | None = None,
        media_upload_cls: Any | None = None,
        http_error_cls: type[Exception] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._service = service
        self._service_factory = service_factory
        self._analytics_service = analytics_service
        self._analytics_service_factory = analytics_service_factory
        self._media_upload_cls = media_upload_cls
        self._http_error_cls = http_error_cls
        self._sleep_fn = sleep_fn
        self.last_resumable_uri: str | None = None

    @property
    def has_injected_analytics_service(self) -> bool:
        return self._analytics_service is not None or self._analytics_service_factory is not None

    def _get_analytics_service(self) -> Any:
        if self._analytics_service is not None:
            return self._analytics_service
        if self._analytics_service_factory is not None:
            self._analytics_service = self._analytics_service_factory(self._config)
        else:
            self._analytics_service = build_youtube_analytics_service(self._config)
        return self._analytics_service

    @property
    def provider_name(self) -> str:
        return "youtube_api"

    def _get_service(self) -> Any:
        if self._service is not None:
            return self._service
        if self._service_factory is not None:
            self._service = self._service_factory(self._config)
        else:
            self._service = build_youtube_service(self._config)
        return self._service

    def _get_http_classes(self) -> tuple[Any, type[Exception]]:
        if self._media_upload_cls is not None and self._http_error_cls is not None:
            return self._media_upload_cls, self._http_error_cls
        media_cls, http_err_cls = _import_google_http_types()
        return (
            self._media_upload_cls or media_cls,
            self._http_error_cls or http_err_cls,
        )

    def upload_video(self, request: UploadRequest) -> UploadResult:
        """Perform chunked resumable `videos.insert` upload with retries, thumbnail, & captions."""
        is_explicit_public = bool(
            request.allow_explicit_public and request.privacy_status == "public"
        )
        if request.privacy_status != "private" and not is_explicit_public:
            raise ValueError("Refusing non-private upload in YouTubeAPIProvider.")
        if request.scheduled_publish_at is not None and request.privacy_status != "private":
            raise ValueError("Scheduled uploads with publishAt must stay 'private'.")
        if not request.self_declared_made_for_kids:
            raise ValueError("Refusing upload without self_declared_made_for_kids=True.")

        target_privacy: str = "public" if is_explicit_public else "private"
        video_file = Path(request.video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video artifact missing: {video_file}")

        pub = self._config.settings.publish
        body = request.api_body or build_videos_insert_body(
            title=request.title,
            description=request.description,
            tags=request.tags,
            language=request.language or pub.default_language,
            category_id=request.category_id or pub.category_id,
            privacy_status=target_privacy,
            allow_public=is_explicit_public,
            self_declared_made_for_kids=True,
            contains_synthetic_media=request.contains_synthetic_media,
            scheduled_publish_at=request.scheduled_publish_at,
        )
        # Re-assert strict guardrails even if api_body was caller-supplied
        body.setdefault("status", {})
        body["status"]["privacyStatus"] = target_privacy
        body["status"]["selfDeclaredMadeForKids"] = True
        body["status"]["containsSyntheticMedia"] = bool(request.contains_synthetic_media)

        media_upload_cls, http_error_cls = self._get_http_classes()
        service = self._get_service()
        chunk_bytes = max(1, pub.resumable_chunk_size_mb) * 1024 * 1024
        media = media_upload_cls(
            str(video_file),
            mimetype="video/mp4",
            chunksize=chunk_bytes,
            resumable=True,
        )
        insert_req = service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        max_retries = max(1, pub.max_upload_retries)
        retry_count = 0
        response: dict[str, Any] | None = None
        last_pct = -1

        while response is None:
            try:
                status, response = insert_req.next_chunk()
                resumable_uri = getattr(insert_req, "resumable_uri", None)
                if resumable_uri:
                    self.last_resumable_uri = str(resumable_uri)
                if status is not None and hasattr(status, "progress"):
                    pct = int(round(float(status.progress()) * 100.0))
                    if pct != last_pct:
                        last_pct = pct
                        logger.info(
                            "YouTube resumable upload '%s': %d%%",
                            body["snippet"]["title"],
                            pct,
                        )
            except Exception as exc:
                if not _is_retriable_exception(exc, http_error_cls):
                    if isinstance(exc, http_error_cls) or hasattr(exc, "resp"):
                        raise _map_non_retriable_http_error(exc) from exc
                    raise YouTubeUploadError(scrub_oauth_secrets(str(exc))) from exc

                retry_count += 1
                if retry_count > max_retries:
                    raise YouTubeUploadError(
                        f"Resumable upload aborted after {max_retries} retries: "
                        f"{scrub_oauth_secrets(str(exc))}"
                    ) from exc

                delay = min(32.0, float(2 ** (retry_count - 1)))
                logger.warning(
                    "Transient upload error (retry %d/%d in %.1fs, keeping resumable session): %s",
                    retry_count,
                    max_retries,
                    delay,
                    scrub_oauth_secrets(str(exc)),
                )
                self._sleep_fn(delay)

        yt_video_id = str(response.get("id") or "")
        if not yt_video_id:
            raise YouTubeUploadError("YouTube `videos.insert` succeeded but returned no video ID.")
        video_url = f"https://www.youtube.com/watch?v={yt_video_id}"
        warnings: list[str] = []

        # Optional custom thumbnail upload (costs 50 units; fails softly without phone verification)
        thumb_uploaded = False
        if request.enable_thumbnail_upload and request.thumbnail_path:
            thumb_file = Path(request.thumbnail_path)
            if thumb_file.exists():
                is_jpg = thumb_file.suffix.lower() in {".jpg", ".jpeg"}
                mime = "image/jpeg" if is_jpg else "image/png"
                try:
                    thumb_media = media_upload_cls(str(thumb_file), mimetype=mime, resumable=False)
                    service.thumbnails().set(videoId=yt_video_id, media_body=thumb_media).execute()
                    thumb_uploaded = True
                except Exception as exc:
                    status_code, reason = _extract_http_error_info(exc)
                    msg = (
                        f"Custom thumbnail upload skipped (HTTP {status_code or 'err'}): {reason}. "
                        "Note: custom thumbnails require a phone-verified YouTube channel."
                    )
                    logger.warning("%s", msg)
                    warnings.append(msg)

        # Optional caption track upload (off by default: burned-in captions exist, costs 400 units)
        caption_uploaded = False
        if request.enable_caption_track_upload and request.caption_srt_path:
            cap_file = Path(request.caption_srt_path)
            if cap_file.exists():
                try:
                    cap_media = media_upload_cls(
                        str(cap_file), mimetype="application/octet-stream", resumable=False
                    )
                    service.captions().insert(
                        part="snippet",
                        body={
                            "snippet": {
                                "videoId": yt_video_id,
                                "language": request.language or pub.default_language,
                                "name": "English (burned-in mirror)",
                            }
                        },
                        media_body=cap_media,
                    ).execute()
                    caption_uploaded = True
                except Exception as exc:
                    status_code, reason = _extract_http_error_info(exc)
                    msg = f"Optional caption track skipped (HTTP {status_code or 'err'}): {reason}"
                    logger.warning("%s", msg)
                    warnings.append(msg)

        if request.scheduled_publish_at is not None:
            status_label = "scheduled"
        elif is_explicit_public:
            status_label = "uploaded_public"
        else:
            status_label = "uploaded_private"
        return UploadResult(
            external_video_id=yt_video_id,
            youtube_video_id=yt_video_id,
            url=video_url,
            status=status_label,  # type: ignore[arg-type]
            privacy_status="public" if is_explicit_public else "private",
            publish_at=request.scheduled_publish_at,
            self_declared_made_for_kids=True,
            synthetic_media_flag=bool(request.contains_synthetic_media),
            request_hash=request.request_hash,
            provider_name=self.provider_name,
            thumbnail_uploaded=thumb_uploaded,
            caption_uploaded=caption_uploaded,
            warnings=warnings,
        )

    def fetch_recent_statuses(self, video_ids: list[str]) -> list[dict[str, Any]]:
        """Query `videos.list(part='snippet,status,processingDetails')` for recent uploads."""
        cleaned_ids = [vid.strip() for vid in video_ids if vid and vid.strip()]
        if not cleaned_ids:
            return []
        service = self._get_service()
        resp = (
            service.videos()
            .list(
                part="snippet,status,processingDetails",
                id=",".join(cleaned_ids[:50]),
            )
            .execute()
        )
        rows: list[dict[str, Any]] = []
        for item in resp.get("items") or []:
            vid = str(item.get("id") or "")
            snippet = item.get("snippet") or {}
            status = item.get("status") or {}
            proc = item.get("processingDetails") or {}
            rows.append(
                {
                    "youtube_video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": snippet.get("title", ""),
                    "privacy_status": status.get("privacyStatus", ""),
                    "publish_at": status.get("publishAt"),
                    "upload_status": status.get("uploadStatus", ""),
                    "made_for_kids": status.get("selfDeclaredMadeForKids"),
                    "processing_status": proc.get("processingStatus", ""),
                    "failure_reason": (
                        status.get("failureReason") or proc.get("processingFailureReason")
                    ),
                }
            )
        return rows

    def fetch_basic_statistics(self, video_ids: list[str]) -> list[dict[str, Any]]:
        """Batch-query `videos.list(part='statistics')` using `youtube.readonly` scope."""
        cleaned = [vid.strip() for vid in video_ids if vid and vid.strip()]
        if not cleaned:
            return []
        service = self._get_service()
        out: list[dict[str, Any]] = []
        for idx in range(0, len(cleaned), 50):
            chunk = cleaned[idx : idx + 50]
            resp = service.videos().list(part="statistics", id=",".join(chunk)).execute()
            for item in resp.get("items") or []:
                vid = str(item.get("id") or "")
                stats = item.get("statistics") or {}
                out.append(
                    {
                        "youtube_video_id": vid,
                        "views": int(stats.get("viewCount", 0) or 0),
                        "likes": int(stats.get("likeCount", 0) or 0),
                        "comments": int(stats.get("commentCount", 0) or 0),
                    }
                )
        return out

    def fetch_youtube_analytics_daily(
        self,
        video_ids: list[str],
        *,
        start_date: str,
        end_date: str,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Query YouTube Analytics API v2 `reports().query` per video and day."""
        cleaned = [vid.strip() for vid in video_ids if vid and vid.strip()]
        if not cleaned:
            return [], []
        analytics = self._get_analytics_service()
        rows_out: list[dict[str, Any]] = []
        warnings: list[str] = []
        metrics_full = (
            "views,engagedViews,averageViewDuration,averageViewPercentage,"
            "subscribersGained,shares"
        )
        metrics_core = (
            "views,averageViewDuration,averageViewPercentage,subscribersGained,shares"
        )

        for idx in range(0, len(cleaned), 50):
            chunk = cleaned[idx : idx + 50]
            metric_spec = metrics_full
            try:
                resp = (
                    analytics.reports()
                    .query(
                        ids="channel==MINE",
                        startDate=start_date,
                        endDate=end_date,
                        metrics=metric_spec,
                        dimensions="day,video",
                        filters=f"video=={','.join(chunk)}",
                        sort="day",
                    )
                    .execute()
                )
            except Exception as exc:
                if "engagedviews" in str(exc).lower():
                    metric_spec = metrics_core
                    resp = (
                        analytics.reports()
                        .query(
                            ids="channel==MINE",
                            startDate=start_date,
                            endDate=end_date,
                            metrics=metric_spec,
                            dimensions="day,video",
                            filters=f"video=={','.join(chunk)}",
                            sort="day",
                        )
                        .execute()
                    )
                    warnings.append(
                        "YouTube Analytics API omitted engagedViews; used core metrics."
                    )
                else:
                    raise

            headers = [
                str(col.get("name", ""))
                for col in (resp.get("columnHeaders") or [])
                if isinstance(col, dict)
            ]
            for raw_row in resp.get("rows") or []:
                if not isinstance(raw_row, (list, tuple)) or len(raw_row) != len(headers):
                    continue
                mapped = dict(zip(headers, raw_row, strict=True))
                views = int(mapped.get("views", 0) or 0)
                engaged = mapped.get("engagedViews")
                subs = float(mapped.get("subscribersGained", 0) or 0.0)
                subs_per_1k = round((subs / views) * 1000.0, 2) if views > 0 else 0.0
                pct_swiped = 0.0
                if engaged is not None and views > 0:
                    engaged_i = max(0, min(views, int(engaged)))
                    pct_swiped = round((1.0 - (engaged_i / views)) * 100.0, 2)
                rows_out.append(
                    {
                        "youtube_video_id": str(mapped.get("video", "")),
                        "metric_date": str(mapped.get("day", end_date)),
                        "country_code": "ALL",
                        "views": views,
                        "avg_view_duration_sec": round(
                            float(mapped.get("averageViewDuration", 0.0) or 0.0), 2
                        ),
                        "pct_viewed": round(
                            float(mapped.get("averageViewPercentage", 0.0) or 0.0), 2
                        ),
                        "pct_swiped_away": pct_swiped,
                        "subs_gained_per_1k": subs_per_1k,
                        "shares": int(mapped.get("shares", 0) or 0),
                    }
                )
        return rows_out, warnings

    def fetch_analytics(self, external_video_id: str) -> dict[str, Any]:
        """Basic video statistics lookup across YouTube Data API v3."""
        stats_rows = self.fetch_basic_statistics([external_video_id])
        views = int(stats_rows[0]["views"]) if stats_rows else 0
        return {
            "external_video_id": external_video_id,
            "views": views,
            "avg_view_duration_sec": 0.0,
            "pct_viewed": 0.0,
            "pct_swiped_away": 0.0,
            "subs_gained_per_1k": 0.0,
            "shares": 0,
        }
