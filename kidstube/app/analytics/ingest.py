"""Phase 6 analytics ingestion from YouTube Analytics API, Data API stats, and Studio CSV."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Metric, Upload, Video
from app.providers.base import YouTubeProvider
from app.providers.factory import build_providers
from app.providers.youtube_api import YouTubeAPIProvider
from app.publish.youtube_auth import token_has_analytics_scope
from app.schemas.pipeline import AnalyticsSyncSummary

logger = get_logger(__name__)


def upsert_metric_row(
    session: Session,
    *,
    video_id: int,
    metric_date: date,
    country_code: str = "ALL",
    views: int = 0,
    avg_view_duration_sec: float = 0.0,
    pct_viewed: float = 0.0,
    pct_swiped_away: float = 0.0,
    subs_gained_per_1k: float = 0.0,
    shares: int = 0,
    estimated_revenue_usd: float = 0.0,
    rpm_usd: float = 0.0,
) -> Metric:
    """Idempotently insert or update one `(video_id, metric_date, country_code)` row."""
    norm_cc = (country_code or "ALL").strip().upper()[:8] or "ALL"
    existing = session.scalar(
        select(Metric)
        .where(Metric.video_id == video_id)
        .where(Metric.metric_date == metric_date)
        .where(Metric.country_code == norm_cc)
    )
    if existing is None:
        row = Metric(
            video_id=video_id,
            metric_date=metric_date,
            country_code=norm_cc,
            views=max(0, int(views)),
            avg_view_duration_sec=max(0.0, float(avg_view_duration_sec)),
            pct_viewed=max(0.0, float(pct_viewed)),
            pct_swiped_away=min(100.0, max(0.0, float(pct_swiped_away))),
            subs_gained_per_1k=max(0.0, float(subs_gained_per_1k)),
            shares=max(0, int(shares)),
            estimated_revenue_usd=max(0.0, float(estimated_revenue_usd)),
            rpm_usd=max(0.0, float(rpm_usd)),
        )
        session.add(row)
        return row

    existing.views = max(0, int(views))
    if avg_view_duration_sec > 0.0:
        existing.avg_view_duration_sec = float(avg_view_duration_sec)
    if pct_viewed > 0.0:
        existing.pct_viewed = float(pct_viewed)
    if pct_swiped_away > 0.0:
        existing.pct_swiped_away = min(100.0, float(pct_swiped_away))
    if subs_gained_per_1k > 0.0:
        existing.subs_gained_per_1k = float(subs_gained_per_1k)
    if shares > 0:
        existing.shares = int(shares)
    if estimated_revenue_usd > 0.0:
        existing.estimated_revenue_usd = float(estimated_revenue_usd)
    if rpm_usd > 0.0:
        existing.rpm_usd = float(rpm_usd)
    return existing


def _uploaded_video_map(session: Session) -> dict[str, int]:
    """Map external YouTube video IDs to local `Video.id` values."""
    rows = session.scalars(select(Upload).order_by(Upload.id.asc())).all()
    mapping: dict[str, int] = {}
    for row in rows:
        yt_id = (row.youtube_video_id or row.external_video_id or "").strip()
        if yt_id:
            mapping[yt_id] = row.video_id
    return mapping


def ingest_youtube_analytics(
    config: ConfigBundle,
    session: Session,
    *,
    youtube_provider: YouTubeProvider | None = None,
    days: int | None = None,
    offline_mock: bool = False,
) -> AnalyticsSyncSummary:
    """Sync analytics metrics for uploaded videos into the `metrics` table idempotently."""
    yt_to_video = _uploaded_video_map(session)
    if not yt_to_video:
        return AnalyticsSyncSummary(
            source="none",
            videos_checked=0,
            rows_upserted=0,
            warnings=["No uploaded videos found in `uploads` table yet."],
        )

    lookback = max(1, int(days or config.settings.analytics.lookback_days))
    end_d = datetime.now(UTC).date()
    start_d = end_d - timedelta(days=lookback - 1)
    yt_ids = list(yt_to_video.keys())

    provider: YouTubeProvider
    if youtube_provider is not None:
        provider = youtube_provider
    elif offline_mock:
        from app.providers.mock_youtube import MockYouTubeProvider

        provider = MockYouTubeProvider()
    else:
        provider = build_providers(config).youtube

    warnings: list[str] = []
    upserted = 0
    synced_ids: set[int] = set()
    source_label = provider.provider_name

    if isinstance(provider, YouTubeAPIProvider) and not offline_mock:
        can_use_analytics_api = (
            provider.has_injected_analytics_service or token_has_analytics_scope(config)
        )
        used_analytics_api = False
        if can_use_analytics_api:
            try:
                api_rows, api_warnings = provider.fetch_youtube_analytics_daily(
                    yt_ids,
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                )
                warnings.extend(api_warnings)
                source_label = "youtube_analytics_api"
                used_analytics_api = True
                for item in api_rows:
                    vid_id = yt_to_video.get(str(item.get("youtube_video_id", "")))
                    if vid_id is None:
                        continue
                    try:
                        m_date = date.fromisoformat(str(item.get("metric_date", "")))
                    except ValueError:
                        m_date = end_d
                    upsert_metric_row(
                        session,
                        video_id=vid_id,
                        metric_date=m_date,
                        country_code=str(item.get("country_code", "ALL")),
                        views=int(item.get("views", 0)),
                        avg_view_duration_sec=float(item.get("avg_view_duration_sec", 0.0)),
                        pct_viewed=float(item.get("pct_viewed", 0.0)),
                        pct_swiped_away=float(item.get("pct_swiped_away", 0.0)),
                        subs_gained_per_1k=float(item.get("subs_gained_per_1k", 0.0)),
                        shares=int(item.get("shares", 0)),
                    )
                    upserted += 1
                    synced_ids.add(vid_id)
            except Exception as exc:
                warnings.append(
                    f"YouTube Analytics API unavailable ({exc}); falling back to "
                    "`videos.list(part='statistics')` (`viewCount`). Re-run `kidstube youtube "
                    "auth --analytics` and enable YouTube Analytics API in Google Cloud."
                )
        else:
            warnings.append(
                "Token lacks `yt-analytics.readonly` scope; synced view counts via "
                "`videos.list(part='statistics')`. Run `kidstube youtube auth --analytics` "
                "(after enabling YouTube Analytics API) or use Studio CSV import for retention."
            )

        if not used_analytics_api:
            source_label = "youtube_data_statistics"
            stat_rows = provider.fetch_basic_statistics(yt_ids)
            for item in stat_rows:
                vid_id = yt_to_video.get(str(item.get("youtube_video_id", "")))
                if vid_id is None:
                    continue
                upsert_metric_row(
                    session,
                    video_id=vid_id,
                    metric_date=end_d,
                    country_code="ALL",
                    views=int(item.get("views", 0)),
                )
                upserted += 1
                synced_ids.add(vid_id)
    else:
        for yt_id in yt_ids:
            vid_id = yt_to_video[yt_id]
            data = provider.fetch_analytics(yt_id)
            upsert_metric_row(
                session,
                video_id=vid_id,
                metric_date=end_d,
                country_code="ALL",
                views=int(data.get("views", 0) or 0),
                avg_view_duration_sec=float(data.get("avg_view_duration_sec", 0.0) or 0.0),
                pct_viewed=float(data.get("pct_viewed", 0.0) or 0.0),
                pct_swiped_away=float(data.get("pct_swiped_away", 0.0) or 0.0),
                subs_gained_per_1k=float(data.get("subs_gained_per_1k", 0.0) or 0.0),
                shares=int(data.get("shares", 0) or 0),
            )
            upserted += 1
            synced_ids.add(vid_id)

    session.commit()
    return AnalyticsSyncSummary(
        source=source_label,
        videos_checked=len(yt_ids),
        rows_upserted=upserted,
        warnings=warnings,
        synced_video_ids=sorted(synced_ids),
    )


def _parse_float(raw: Any) -> float:
    text = str(raw or "").strip().replace(",", "").replace("%", "")
    if not text or text == "-":
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_duration_val(raw: Any) -> float:
    text = str(raw or "").strip()
    if not text or text == "-":
        return 0.0
    if ":" in text:
        parts = text.split(":")
        try:
            nums = [float(p) for p in parts]
            if len(nums) == 2:
                return nums[0] * 60.0 + nums[1]
            if len(nums) == 3:
                return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        except ValueError:
            return 0.0
    return _parse_float(text)


def _pick_col(norm_row: Mapping[str, str], candidates: tuple[str, ...]) -> str:
    for key in candidates:
        if key in norm_row and norm_row[key].strip():
            return norm_row[key].strip()
    return ""


def import_studio_csv_text(
    session: Session,
    csv_text: str,
    *,
    metric_date: date | None = None,
    country_code: str = "ALL",
) -> AnalyticsSyncSummary:
    """Parse YouTube Studio Analytics CSV content and upsert per-video rows into `metrics`."""
    yt_to_video = _uploaded_video_map(session)
    title_rows = session.scalars(select(Video)).all()
    title_to_video = {v.title.strip().lower(): v.id for v in title_rows}
    target_date = metric_date or datetime.now(UTC).date()

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    checked = 0
    upserted = 0
    synced: set[int] = set()
    warnings: list[str] = []

    for raw_row in reader:
        norm = {str(k or "").strip().lower(): str(v or "") for k, v in raw_row.items()}
        yt_id = _pick_col(norm, ("content", "video id", "youtube_video_id", "video"))
        title_val = _pick_col(norm, ("video title", "title"))
        if yt_id.lower() == "total" or title_val.lower() == "total":
            continue

        checked += 1
        vid_id = yt_to_video.get(yt_id)
        if vid_id is None and title_val:
            vid_id = title_to_video.get(title_val.lower())
        if vid_id is None:
            warnings.append(f"Skipped unmatched CSV row (id='{yt_id}', title='{title_val}').")
            continue

        views = int(_parse_float(_pick_col(norm, ("views",))))
        avg_dur = _parse_duration_val(
            _pick_col(norm, ("average view duration", "avg_view_duration_sec"))
        )
        pct_viewed = _parse_float(
            _pick_col(
                norm,
                ("average percentage viewed (%)", "average percentage viewed", "pct_viewed"),
            )
        )
        swiped_raw = _pick_col(norm, ("swiped away (%)", "swiped away", "pct_swiped_away"))
        stayed_raw = _pick_col(
            norm,
            ("stayed to watch (%)", "stayed to watch", "viewed (%)", "viewed"),
        )
        if swiped_raw:
            pct_swiped = _parse_float(swiped_raw)
        elif stayed_raw:
            stayed_pct = _parse_float(stayed_raw)
            pct_swiped = max(0.0, min(100.0, 100.0 - stayed_pct))
        else:
            pct_swiped = 0.0

        subs = _parse_float(_pick_col(norm, ("subscribers", "subscribers gained")))
        subs_per_1k = (
            _parse_float(_pick_col(norm, ("subs_gained_per_1k",)))
            or (round((subs / views) * 1000.0, 2) if views > 0 else 0.0)
        )
        shares = int(_parse_float(_pick_col(norm, ("shares",))))

        upsert_metric_row(
            session,
            video_id=vid_id,
            metric_date=target_date,
            country_code=country_code,
            views=views,
            avg_view_duration_sec=avg_dur,
            pct_viewed=pct_viewed,
            pct_swiped_away=pct_swiped,
            subs_gained_per_1k=subs_per_1k,
            shares=shares,
        )
        upserted += 1
        synced.add(vid_id)

    session.commit()
    return AnalyticsSyncSummary(
        source="youtube_studio_csv",
        videos_checked=checked,
        rows_upserted=upserted,
        warnings=warnings,
        synced_video_ids=sorted(synced),
    )


def import_studio_csv(
    session: Session,
    csv_path: Path,
    *,
    metric_date: date | None = None,
    country_code: str = "ALL",
) -> AnalyticsSyncSummary:
    """Read a YouTube Studio CSV export file and upsert rows into `metrics`."""
    resolved = csv_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"CSV file not found: {resolved}")
    return import_studio_csv_text(
        session,
        resolved.read_text(encoding="utf-8", errors="replace"),
        metric_date=metric_date,
        country_code=country_code,
    )
