"""Free, mockable public trend & calendar collectors (zero paid APIs)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.schemas.pipeline import TrendSignal

logger = get_logger(__name__)

HttpFetcher = Callable[[str, int], str]


def default_http_get(url: str, timeout_sec: int = 8) -> str:
    """Fetch UTF-8 text via stdlib urllib with bounded timeout."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) kidstube-trend-engine/1.0",
            "Accept": "application/json, application/rss+xml, application/xml, text/xml;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw: bytes = resp.read()
    return raw.decode("utf-8", errors="replace")


def _safe_calendar_date(year: int, month: int, day: int) -> date:
    """Resolve festival date safely even on Feb 29 in non-leap years."""
    try:
        return date(year, month, day)
    except ValueError:
        if month == 2 and day == 29:
            return date(year, 2, 28)
        raise


def collect_festival_signals(
    config: ConfigBundle,
    *,
    reference_date: date | None = None,
) -> list[TrendSignal]:
    """Return active seasonal/festival signals from config/festivals.yaml within lead_days."""
    if not config.trends.sources.festival_calendar:
        return []

    today = reference_date or datetime.now(UTC).date()
    signals: list[TrendSignal] = []
    for fest in config.festivals.festivals:
        this_year = _safe_calendar_date(today.year, fest.month, fest.day)
        delta = (this_year - today).days
        if delta < -1:
            next_year = _safe_calendar_date(today.year + 1, fest.month, fest.day)
            delta = (next_year - today).days
        if delta < -1 or delta > fest.lead_days:
            continue

        clamped_days = max(0, delta)
        lead_span = max(1, fest.lead_days)
        urgency = 1.0 - (clamped_days / lead_span)
        score = round(min(1.0, max(0.65, 0.65 + 0.35 * urgency)), 3)

        signals.append(
            TrendSignal(
                raw_title=fest.name,
                raw_description=fest.theme_prompt,
                source="festival_calendar",
                country=fest.countries[0] if fest.countries else "US",
                signal_score=score,
                suggested_format=fest.suggested_format,
                category="trend_seasonal",
                metadata={
                    "festival_id": fest.id,
                    "days_until": delta,
                    "countries": list(fest.countries),
                },
            )
        )
    return signals


def collect_youtube_suggest_signals(
    config: ConfigBundle,
    *,
    fetcher: HttpFetcher | None = None,
) -> tuple[list[TrendSignal], list[str]]:
    """Query free public YouTube Search Autocomplete API for kid-curiosity stems."""
    if not config.trends.sources.youtube_suggest:
        return [], []

    http_get = fetcher or default_http_get
    timeout_sec = config.trends.request_timeout_sec
    max_total = config.trends.max_signals_per_source
    stems = list(config.trends.youtube_suggest_stems)

    signals: list[TrendSignal] = []
    warnings: list[str] = []
    seen_queries: set[str] = set()

    for stem in stems:
        if len(signals) >= max_total:
            break
        encoded = urllib.parse.quote_plus(stem)
        url = (
            "https://suggestqueries.google.com/complete/search"
            f"?client=firefox&ds=yt&q={encoded}"
        )
        try:
            payload = http_get(url, timeout_sec)
            parsed = json.loads(payload)
            suggestions = parsed[1] if isinstance(parsed, list) and len(parsed) > 1 else []
        except (
            OSError,
            urllib.error.URLError,
            json.JSONDecodeError,
            IndexError,
            ValueError,
        ) as exc:
            msg = f"YouTube Suggest fetch failed for stem '{stem}': {exc}"
            logger.warning("%s", msg)
            warnings.append(msg)
            continue

        if not isinstance(suggestions, list):
            continue
        for rank, item in enumerate(suggestions[:5]):
            text = " ".join(str(item or "").split())
            lowered = text.lower()
            if not text or lowered == stem.lower() or lowered in seen_queries:
                continue
            seen_queries.add(lowered)
            score = round(max(0.55, 0.88 - rank * 0.06), 3)
            signals.append(
                TrendSignal(
                    raw_title=text,
                    raw_description=f"YouTube kids search demand for '{stem}'",
                    source="youtube_suggest",
                    country="US",
                    signal_score=score,
                    category="trend_seasonal",
                    metadata={"stem": stem, "rank": rank + 1},
                )
            )
            if len(signals) >= max_total:
                break

    return signals, warnings


def _xml_child_text(elem: ET.Element, suffix: str) -> str:
    for child in elem:
        if child.tag.endswith(suffix) and child.text:
            return child.text.strip()
    return ""


def _parse_traffic_score(raw_traffic: str, rank: int) -> float:
    digits = "".join(ch for ch in raw_traffic if ch.isdigit())
    traffic = int(digits) if digits else 0
    if traffic >= 500_000:
        base = 0.92
    elif traffic >= 100_000:
        base = 0.84
    elif traffic >= 20_000:
        base = 0.74
    else:
        base = 0.64
    return round(max(0.45, base - rank * 0.015), 3)


def collect_google_trends_rss_signals(
    config: ConfigBundle,
    *,
    countries: Sequence[str] | None = None,
    fetcher: HttpFetcher | None = None,
) -> tuple[list[TrendSignal], list[str]]:
    """Fetch and parse free public Google Trends Daily RSS feeds without paid APIs."""
    if not config.trends.sources.google_trends_rss:
        return [], []

    http_get = fetcher or default_http_get
    timeout_sec = config.trends.request_timeout_sec
    target_countries = [c.strip().upper() for c in (countries or config.trends.countries) if c]
    per_country_cap = config.trends.max_feed_items_per_country
    max_total = config.trends.max_signals_per_source

    signals: list[TrendSignal] = []
    warnings: list[str] = []
    seen_titles: set[str] = set()

    for geo in target_countries:
        if len(signals) >= max_total:
            break
        url = f"https://trends.google.com/trending/rss?geo={urllib.parse.quote(geo)}"
        try:
            xml_text = http_get(url, timeout_sec)
            root = ET.fromstring(xml_text)
        except (OSError, urllib.error.URLError, ET.ParseError, ValueError) as exc:
            msg = f"Google Trends RSS fetch failed for geo={geo}: {exc}"
            logger.warning("%s", msg)
            warnings.append(msg)
            continue

        items = root.findall(".//item")
        for rank, item in enumerate(items[:per_country_cap]):
            title = " ".join(_xml_child_text(item, "title").split())
            if not title or title.lower() in seen_titles:
                continue
            seen_titles.add(title.lower())
            desc = " ".join(_xml_child_text(item, "description").split())
            traffic = _xml_child_text(item, "approx_traffic")
            score = _parse_traffic_score(traffic, rank)
            signals.append(
                TrendSignal(
                    raw_title=title,
                    raw_description=desc,
                    source="google_trends_rss",
                    country=geo,
                    signal_score=score,
                    category="trend_seasonal",
                    metadata={"approx_traffic": traffic, "rank": rank + 1},
                )
            )
            if len(signals) >= max_total:
                break

    return signals, warnings


def collect_all_trend_signals(
    config: ConfigBundle,
    *,
    offline: bool = False,
    countries: Sequence[str] | None = None,
    reference_date: date | None = None,
    fetcher: HttpFetcher | None = None,
) -> tuple[list[TrendSignal], list[str]]:
    """Collect signals from active festivals and (unless offline) free public trend endpoints."""
    all_signals: list[TrendSignal] = []
    warnings: list[str] = []

    all_signals.extend(collect_festival_signals(config, reference_date=reference_date))

    if not offline and config.trends.enabled:
        yt_signals, yt_warn = collect_youtube_suggest_signals(config, fetcher=fetcher)
        all_signals.extend(yt_signals)
        warnings.extend(yt_warn)

        rss_signals, rss_warn = collect_google_trends_rss_signals(
            config,
            countries=countries,
            fetcher=fetcher,
        )
        all_signals.extend(rss_signals)
        warnings.extend(rss_warn)

    return all_signals, warnings
