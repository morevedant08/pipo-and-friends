"""YouTube Data API v3 metadata normalization, validation, and request hashing."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from app.core.config import ConfigBundle
from app.schemas.pipeline import UploadRequest

MAX_YOUTUBE_TITLE_CHARS = 100
MAX_YOUTUBE_DESCRIPTION_BYTES = 5000
MAX_YOUTUBE_TAGS_TOTAL_CHARS = 500

SYNTHETIC_MEDIA_DISCLOSURE_LINE = (
    "AI Disclosure: This original Pipo & Friends Short uses AI-assisted script, "
    "voiceover, and animated storybook illustrations."
)


def sanitize_youtube_title(raw_title: str) -> str:
    """Enforce `<= 100` chars and strip disallowed `<` and `>` characters."""
    cleaned = " ".join(str(raw_title or "").replace("<", "").replace(">", "").split())
    if not cleaned:
        cleaned = "Pipo & Friends Short"
    if len(cleaned) <= MAX_YOUTUBE_TITLE_CHARS:
        return cleaned
    truncated = cleaned[:MAX_YOUTUBE_TITLE_CHARS].rstrip()
    if " " in truncated and len(truncated) > 60:
        truncated = truncated.rsplit(" ", 1)[0].rstrip()
    return truncated or cleaned[:MAX_YOUTUBE_TITLE_CHARS]


def normalize_youtube_tags(raw_tags: list[str]) -> list[str]:
    """Deduplicate hashtags/tags, ensure Shorts tags exist, and cap joined length <= 500."""
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in [*raw_tags, "Shorts", "PipoAndFriends"]:
        tag = str(raw or "").strip().lstrip("#").replace("<", "").replace(">", "")
        tag = " ".join(tag.split())
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(tag)

    selected: list[str] = []
    total_len = 0
    for tag in candidates:
        added_len = len(tag) + (1 if selected else 0)
        if total_len + added_len > MAX_YOUTUBE_TAGS_TOTAL_CHARS:
            continue
        selected.append(tag)
        total_len += added_len
    return selected


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    clipped = encoded[:max_bytes]
    while clipped:
        try:
            return clipped.decode("utf-8").rstrip()
        except UnicodeDecodeError:
            clipped = clipped[:-1]
    return ""


def build_youtube_description(
    base_description: str,
    tags: list[str],
    *,
    include_text_disclosure: bool = False,
) -> str:
    """Build `#Shorts` description within YouTube's strict 5000 UTF-8 byte ceiling."""
    body = " ".join(str(base_description or "").replace("<", "").replace(">", "").split())
    if not body:
        body = "Original educational story from Pipo & Friends."

    if include_text_disclosure and "synthetic" not in body.lower() and "ai-" not in body.lower():
        body = f"{body}\n\n{SYNTHETIC_MEDIA_DISCLOSURE_LINE}"

    hash_tokens: list[str] = []
    seen_hashes: set[str] = set()
    for tag in tags:
        alnum = "".join(ch for ch in tag if ch.isalnum() or ch == "_")
        if not alnum:
            continue
        token = f"#{alnum}"
        if token.lower() not in seen_hashes:
            seen_hashes.add(token.lower())
            hash_tokens.append(token)
    if "#shorts" not in seen_hashes:
        hash_tokens.append("#Shorts")

    hashtag_line = " ".join(hash_tokens)
    combined = f"{body}\n\n{hashtag_line}" if "#shorts" not in body.lower() else body
    if hashtag_line and hashtag_line.lower() not in combined.lower():
        combined = f"{body}\n\n{hashtag_line}"

    if len(combined.encode("utf-8")) <= MAX_YOUTUBE_DESCRIPTION_BYTES:
        return combined

    suffix = "\n\n#Shorts"
    max_body_bytes = max(0, MAX_YOUTUBE_DESCRIPTION_BYTES - len(suffix.encode("utf-8")))
    trimmed_body = _truncate_utf8_bytes(body, max_body_bytes)
    final_desc = f"{trimmed_body}{suffix}"
    return _truncate_utf8_bytes(final_desc, MAX_YOUTUBE_DESCRIPTION_BYTES)


def parse_schedule_utc(raw_timestamp: str) -> datetime:
    """Validate an ISO 8601 scheduling timestamp and verify it is in the future (UTC)."""
    cleaned = raw_timestamp.strip()
    if not cleaned:
        raise ValueError("Schedule timestamp cannot be empty.")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --schedule timestamp '{raw_timestamp}'. Use ISO 8601 UTC like "
            "'2026-12-20T09:00:00Z'."
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)
    if parsed <= datetime.now(UTC):
        raise ValueError(
            f"Schedule timestamp '{parsed.isoformat().replace('+00:00', 'Z')}' is in the past; "
            "YouTube requires a future `publishAt` time to keep scheduled videos private."
        )
    return parsed


def format_publish_at_iso(dt: datetime) -> str:
    """Format aware UTC datetime into `YYYY-MM-DDTHH:MM:SSZ` for YouTube `status.publishAt`."""
    utc_dt = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_videos_insert_body(
    *,
    title: str,
    description: str,
    tags: list[str],
    language: str,
    category_id: str,
    privacy_status: str = "private",
    allow_public: bool = False,
    self_declared_made_for_kids: bool = True,
    contains_synthetic_media: bool = True,
    scheduled_publish_at: datetime | None = None,
) -> dict[str, Any]:
    """Build exact `videos.insert(part='snippet,status')` payload with safety assertions."""
    is_explicit_public = bool(allow_public and privacy_status == "public")
    if privacy_status != "private" and not is_explicit_public:
        raise ValueError("Refusing non-private upload: status.privacyStatus must be 'private'.")
    if scheduled_publish_at is not None and privacy_status != "private":
        raise ValueError("Scheduled uploads with publishAt must use privacyStatus='private'.")
    if not self_declared_made_for_kids:
        raise ValueError(
            "Refusing upload: status.selfDeclaredMadeForKids must be true for Pipo & Friends."
        )

    clean_title = sanitize_youtube_title(title)
    clean_tags = normalize_youtube_tags(tags)
    clean_desc = build_youtube_description(
        description,
        clean_tags,
        include_text_disclosure=not contains_synthetic_media,
    )
    clean_lang = str(language or "en").strip() or "en"
    clean_cat = str(category_id or "27").strip() or "27"

    status_block: dict[str, Any] = {
        "privacyStatus": "public" if is_explicit_public else "private",
        "selfDeclaredMadeForKids": True,
        "containsSyntheticMedia": bool(contains_synthetic_media),
    }
    if scheduled_publish_at is not None:
        status_block["publishAt"] = format_publish_at_iso(scheduled_publish_at)

    return {
        "snippet": {
            "title": clean_title,
            "description": clean_desc,
            "tags": clean_tags,
            "categoryId": clean_cat,
            "defaultLanguage": clean_lang,
            "defaultAudioLanguage": clean_lang,
        },
        "status": status_block,
    }


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 of an MP4 artifact in streaming chunks (memory-safe)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_upload_request_hash(
    *,
    video_sha256: str,
    api_body: dict[str, Any],
) -> str:
    """Return deterministic idempotency hash over video bytes + exact API metadata body."""
    canonical = json.dumps(
        {"video_sha256": video_sha256, "body": api_body},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepare_upload_request(
    *,
    video_path: str,
    thumbnail_path: str | None,
    title: str,
    description: str,
    hashtags: list[str],
    language: str,
    config: ConfigBundle,
    privacy_status: str = "private",
    allow_public: bool = False,
    scheduled_publish_at: datetime | None = None,
    video_sha256: str | None = None,
) -> UploadRequest:
    """Build normalized UploadRequest + `videos.insert` body + deterministic request_hash."""
    pub = config.settings.publish
    if pub.default_privacy_status != "private":
        raise ValueError("settings.publish.default_privacy_status must be 'private'.")
    if not pub.self_declared_made_for_kids:
        raise ValueError("settings.publish.self_declared_made_for_kids must be true.")

    raw_tags = [tag.lstrip("#") for tag in hashtags]
    resolved_privacy: Literal["private", "public"] = (
        "public" if (allow_public and privacy_status == "public") else "private"
    )
    body = build_videos_insert_body(
        title=title,
        description=description,
        tags=raw_tags,
        language=language or pub.default_language,
        category_id=pub.category_id,
        privacy_status=privacy_status,
        allow_public=allow_public,
        self_declared_made_for_kids=True,
        contains_synthetic_media=pub.contains_synthetic_media,
        scheduled_publish_at=scheduled_publish_at,
    )

    mp4_path = Path(video_path)
    resolved_sha = video_sha256
    if resolved_sha is None and mp4_path.exists():
        resolved_sha = compute_file_sha256(mp4_path)
    req_hash = compute_upload_request_hash(
        video_sha256=resolved_sha or str(video_path),
        api_body=body,
    )

    return UploadRequest(
        video_path=video_path,
        thumbnail_path=thumbnail_path,
        title=str(body["snippet"]["title"]),
        description=str(body["snippet"]["description"]),
        tags=list(body["snippet"]["tags"]),
        language=str(body["snippet"]["defaultLanguage"]),
        category_id=str(body["snippet"]["categoryId"]),
        privacy_status=resolved_privacy,
        allow_explicit_public=bool(allow_public and resolved_privacy == "public"),
        self_declared_made_for_kids=True,
        contains_synthetic_media=bool(body["status"]["containsSyntheticMedia"]),
        scheduled_publish_at=scheduled_publish_at,
        enable_thumbnail_upload=bool(pub.enable_thumbnail_upload),
        enable_caption_track_upload=bool(pub.enable_caption_track_upload),
        request_hash=req_hash,
        api_body=body,
    )
