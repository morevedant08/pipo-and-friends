"""YouTube Data API v3 Desktop/Installed-App OAuth helpers, whoami, and diagnostics."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Upload

logger = get_logger(__name__)

# Minimal upload + read-only channel/status inspection scopes (strictly Phase 4 default)
YOUTUBE_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
)
YOUTUBE_ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"
YOUTUBE_SCOPES_WITH_ANALYTICS: tuple[str, ...] = (
    *YOUTUBE_SCOPES,
    YOUTUBE_ANALYTICS_SCOPE,
)

_OAUTH_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'("(?:access_token|refresh_token|client_secret|id_token)"\s*:\s*")[^"]+(")'),
    re.compile(r"\b(ya29\.[A-Za-z0-9\-_]+|1//[A-Za-z0-9\-_]+|GOCSPX-[A-Za-z0-9\-_]+)\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
)


class YouTubeAuthError(RuntimeError):
    """Raised when OAuth credentials or client secrets are missing or invalid."""


class YouTubeTokenExpiredError(YouTubeAuthError):
    """Raised when a Testing-status (7-day) or revoked refresh token requires re-auth."""


def scrub_oauth_secrets(text: str) -> str:
    """Redact OAuth tokens, client secrets, and Bearer headers before logging or displaying."""
    cleaned = str(text)
    cleaned = _OAUTH_SECRET_PATTERNS[0].sub(r"\1***REDACTED***\2", cleaned)
    cleaned = _OAUTH_SECRET_PATTERNS[1].sub("***REDACTED***", cleaned)
    cleaned = _OAUTH_SECRET_PATTERNS[2].sub(r"\1***REDACTED***", cleaned)
    return cleaned


def _import_google_auth_deps() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import lightweight Google OAuth and YouTube API packages."""
    try:
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise YouTubeAuthError(
            "Missing optional [youtube] dependencies (google-api-python-client, "
            "google-auth-oauthlib, google-auth-httplib2). Install them with: "
            "pip install -e \".[youtube]\""
        ) from exc
    return Credentials, Request, RefreshError, InstalledAppFlow, build


def resolve_oauth_paths(config: ConfigBundle) -> tuple[Path, Path]:
    """Return expanded `(client_secret_path, token_path)` stored outside the Git repository."""
    raw_secret = (
        config.env.youtube_client_secrets_file.strip()
        or config.settings.publish.client_secrets_path
        or "~/.kidstube/youtube/client_secret.json"
    )
    raw_token = (
        config.env.youtube_token_file.strip()
        or config.settings.publish.token_path
        or "~/.kidstube/youtube/token.json"
    )
    secret_path = Path(raw_secret).expanduser().resolve()
    token_path = Path(raw_token).expanduser().resolve()
    return secret_path, token_path


def ensure_secure_youtube_dir(path: Path) -> None:
    """Ensure credential directory exists with owner-only `0700` permissions."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        logger.debug("Could not chmod 700 on directory %s", path)


def write_secure_token_file(token_path: Path, token_json: str) -> None:
    """Write OAuth token JSON cleanly outside the repo with strict `0600` permissions."""
    ensure_secure_youtube_dir(token_path.parent)
    token_path.write_text(token_json, encoding="utf-8")
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        logger.debug("Could not chmod 600 on token file %s", token_path)


def _is_mode_secure(path: Path, *, is_dir: bool) -> tuple[bool, str]:
    """Verify owner-only POSIX permissions (`0700` for dirs, `0600` for files)."""
    mode = stat.S_IMODE(path.stat().st_mode)
    if is_dir:
        ok = (mode & 0o077) == 0 and (mode & 0o700) == 0o700
        expected = "0700"
    else:
        ok = (mode & 0o177) == 0 and (mode & 0o600) == 0o600
        expected = "0600"
    return ok, f"mode={oct(mode)} (expected {expected})"


def run_oauth_local_flow(
    config: ConfigBundle,
    *,
    flow_factory: Callable[..., Any] | None = None,
    port: int = 0,
    open_browser: bool = True,
    include_analytics: bool = False,
) -> Path:
    """Execute Installed-App / Desktop OAuth flow and save token to `~/.kidstube/youtube/`."""
    secret_path, token_path = resolve_oauth_paths(config)
    if not secret_path.exists():
        raise YouTubeAuthError(
            f"OAuth client secret file not found at '{secret_path}'. "
            "Download your Desktop app OAuth JSON from Google Cloud Console and save it there "
            "(see docs/YOUTUBE_SETUP.md)."
        )
    ensure_secure_youtube_dir(secret_path.parent)
    try:
        os.chmod(secret_path, 0o600)
    except OSError:
        pass

    if flow_factory is None:
        _, _, _, installed_flow_cls, _ = _import_google_auth_deps()
        flow_factory = installed_flow_cls.from_client_secrets_file

    requested_scopes = list(YOUTUBE_SCOPES_WITH_ANALYTICS if include_analytics else YOUTUBE_SCOPES)
    flow = flow_factory(str(secret_path), scopes=requested_scopes)
    logger.info("Starting Desktop OAuth browser flow for YouTube scopes: %s", requested_scopes)
    try:
        creds = flow.run_local_server(
            port=port,
            access_type="offline",
            prompt="consent",
            open_browser=open_browser,
        )
    except Exception as exc:
        raise YouTubeAuthError(
            f"YouTube OAuth authorization failed: {scrub_oauth_secrets(str(exc))}"
        ) from exc

    token_json = creds.to_json() if hasattr(creds, "to_json") else str(creds)
    write_secure_token_file(token_path, token_json)
    logger.info("Saved YouTube OAuth token outside repository at '%s' (chmod 600).", token_path)
    return token_path


def _looks_like_invalid_grant(exc: Exception) -> bool:
    text = str(exc).lower()
    return "invalid_grant" in text or "token has been expired or revoked" in text


def load_valid_credentials(
    config: ConfigBundle,
    *,
    credentials_factory: Callable[..., Any] | None = None,
    request_factory: Callable[..., Any] | None = None,
    allow_refresh: bool = True,
    scopes: Sequence[str] | None = None,
) -> Any:
    """Load OAuth credentials from token file, refreshing cleanly and surfacing expiry guidance."""
    _secret_path, token_path = resolve_oauth_paths(config)
    if not token_path.exists():
        raise YouTubeAuthError(
            f"YouTube OAuth token not found at '{token_path}'. Run `kidstube youtube auth` first."
        )

    if credentials_factory is None or request_factory is None:
        creds_cls, req_cls, refresh_err_cls, _, _ = _import_google_auth_deps()
        if credentials_factory is None:
            credentials_factory = creds_cls.from_authorized_user_file
        if request_factory is None:
            request_factory = req_cls
    else:
        refresh_err_cls = Exception

    target_scopes = list(scopes) if scopes is not None else list(YOUTUBE_SCOPES)
    creds = credentials_factory(str(token_path), scopes=target_scopes)
    if getattr(creds, "valid", False):
        return creds

    if allow_refresh and getattr(creds, "expired", False) and getattr(creds, "refresh_token", None):
        try:
            creds.refresh(request_factory())
        except Exception as exc:
            if isinstance(exc, refresh_err_cls) or _looks_like_invalid_grant(exc):
                raise YouTubeTokenExpiredError(
                    "YouTube OAuth refresh token has expired or been revoked "
                    "(Google OAuth apps in 'Testing' status issue 7-day refresh tokens). "
                    "Re-run `kidstube youtube auth` to sign in again."
                ) from exc
            raise YouTubeAuthError(
                f"Failed to refresh YouTube OAuth token: {scrub_oauth_secrets(str(exc))}. "
                "Re-run `kidstube youtube auth`."
            ) from exc
        if hasattr(creds, "to_json"):
            write_secure_token_file(token_path, creds.to_json())
        return creds

    if getattr(creds, "expired", False):
        raise YouTubeTokenExpiredError(
            "YouTube OAuth token is expired and no usable refresh token is present. "
            "Re-run `kidstube youtube auth`."
        )
    return creds


def build_youtube_service(
    config: ConfigBundle,
    *,
    service_builder: Callable[..., Any] | None = None,
    credentials: Any | None = None,
) -> Any:
    """Construct an authenticated YouTube Data API v3 resource client."""
    creds = credentials or load_valid_credentials(config)
    if service_builder is None:
        _, _, _, _, discovery_build = _import_google_auth_deps()
        service_builder = discovery_build
    return service_builder("youtube", "v3", credentials=creds, cache_discovery=False)


def token_has_analytics_scope(config: ConfigBundle) -> bool:
    """Return True if the stored OAuth token includes `yt-analytics.readonly`."""
    import json

    _secret_path, token_path = resolve_oauth_paths(config)
    if not token_path.exists():
        return False
    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
        scopes = data.get("scopes") or []
        return YOUTUBE_ANALYTICS_SCOPE in scopes
    except Exception:
        return False


def build_youtube_analytics_service(
    config: ConfigBundle,
    *,
    service_builder: Callable[..., Any] | None = None,
    credentials: Any | None = None,
) -> Any:
    """Construct an authenticated YouTube Analytics API v2 client (`yt-analytics.readonly`)."""
    creds = credentials or load_valid_credentials(
        config,
        scopes=[*YOUTUBE_SCOPES, YOUTUBE_ANALYTICS_SCOPE],
    )
    if service_builder is None:
        _, _, _, _, discovery_build = _import_google_auth_deps()
        service_builder = discovery_build
    return service_builder("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)


def get_authenticated_channel(
    config: ConfigBundle,
    *,
    service: Any | None = None,
) -> dict[str, Any]:
    """Query `channels.list(mine=True)` and verify identity against `Pipo & Friends` config."""
    yt_service = service or build_youtube_service(config)
    resp = (
        yt_service.channels()
        .list(part="snippet,status", mine=True)
        .execute()
    )
    items = list(resp.get("items") or [])
    if not items:
        raise YouTubeAuthError(
            "Authenticated Google account has no active YouTube channel. "
            "Create the 'Pipo & Friends' channel in YouTube Studio first."
        )
    item = items[0]
    snippet = item.get("snippet") or {}
    status = item.get("status") or {}
    channel_id = str(item.get("id") or "")
    channel_title = str(snippet.get("title") or "")
    custom_url = str(snippet.get("customUrl") or "")

    expected_title = config.settings.publish.expected_channel_title.strip()
    expected_id = config.settings.publish.expected_channel_id.strip()
    matches_title = (
        True if not expected_title else channel_title.strip().lower() == expected_title.lower()
    )
    matches_id = True if not expected_id else channel_id == expected_id
    return {
        "channel_id": channel_id,
        "channel_title": channel_title,
        "custom_url": custom_url,
        "made_for_kids": status.get("madeForKids"),
        "expected_channel_title": expected_title,
        "expected_channel_id": expected_id,
        "matches_expected_channel": bool(matches_title and matches_id),
    }


def count_uploads_today_utc(session: Session) -> int:
    """Count real/scheduled uploads completed today (UTC) against the daily upload cap."""
    today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    stmt = (
        select(func.count(Upload.id))
        .where(Upload.uploaded_at.is_not(None))
        .where(Upload.uploaded_at >= today_start)
        .where(Upload.youtube_video_id.is_not(None))
    )
    return int(session.scalar(stmt) or 0)


def run_youtube_doctor(
    config: ConfigBundle,
    session: Session | None = None,
    *,
    service: Any | None = None,
) -> dict[str, Any]:
    """Run local OAuth, permissions, API reachability, guardrail, and quota checks."""
    secret_path, token_path = resolve_oauth_paths(config)
    checks: list[dict[str, Any]] = []

    # 1. Directory & client_secret.json permissions + existence
    cred_dir = secret_path.parent
    if not cred_dir.exists():
        checks.append(
            {
                "name": "credentials_dir",
                "ok": False,
                "detail": f"Missing directory '{cred_dir}' (create with chmod 700).",
            }
        )
    else:
        dir_ok, dir_msg = _is_mode_secure(cred_dir, is_dir=True)
        checks.append(
            {
                "name": "credentials_dir",
                "ok": dir_ok,
                "detail": f"{cred_dir} ({dir_msg})",
            }
        )

    if not secret_path.exists():
        checks.append(
            {
                "name": "client_secret_file",
                "ok": False,
                "detail": f"Missing '{secret_path}' (download Desktop OAuth JSON).",
            }
        )
    else:
        sec_ok, sec_msg = _is_mode_secure(secret_path, is_dir=False)
        checks.append(
            {
                "name": "client_secret_file",
                "ok": sec_ok,
                "detail": f"{secret_path} ({sec_msg})",
            }
        )

    # 2. OAuth token file & validity/refresh check
    creds: Any = None
    if not token_path.exists():
        checks.append(
            {
                "name": "oauth_token",
                "ok": False,
                "detail": f"Missing '{token_path}'. Run `kidstube youtube auth`.",
            }
        )
    else:
        tok_ok, tok_msg = _is_mode_secure(token_path, is_dir=False)
        if service is not None:
            checks.append(
                {
                    "name": "oauth_token",
                    "ok": tok_ok,
                    "detail": f"{token_path} ({tok_msg})",
                }
            )
        else:
            try:
                creds = load_valid_credentials(config)
                checks.append(
                    {
                        "name": "oauth_token",
                        "ok": tok_ok,
                        "detail": f"Valid/refreshed token at '{token_path}' ({tok_msg})",
                    }
                )
            except YouTubeAuthError as exc:
                checks.append(
                    {
                        "name": "oauth_token",
                        "ok": False,
                        "detail": str(exc),
                    }
                )

    # 3. API reachability + channel identity check
    channel_info: dict[str, Any] | None = None
    if service is not None or creds is not None:
        try:
            yt_service = service or build_youtube_service(config, credentials=creds)
            channel_info = get_authenticated_channel(config, service=yt_service)
            match_ok = bool(channel_info["matches_expected_channel"])
            checks.append(
                {
                    "name": "youtube_api_channel",
                    "ok": match_ok,
                    "detail": (
                        f"Reachable: '{channel_info['channel_title']}' "
                        f"({channel_info['channel_id']})"
                        + (
                            ""
                            if match_ok
                            else f" — expected '{channel_info['expected_channel_title']}'"
                        )
                    ),
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": "youtube_api_channel",
                    "ok": False,
                    "detail": scrub_oauth_secrets(str(exc)),
                }
            )
    else:
        checks.append(
            {
                "name": "youtube_api_channel",
                "ok": False,
                "detail": "Skipped (no valid OAuth token yet).",
            }
        )

    # 4. Made-for-Kids + Private defaults
    pub_cfg = config.settings.publish
    guard_ok = (
        pub_cfg.default_privacy_status == "private"
        and pub_cfg.self_declared_made_for_kids is True
        and pub_cfg.publish_mode == "review_required"
    )
    checks.append(
        {
            "name": "safety_defaults",
            "ok": guard_ok,
            "detail": (
                f"privacy={pub_cfg.default_privacy_status}, "
                f"made_for_kids={pub_cfg.self_declared_made_for_kids}, "
                f"publish_mode={pub_cfg.publish_mode}, "
                f"containsSyntheticMedia={pub_cfg.contains_synthetic_media}"
            ),
        }
    )

    # 5. Daily cap & verified API quota budget summary
    used_today = count_uploads_today_utc(session) if session is not None else 0
    cap = pub_cfg.daily_upload_cap
    thumb_flag = "enabled" if pub_cfg.enable_thumbnail_upload else "off"
    cap_flag = "enabled" if pub_cfg.enable_caption_track_upload else "off"
    checks.append(
        {
            "name": "daily_cap_and_quota",
            "ok": used_today < cap,
            "detail": (
                f"daily_uploads={used_today}/{cap} | "
                "videos.insert=1 unit/call (100/day upload bucket), "
                f"thumbnails.set=50 units ({thumb_flag}), "
                f"captions.insert=400 units ({cap_flag})"
            ),
        }
    )

    return {
        "healthy": all(bool(item["ok"]) for item in checks),
        "provider": config.effective_youtube_provider,
        "scopes": list(YOUTUBE_SCOPES),
        "channel": channel_info,
        "checks": checks,
    }
