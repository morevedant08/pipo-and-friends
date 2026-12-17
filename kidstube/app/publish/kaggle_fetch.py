"""Download Kaggle batch outputs via Kaggle API and register them locally for review."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import ContentAttribute, SafetyResult, Script, Topic, Upload, Video
from app.schemas.pipeline import (
    AssetManifest,
    AssetRecord,
    BatchVideoMetadata,
    FetchSummary,
    KagglePushSummary,
    KaggleStatusSummary,
)
from app.visuals.assets import MANIFEST_FILENAME, load_asset_manifest, save_asset_manifest

logger = get_logger(__name__)

KERNEL_METADATA_FILENAME = "kernel-metadata.json"
DEFAULT_NOTEBOOK_REL = Path("kaggle") / "pipo_friends_batch.ipynb"
_TOKEN_REDACT_RE = re.compile(
    r"(KGAT_[A-Za-z0-9._-]+|gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)"
)
_AUTH_ERROR_MARKERS = (
    "authentication required",
    "unauthorized",
    "401",
    "403",
    "access_token",
    "kaggle_api_token",
    "kaggle auth login",
    "could not find kaggle.json",
    "invalid credentials",
    "forbidden",
)


def _redact_tokens(text: str) -> str:
    """Redact any API/GitHub tokens from CLI output before logging or raising."""
    cleaned = _TOKEN_REDACT_RE.sub("***REDACTED***", text)
    for env_key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "GITHUB_TOKEN", "HF_TOKEN"):
        secret_val = os.environ.get(env_key, "").strip()
        if secret_val:
            cleaned = cleaned.replace(secret_val, "***REDACTED***")
    return cleaned


def _find_kaggle_bin() -> str:
    """Locate the `kaggle` CLI on PATH or raise clear installation instructions."""
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        raise RuntimeError(
            "The `kaggle` CLI was not found on PATH. Install the optional `[tools]` extra "
            "(`pip install -e \".[tools]\"`) or ensure `kaggle` is on PATH "
            "(for local imports without Kaggle, pass `--from-dir <local_dir>` to `fetch`)."
        )
    return kaggle_bin


def _build_kaggle_env(username: str = "") -> dict[str, str]:
    """Return environment for Kaggle CLI relying on native CLI token/config auth."""
    env = os.environ.copy()
    if username.strip() and not env.get("KAGGLE_USERNAME"):
        env["KAGGLE_USERNAME"] = username.strip()
    return env


def _is_auth_error(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in _AUTH_ERROR_MARKERS)


def _run_kaggle_cli(
    args: list[str],
    *,
    username: str = "",
    command_label: str,
) -> subprocess.CompletedProcess[str]:
    """Invoke `kaggle <args>` cleanly with token redaction and clear auth errors."""
    kaggle_bin = _find_kaggle_bin()
    cmd = [kaggle_bin, *args]
    logger.info("Running Kaggle CLI: kaggle %s", " ".join(args))
    proc = subprocess.run(
        cmd,
        env=_build_kaggle_env(username),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        combined = _redact_tokens((proc.stderr or proc.stdout or "").strip())
        if _is_auth_error(combined):
            raise RuntimeError(
                f"Kaggle authentication failed during `{command_label}`. "
                "Authenticate the `kaggle` CLI using `~/.kaggle/access_token` (`KGAT_...`), "
                "set `KAGGLE_API_TOKEN`, run `kaggle auth login`, or use legacy `kaggle.json`."
            )
        raise RuntimeError(f"Kaggle {command_label} failed (code {proc.returncode}):\n{combined}")
    return proc


class KaggleDownloadClient(Protocol):
    """Protocol for downloading Kaggle kernel outputs (mockable in tests)."""

    def download_outputs(self, kernel_slug: str, dest_dir: Path) -> None:
        """Download kernel output artifacts into `dest_dir`."""


class KaggleKernelClient(Protocol):
    """Protocol for pushing notebooks and checking kernel status."""

    def push_kernel(self, push_dir: Path) -> str:
        """Push notebook + `kernel-metadata.json` from `push_dir`."""

    def kernel_status(self, kernel_slug: str) -> str:
        """Return status output for `kernel_slug`."""


class SubprocessKaggleClient:
    """Runs Kaggle CLI commands via subprocess using native Kaggle CLI auth."""

    def __init__(self, username: str = "") -> None:
        self._username = username

    def download_outputs(self, kernel_slug: str, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching Kaggle outputs from '%s' -> %s", kernel_slug, dest_dir)
        _run_kaggle_cli(
            ["kernels", "output", kernel_slug, "-p", str(dest_dir)],
            username=self._username,
            command_label="output download",
        )

    def push_kernel(self, push_dir: Path) -> str:
        logger.info("Pushing Kaggle notebook bundle from %s", push_dir)
        proc = _run_kaggle_cli(
            ["kernels", "push", "-p", str(push_dir)],
            username=self._username,
            command_label="kernels push",
        )
        return _redact_tokens((proc.stdout or proc.stderr or "").strip())

    def kernel_status(self, kernel_slug: str) -> str:
        logger.info("Checking Kaggle kernel status for '%s'", kernel_slug)
        proc = _run_kaggle_cli(
            ["kernels", "status", kernel_slug],
            username=self._username,
            command_label="kernels status",
        )
        return _redact_tokens((proc.stdout or proc.stderr or "").strip())


def _duration_bucket(duration_sec: float) -> str:
    if duration_sec < 38.0:
        return "short_30_38"
    if duration_sec <= 48.0:
        return "medium_38_48"
    return "long_48_60"


def _is_ignored_fetch_path(path: Path, root: Path) -> bool:
    """Ignore any cloned `repo/` or `.git/` directories when importing fetched Kaggle outputs."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(part in {"repo", ".git"} for part in rel_parts)


def _import_downloaded_assets(
    source_dir: Path,
    target_assets_dir: Path,
) -> tuple[int, int]:
    """Import any Kaggle-generated `manifest.json` + PNGs into `assets/` as pending."""
    imported = 0
    skipped = 0
    manifest_files = sorted(
        p
        for p in source_dir.rglob(MANIFEST_FILENAME)
        if not _is_ignored_fetch_path(p, source_dir)
    )
    if not manifest_files:
        return 0, 0

    target_dir = target_assets_dir.expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_manifest_path = target_dir / MANIFEST_FILENAME
    local_manifest = (
        load_asset_manifest(target_dir)
        if target_manifest_path.exists()
        else AssetManifest(assets=[], updated_at="")
    )
    local_by_id: dict[str, AssetRecord] = {rec.asset_id: rec for rec in local_manifest.assets}

    for src_manifest_path in manifest_files:
        try:
            remote_manifest = AssetManifest.model_validate_json(
                src_manifest_path.read_text(encoding="utf-8")
            )
        except Exception:
            logger.debug("Skipping unrecognized manifest file: %s", src_manifest_path)
            continue

        for rec in remote_manifest.assets:
            existing = local_by_id.get(rec.asset_id)
            if (
                existing is not None
                and existing.status == "approved"
                and (target_dir / existing.relative_path).exists()
            ):
                skipped += 1
                continue

            src_png = src_manifest_path.parent / rec.relative_path
            if not src_png.exists():
                # Also look under relative leaf path if flattened by Kaggle output download
                leaf_rel = (
                    Path(rec.character_id) / f"{rec.pose}.png"
                    if rec.kind == "character" and rec.character_id and rec.pose
                    else Path("backgrounds") / f"{rec.name}.png"
                )
                alt_png = src_manifest_path.parent / leaf_rel
                if alt_png.exists():
                    src_png = alt_png
                else:
                    logger.warning("Fetched asset %s missing PNG at %s", rec.asset_id, src_png)
                    continue

            if rec.kind == "character" and rec.character_id and rec.pose:
                pending_rel = f"pending/{rec.character_id}/{rec.pose}.png"
            else:
                pending_rel = f"pending/backgrounds/{rec.name}.png"

            dst_png = target_dir / pending_rel
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_png, dst_png)

            # Imported Kaggle assets ALWAYS stay status="pending" until human approval at /assets
            local_by_id[rec.asset_id] = rec.model_copy(
                update={
                    "relative_path": pending_rel,
                    "status": "pending",
                }
            )
            imported += 1

    if imported:
        local_manifest.assets = sorted(
            local_by_id.values(), key=lambda r: (r.kind != "character", r.asset_id)
        )
        save_asset_manifest(target_dir, local_manifest)

    return imported, skipped


def import_batch_directory(
    dest_dir: Path,
    session: Session,
    assets_dir: Path | None = None,
) -> FetchSummary:
    """Scan `dest_dir` for MP4 + metadata JSON pairs and Kaggle asset manifests."""
    resolved_dir = dest_dir.expanduser().resolve()
    if not resolved_dir.exists():
        raise FileNotFoundError(f"Fetch directory does not exist: {resolved_dir}")

    imported_assets = 0
    skipped_assets = 0
    if assets_dir is not None:
        imported_assets, skipped_assets = _import_downloaded_assets(resolved_dir, assets_dir)

    imported_ids: list[int] = []
    skipped_existing = 0
    audio_debug_dirs = {
        p.parent
        for p in resolved_dir.rglob("*")
        if p.is_file()
        and p.name in {"audio_report.json", "voice.wav", "bgm.wav"}
        and "audio_debug" in p.relative_to(resolved_dir).parts
        and not _is_ignored_fetch_path(p, resolved_dir)
    }

    meta_files = sorted(
        p
        for p in resolved_dir.rglob("*.json")
        if not _is_ignored_fetch_path(p, resolved_dir)
        and "audio_debug" not in p.relative_to(resolved_dir).parts
        and p.name not in {"checkpoint.json", MANIFEST_FILENAME, "audio_report.json"}
        and not p.name.endswith(".tmp")
    )
    for meta_path in meta_files:
        raw_text = meta_path.read_text(encoding="utf-8")
        try:
            meta = BatchVideoMetadata.model_validate_json(raw_text)
        except Exception:
            logger.debug("Skipping non-video JSON file: %s", meta_path)
            continue

        mp4_path = meta_path.parent / meta.video_filename
        if not mp4_path.exists():
            logger.warning("Metadata %s missing video file %s — skipping", meta_path, mp4_path)
            continue

        resolved_providers = {
            "llm": meta.providers.get("llm", "unknown"),
            "tts": meta.providers.get("tts", "unknown"),
            "image": meta.providers.get("image", "unknown"),
            "render": meta.providers.get("render", "ffmpeg"),
            "youtube": meta.providers.get("youtube", "mock"),
        }
        candidate_debug_dir = meta_path.parent / "audio_debug" / mp4_path.stem
        audio_debug_str = str(candidate_debug_dir) if candidate_debug_dir.is_dir() else ""

        thumb_path = meta_path.parent / meta.thumbnail_filename
        existing_video = session.scalar(select(Video).where(Video.run_id == meta.run_id))

        if existing_video is not None:
            existing_upload = session.scalar(
                select(Upload).where(Upload.video_id == existing_video.id)
            )
            if existing_upload is None:
                session.add(
                    Upload(
                        video_id=existing_video.id,
                        provider_name=meta.providers.get("youtube", "mock"),
                        privacy_status="private",
                        self_declared_made_for_kids=True,
                        publish_mode="review_required",
                        review_status="pending_review",
                        metadata_json={
                            "source": "batch_import",
                            "meta_path": str(meta_path),
                            "providers": resolved_providers,
                            "audio_debug_dir": audio_debug_str,
                        },
                    )
                )
                session.commit()
            skipped_existing += 1
            continue

        topic_row = session.scalar(select(Topic).where(Topic.topic_key == meta.topic_key))
        if topic_row is None:
            topic_row = Topic(
                topic_key=meta.topic_key,
                title=meta.title,
                theme=meta.lesson_or_fact,
                format_id=meta.format_id,
                category=meta.category,
                source="kaggle_fetch",
                language=meta.language,
                score=1.0,
                status="fetched",
                metadata_json={"seed_id": meta.topic_seed_id},
            )
            session.add(topic_row)
            session.flush()

        script_row = Script(
            topic_id=topic_row.id,
            title=meta.title,
            format_id=meta.format_id,
            language=meta.language,
            hook=meta.hook,
            hook_type=meta.hook_type,
            scenes_json=[s.model_dump() for s in meta.scenes],
            lesson_or_fact=meta.lesson_or_fact,
            description=meta.description,
            hashtags_json=meta.hashtags,
            prompt_used="imported_from_batch_metadata",
            provider_name=meta.providers.get("llm", "unknown"),
            attempt_number=1,
            spoken_word_count=meta.spoken_word_count,
            estimated_duration_sec=meta.duration_sec,
            status="imported",
        )
        session.add(script_row)
        session.flush()

        video_row = Video(
            run_id=meta.run_id,
            script_id=script_row.id,
            title=meta.title,
            format_id=meta.format_id,
            language=meta.language,
            video_path=str(mp4_path),
            thumbnail_path=str(thumb_path if thumb_path.exists() else mp4_path),
            combined_audio_path="",
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            status="fetched_for_review",
        )
        session.add(video_row)
        session.flush()

        if meta.safety_flagged or meta.safety_reasons:
            session.add(
                SafetyResult(
                    script_id=script_row.id,
                    video_id=video_row.id,
                    stage="script",
                    passed=True,
                    flagged_for_review=meta.safety_flagged,
                    reasons_json=meta.safety_reasons,
                )
            )

        session.add(
            ContentAttribute(
                video_id=video_row.id,
                topic_category=meta.category,
                format_id=meta.format_id,
                hook_type=meta.hook_type,
                duration_sec=meta.duration_sec,
                duration_bucket=_duration_bucket(meta.duration_sec),
                language=meta.language,
                voice_profile=meta.providers.get("tts", "unknown"),
                music_style="playful_marimba",
                characters_json=meta.characters_used,
                posting_hour_utc=None,
                extra_tags_json={
                    "hashtags": meta.hashtags,
                    "source": "kaggle_fetch",
                    "providers": resolved_providers,
                    "audio_debug_dir": audio_debug_str,
                },
            )
        )
        session.add(
            Upload(
                video_id=video_row.id,
                provider_name=meta.providers.get("youtube", "mock"),
                privacy_status="private",
                self_declared_made_for_kids=True,
                publish_mode="review_required",
                review_status="pending_review",
                metadata_json={
                    "source": "kaggle_fetch",
                    "meta_path": str(meta_path),
                    "providers": resolved_providers,
                    "audio_debug_dir": audio_debug_str,
                },
            )
        )
        session.commit()
        imported_ids.append(video_row.id)

    return FetchSummary(
        source=str(resolved_dir),
        dest_dir=str(resolved_dir),
        imported_count=len(imported_ids),
        skipped_existing_count=skipped_existing,
        imported_video_ids=imported_ids,
        imported_assets_count=imported_assets,
        skipped_existing_assets_count=skipped_assets,
        audio_debug_count=len(audio_debug_dirs),
    )


def fetch_kaggle_batch(
    config: ConfigBundle,
    session: Session,
    kernel_slug: str | None = None,
    out_dir: Path | None = None,
    from_dir: Path | None = None,
    client: KaggleDownloadClient | None = None,
) -> FetchSummary:
    """Download Kaggle outputs (or read `--from-dir`) and register videos + pending assets."""
    if from_dir is not None:
        summary = import_batch_directory(from_dir, session, assets_dir=config.assets_dir)
        summary.source = f"local_dir:{from_dir}"
        return summary

    resolved_slug = resolve_kaggle_kernel_slug(config, kernel_slug)

    raw_dest = out_dir or Path(config.settings.kaggle.local_fetch_dir)
    dest_dir = raw_dest if raw_dest.is_absolute() else (config.root_dir / raw_dest)
    dest_dir = dest_dir.resolve()

    dl_client = client or SubprocessKaggleClient(username=config.env.kaggle_username)
    dl_client.download_outputs(resolved_slug, dest_dir)

    summary = import_batch_directory(dest_dir, session, assets_dir=config.assets_dir)
    summary.source = f"kaggle:{resolved_slug}"
    return summary


def resolve_kaggle_kernel_slug(
    config: ConfigBundle,
    kernel_slug: str | None = None,
) -> str:
    """Resolve `<owner>/<slug>` from CLI flag, KAGGLE_KERNEL_SLUG + KAGGLE_USERNAME, or settings."""
    raw = (
        kernel_slug or config.env.kaggle_kernel_slug or config.settings.kaggle.kernel_slug
    ).strip()
    if not raw:
        raise ValueError(
            "Missing Kaggle kernel slug. Pass `--kernel <user/slug>` or set KAGGLE_KERNEL_SLUG "
            "in .env (plus KAGGLE_USERNAME if omitting `<user>/`)."
        )
    if "/" in raw:
        owner, slug_name = (part.strip() for part in raw.split("/", 1))
        if not owner or not slug_name:
            raise ValueError(
                f"Invalid Kaggle kernel slug '{raw}'. Expected `<username>/<slug>` or `<slug>`."
            )
        return f"{owner}/{slug_name}"

    owner = config.env.kaggle_username.strip()
    if not owner:
        raise ValueError(
            f"Missing KAGGLE_USERNAME in .env to qualify KAGGLE_KERNEL_SLUG '{raw}' "
            "as `<username>/<slug>`."
        )
    return f"{owner}/{raw}"


def build_kernel_metadata(
    kernel_slug: str,
    code_file: str = "pipo_friends_batch.ipynb",
) -> dict[str, Any]:
    """Build Kaggle `kernel-metadata.json` payload (private notebook, GPU + internet enabled)."""
    slug_name = kernel_slug.split("/", 1)[-1]
    title = slug_name.replace("-", " ").replace("_", " ").strip().title()
    if len(title) < 5:
        title = "Pipo Friends Batch"
    return {
        "id": kernel_slug,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def write_kernel_metadata(
    config: ConfigBundle,
    kernel_slug: str,
    out_path: Path | None = None,
) -> Path:
    """Write `kaggle/kernel-metadata.json` from resolved username + kernel slug."""
    target = out_path or (config.root_dir / "kaggle" / KERNEL_METADATA_FILENAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_kernel_metadata(kernel_slug=kernel_slug)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def prepare_notebook_with_params(
    notebook_path: Path,
    dest_notebook_path: Path,
    mode: Literal["assets", "batch", "check"],
    batch_n: int | None = None,
) -> Path:
    """Write a temporary notebook copy with explicit MODE and optional BATCH_N."""
    if not notebook_path.exists():
        raise FileNotFoundError(f"Kaggle notebook not found: {notebook_path}")

    nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    mode_replaced = False
    batch_replaced = batch_n is None

    for cell in nb_data.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        raw_src = cell.get("source", "")
        src_text = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        if not re.search(r"^MODE\s*=", src_text, flags=re.MULTILINE):
            continue

        updated = re.sub(
            r"^MODE\s*=.*$",
            f'MODE = "{mode}"',
            src_text,
            count=1,
            flags=re.MULTILINE,
        )
        mode_replaced = True
        if batch_n is not None and re.search(r"^BATCH_N\s*=", updated, flags=re.MULTILINE):
            updated = re.sub(
                r"^BATCH_N\s*=.*$",
                f"BATCH_N = {batch_n}",
                updated,
                count=1,
                flags=re.MULTILINE,
            )
            batch_replaced = True
        cell["source"] = updated.splitlines(keepends=True)
        break

    if not mode_replaced or not batch_replaced:
        raise ValueError(
            f"Notebook {notebook_path} is missing expected MODE / BATCH_N assignments."
        )

    dest_notebook_path.parent.mkdir(parents=True, exist_ok=True)
    dest_notebook_path.write_text(json.dumps(nb_data, indent=1) + "\n", encoding="utf-8")
    return dest_notebook_path


def push_kaggle_notebook(
    config: ConfigBundle,
    mode: Literal["assets", "batch", "check"],
    batch_n: int | None = None,
    kernel_slug: str | None = None,
    client: KaggleKernelClient | None = None,
) -> KagglePushSummary:
    """Generate `kaggle/kernel-metadata.json` and push a temp parameterized notebook copy."""
    if mode not in {"assets", "batch", "check"}:
        raise ValueError(
            f"Unsupported Kaggle push mode '{mode}'. Expected 'assets', 'batch', or 'check'."
        )
    if batch_n is not None and batch_n < 1:
        raise ValueError("--n must be >= 1.")

    resolved_slug = resolve_kaggle_kernel_slug(config, kernel_slug)
    src_notebook = config.root_dir / DEFAULT_NOTEBOOK_REL
    if not src_notebook.exists():
        raise FileNotFoundError(f"Kaggle notebook not found: {src_notebook}")

    meta_path = write_kernel_metadata(config, resolved_slug)
    runner = client or SubprocessKaggleClient(username=config.env.kaggle_username)

    with tempfile.TemporaryDirectory(prefix="kidstube_kaggle_push_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        shutil.copy2(meta_path, tmp_path / KERNEL_METADATA_FILENAME)
        prepare_notebook_with_params(
            notebook_path=src_notebook,
            dest_notebook_path=tmp_path / src_notebook.name,
            mode=mode,
            batch_n=batch_n,
        )
        output = runner.push_kernel(tmp_path)

    return KagglePushSummary(
        kernel_slug=resolved_slug,
        mode=mode,
        batch_n=batch_n,
        metadata_path=str(meta_path),
        notebook_path=str(src_notebook),
        output=output,
    )


def get_kaggle_kernel_status(
    config: ConfigBundle,
    kernel_slug: str | None = None,
    client: KaggleKernelClient | None = None,
) -> KaggleStatusSummary:
    """Query Kaggle kernel status via `kaggle kernels status`."""
    resolved_slug = resolve_kaggle_kernel_slug(config, kernel_slug)
    runner = client or SubprocessKaggleClient(username=config.env.kaggle_username)
    status_output = runner.kernel_status(resolved_slug)
    return KaggleStatusSummary(
        kernel_slug=resolved_slug,
        status_output=status_output,
    )
