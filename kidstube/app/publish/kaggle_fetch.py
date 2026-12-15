"""Download Kaggle batch outputs via Kaggle API and register them locally for review."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import ContentAttribute, SafetyResult, Script, Topic, Upload, Video
from app.schemas.pipeline import BatchVideoMetadata, FetchSummary

logger = get_logger(__name__)


class KaggleDownloadClient(Protocol):
    """Protocol for downloading Kaggle kernel outputs (mockable in tests)."""

    def download_outputs(self, kernel_slug: str, dest_dir: Path) -> None:
        """Download kernel output artifacts into `dest_dir`."""


class SubprocessKaggleClient:
    """Downloads kernel outputs via the official `kaggle` CLI."""

    def __init__(self, username: str = "", api_key: str = "") -> None:
        self._username = username
        self._api_key = api_key

    def download_outputs(self, kernel_slug: str, dest_dir: Path) -> None:
        kaggle_bin = shutil.which("kaggle")
        if not kaggle_bin:
            raise RuntimeError(
                "The `kaggle` CLI was not found on PATH. Install it (`pip install kaggle`) "
                "or pass `--from-dir <local_dir>` to import downloaded outputs."
            )
        dest_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if self._username:
            env["KAGGLE_USERNAME"] = self._username
        if self._api_key:
            env["KAGGLE_KEY"] = self._api_key

        cmd = [kaggle_bin, "kernels", "output", kernel_slug, "-p", str(dest_dir)]
        logger.info("Fetching Kaggle outputs from '%s' -> %s", kernel_slug, dest_dir)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = proc.stderr or proc.stdout
            raise RuntimeError(
                f"Kaggle output download failed (code {proc.returncode}):\n{err_msg}"
            )


def _duration_bucket(duration_sec: float) -> str:
    if duration_sec < 38.0:
        return "short_30_38"
    if duration_sec <= 48.0:
        return "medium_38_48"
    return "long_48_60"


def import_batch_directory(dest_dir: Path, session: Session) -> FetchSummary:
    """Scan `dest_dir` for MP4 + metadata JSON pairs and queue them for Mac review."""
    resolved_dir = dest_dir.expanduser().resolve()
    if not resolved_dir.exists():
        raise FileNotFoundError(f"Fetch directory does not exist: {resolved_dir}")

    imported_ids: list[int] = []
    skipped_existing = 0

    meta_files = sorted(
        p
        for p in resolved_dir.rglob("*.json")
        if p.name != "checkpoint.json" and not p.name.endswith(".tmp")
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
                        metadata_json={"source": "batch_import", "meta_path": str(meta_path)},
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
                extra_tags_json={"hashtags": meta.hashtags, "source": "kaggle_fetch"},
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
                metadata_json={"source": "kaggle_fetch", "meta_path": str(meta_path)},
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
    )


def fetch_kaggle_batch(
    config: ConfigBundle,
    session: Session,
    kernel_slug: str | None = None,
    out_dir: Path | None = None,
    from_dir: Path | None = None,
    client: KaggleDownloadClient | None = None,
) -> FetchSummary:
    """Download Kaggle outputs (or read `--from-dir`) and register them in SQLite."""
    if from_dir is not None:
        summary = import_batch_directory(from_dir, session)
        summary.source = f"local_dir:{from_dir}"
        return summary

    resolved_slug = (
        kernel_slug or config.env.kaggle_kernel_slug or config.settings.kaggle.kernel_slug
    )
    if not resolved_slug:
        raise ValueError(
            "Missing Kaggle kernel slug. Pass `--kernel <user/slug>`, set KAGGLE_KERNEL_SLUG "
            "in .env, or use `--from-dir <local_dir>`."
        )

    raw_dest = out_dir or Path(config.settings.kaggle.local_fetch_dir)
    dest_dir = raw_dest if raw_dest.is_absolute() else (config.root_dir / raw_dest)
    dest_dir = dest_dir.resolve()

    dl_client = client or SubprocessKaggleClient(
        username=config.env.kaggle_username,
        api_key=config.env.kaggle_key,
    )
    dl_client.download_outputs(resolved_slug, dest_dir)

    summary = import_batch_directory(dest_dir, session)
    summary.source = f"kaggle:{resolved_slug}"
    return summary
