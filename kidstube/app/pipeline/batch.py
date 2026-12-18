"""Environment-agnostic, resumable batch runner writing MP4 + metadata JSON per video."""

from __future__ import annotations

import gc
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Video
from app.pipeline.runner import (
    PreparedScriptJob,
    TopicSkippedError,
    complete_video_render_stage,
    prepare_video_script_stage,
)
from app.providers.factory import ProviderRegistry, build_providers
from app.render.bgm import resolve_music_style
from app.safety.checker import FrameSafetyChecker
from app.schemas.pipeline import (
    BatchCheckpoint,
    BatchCheckpointItem,
    BatchRunSummary,
    BatchVideoMetadata,
)
from app.scripts.variety import StoredScriptRef, draft_to_ref, load_recent_script_refs
from app.topics.selector import select_batch_topics
from app.topics.trends import refresh_trend_candidates
from app.visuals.assets import MANIFEST_FILENAME, assert_approved_assets_available

logger = get_logger(__name__)

CHECKPOINT_FILENAME = "checkpoint.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _load_or_init_checkpoint(checkpoint_path: Path, n: int) -> BatchCheckpoint:
    if checkpoint_path.exists():
        loaded = BatchCheckpoint.model_validate_json(checkpoint_path.read_text(encoding="utf-8"))
        if loaded.target_n < n:
            loaded.target_n = n
        return loaded
    return BatchCheckpoint(
        batch_id=datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6],
        target_n=n,
        completed_indices=[],
        items=[],
        failed_indices={},
        updated_at=datetime.now(UTC).isoformat(),
    )


def _is_item_valid_on_disk(item: BatchCheckpointItem) -> bool:
    return Path(item.video_path).exists() and Path(item.metadata_path).exists()


def _release_llm_vram(llm_provider: Any) -> None:
    """Unload cached LLM weights and release CUDA memory before Kokoro TTS loads."""
    if hasattr(llm_provider, "unload"):
        llm_provider.unload()
        return
    gc.collect()
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _record_skip(
    *,
    idx: int,
    n: int,
    exc: TopicSkippedError,
    checkpoint: BatchCheckpoint,
    checkpoint_path: Path,
) -> None:
    artifacts = list(getattr(exc, "failure_artifacts", []) or [])
    detail_reason = exc.skip_reason
    if artifacts:
        latest = artifacts[-1]
        checkpoint.failure_artifacts[str(idx)] = artifacts
        preview_text = latest.get("preview", "")[:300]
        detail_reason = (
            f"{exc.skip_reason} "
            f"[artifact={latest.get('path', '')} preview={preview_text!r}]"
        )
    logger.warning(
        "Skipping batch item %d/%d (%s): %s",
        idx + 1,
        n,
        exc.skip_category,
        detail_reason,
    )
    checkpoint.skipped_indices[str(idx)] = detail_reason
    checkpoint.failed_indices[str(idx)] = detail_reason
    checkpoint.skip_counts_by_reason[exc.skip_category] = (
        checkpoint.skip_counts_by_reason.get(exc.skip_category, 0) + 1
    )
    checkpoint.updated_at = datetime.now(UTC).isoformat()
    _atomic_write_text(checkpoint_path, checkpoint.model_dump_json(indent=2))


def run_batch_pipeline(
    config: ConfigBundle,
    session: Session,
    n: int,
    out_dir: Path,
    format_override: str | None = None,
    keep_work_dirs: bool = False,
    providers: ProviderRegistry | None = None,
    frame_checker: FrameSafetyChecker | None = None,
) -> BatchRunSummary:
    """Render N Shorts into `out_dir`, staging LLM scripts once then freeing VRAM before TTS."""
    if n < 1:
        raise ValueError("Batch size --n must be >= 1.")

    resolved_out = out_dir.expanduser().resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    work_root = resolved_out / "_work"
    checkpoint_path = resolved_out / CHECKPOINT_FILENAME

    active_providers = providers or build_providers(config)
    # Fail EARLY in real/curated asset mode if there are no approved assets on disk
    if (
        active_providers.image.provider_name != "mock_image"
        or (config.assets_dir / MANIFEST_FILENAME).exists()
    ):
        assert_approved_assets_available(config)

    checkpoint = _load_or_init_checkpoint(checkpoint_path, n)

    existing_by_idx: dict[int, BatchCheckpointItem] = {
        item.batch_index: item for item in checkpoint.items if _is_item_valid_on_disk(item)
    }
    if config.settings.topics.enable_live_trends_in_batch:
        try:
            refresh_trend_candidates(
                config=config,
                session=session,
                offline=False,
                llm_provider=active_providers.llm,
            )
        except Exception as exc:
            logger.warning("Live trend refresh skipped in batch: %s", exc)

    topic_plan = select_batch_topics(
        config=config,
        session=session,
        n=n,
        format_override=format_override,
        run_suffix=checkpoint.batch_id,
    )
    selected_topics = topic_plan.selected
    logger.info(
        "Topic plan (n=%d, weights=%s, mix=%s)",
        n,
        topic_plan.mix_weights,
        topic_plan.category_counts,
    )

    newly_rendered = 0
    resumed_skipped = 0
    timing_totals: dict[str, float] = {
        "script_sec": 0.0,
        "voice_sec": 0.0,
        "compose_sec": 0.0,
        "render_sec": 0.0,
        "total_sec": 0.0,
    }
    model_load_timings: dict[str, float] = {}

    db_history = load_recent_script_refs(session, limit=config.settings.safety.similarity_window)
    batch_refs: list[StoredScriptRef] = []
    used_hook_types: set[str] = set()

    # Stage A: generate & validate all pending scripts while LLM is loaded once in GPU VRAM
    prepared_jobs: list[tuple[int, str | None, PreparedScriptJob]] = []
    for idx in range(n):
        if idx in existing_by_idx:
            resumed_skipped += 1
            logger.info(
                "Skipping completed batch index %d/%d (%s)",
                idx + 1,
                n,
                existing_by_idx[idx].video_path,
            )
            continue

        chosen_topic = selected_topics[idx]
        seed_id = str((chosen_topic.metadata or {}).get("seed_id") or chosen_topic.source)
        chosen_format = format_override or chosen_topic.format_id

        extra_meta: dict[str, Any] = {"camera_preset_index": idx}
        if used_hook_types and len(used_hook_types) < 7:
            extra_meta["avoid_hook_types"] = sorted(used_hook_types)

        logger.info(
            "Generating script for batch item %d/%d (category=%s, source=%s, title='%s')...",
            idx + 1,
            n,
            chosen_topic.category,
            chosen_topic.source,
            chosen_topic.title,
        )
        try:
            prepared = prepare_video_script_stage(
                config=config,
                session=session,
                topic_seed_id=None,
                format_override=chosen_format,
                topic_candidate=chosen_topic,
                work_root_dir=work_root,
                providers=active_providers,
                recent_scripts=[*db_history, *batch_refs],
                failure_dir=resolved_out / "failures",
                extra_topic_metadata=extra_meta,
            )
        except TopicSkippedError as exc:
            _record_skip(
                idx=idx,
                n=n,
                exc=exc,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
            )
            continue
        except Exception as exc:
            checkpoint.failed_indices[str(idx)] = str(exc)
            checkpoint.updated_at = datetime.now(UTC).isoformat()
            _atomic_write_text(checkpoint_path, checkpoint.model_dump_json(indent=2))
            raise
        used_hook_types.add(prepared.script_draft.hook_type)
        batch_refs.append(draft_to_ref(prepared.script_draft))
        prepared_jobs.append((idx, seed_id, prepared))

    llm_load_sec = getattr(active_providers.llm, "last_model_load_sec", None)
    if isinstance(llm_load_sec, (int, float)):
        model_load_timings["llm_load_sec"] = round(float(llm_load_sec), 3)

    # Free LLM VRAM cleanly before Kokoro TTS loads
    _release_llm_vram(active_providers.llm)

    # Stage B: synthesize voice, compose approved assets, and render MP4s
    for idx, item_seed_id, prepared in prepared_jobs:
        logger.info(
            "Rendering batch item %d/%d (seed=%s, title='%s')...",
            idx + 1,
            n,
            item_seed_id,
            prepared.script_draft.title,
        )
        item_music = resolve_music_style(config.settings.render.bgm_style, batch_index=idx)
        try:
            execution = complete_video_render_stage(
                config=config,
                session=session,
                prepared=prepared,
                frame_checker=frame_checker,
                music_style=item_music,
                batch_index=idx,
            )
        except TopicSkippedError as exc:
            if not keep_work_dirs and prepared.run_dir.exists():
                shutil.rmtree(prepared.run_dir, ignore_errors=True)
            _record_skip(
                idx=idx,
                n=n,
                exc=exc,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
            )
            continue
        except Exception as exc:
            checkpoint.failed_indices[str(idx)] = str(exc)
            checkpoint.updated_at = datetime.now(UTC).isoformat()
            _atomic_write_text(checkpoint_path, checkpoint.model_dump_json(indent=2))
            raise

        stem = f"video_{idx + 1:03d}_{execution.summary.run_id}"
        final_mp4 = resolved_out / f"{stem}.mp4"
        final_thumb = resolved_out / f"{stem}_thumb.png"
        final_meta = resolved_out / f"{stem}.json"

        shutil.copy2(execution.render.video_path, final_mp4)
        shutil.copy2(execution.render.thumbnail_path, final_thumb)
        if execution.render.audio_debug_dir:
            src_debug = Path(execution.render.audio_debug_dir)
            if src_debug.is_dir():
                dest_debug = resolved_out / "audio_debug" / stem
                shutil.copytree(src_debug, dest_debug, dirs_exist_ok=True)

        video_row = session.get(Video, execution.summary.video_id)
        if video_row is not None:
            video_row.video_path = str(final_mp4)
            video_row.thumbnail_path = str(final_thumb)
            session.commit()

        meta = BatchVideoMetadata(
            batch_index=idx,
            run_id=execution.summary.run_id,
            topic_key=execution.topic.topic_key,
            topic_seed_id=seed_id,
            title=execution.script.title,
            description=execution.script.description,
            hashtags=execution.script.hashtags,
            format_id=execution.script.format_id,
            category=execution.topic.category,
            language=execution.script.language,
            hook=execution.script.hook,
            hook_type=execution.script.hook_type,
            lesson_or_fact=execution.script.lesson_or_fact,
            spoken_word_count=execution.script.spoken_word_count,
            duration_sec=execution.render.duration_sec,
            width=execution.render.width,
            height=execution.render.height,
            fps=execution.render.fps,
            characters_used=execution.script.characters_used,
            scenes=execution.script.scenes,
            video_filename=final_mp4.name,
            thumbnail_filename=final_thumb.name,
            providers={
                "llm": execution.providers.llm.provider_name,
                "tts": execution.providers.tts.provider_name,
                "image": execution.providers.image.provider_name,
                "render": execution.render_provider,
                "youtube": execution.providers.youtube.provider_name,
            },
            privacy_status="private",
            self_declared_made_for_kids=True,
            safety_flagged=execution.safety_flagged,
            safety_reasons=execution.safety_reasons,
            stage_timings=execution.stage_timings,
            scene_timings=execution.scene_timings,
            caption_timings=execution.caption_timings,
            scene_composition=execution.scene_composition,
            quality_tags=execution.quality_tags,
            created_at=datetime.now(UTC).isoformat(),
        )
        _atomic_write_text(final_meta, meta.model_dump_json(indent=2))
        for k, val in execution.stage_timings.items():
            timing_totals[k] = round(timing_totals.get(k, 0.0) + float(val), 3)

        if not keep_work_dirs and execution.work_dir.exists():
            shutil.rmtree(execution.work_dir, ignore_errors=True)

        item = BatchCheckpointItem(
            batch_index=idx,
            run_id=execution.summary.run_id,
            topic_seed_id=seed_id,
            format_id=execution.script.format_id,
            title=execution.script.title,
            video_path=str(final_mp4),
            thumbnail_path=str(final_thumb),
            metadata_path=str(final_meta),
        )
        existing_by_idx[idx] = item
        checkpoint.too_short_expanded += execution.too_short_expanded_count
        if execution.failure_artifacts:
            checkpoint.failure_artifacts[str(idx)] = execution.failure_artifacts
        checkpoint.failed_indices.pop(str(idx), None)
        checkpoint.skipped_indices.pop(str(idx), None)
        checkpoint.items = [existing_by_idx[k] for k in sorted(existing_by_idx)]
        checkpoint.completed_indices = sorted(existing_by_idx)
        checkpoint.updated_at = datetime.now(UTC).isoformat()
        _atomic_write_text(checkpoint_path, checkpoint.model_dump_json(indent=2))

        newly_rendered += 1
        logger.info(
            "Batch video %d/%d timings (%s): %s",
            idx + 1,
            n,
            stem,
            execution.stage_timings,
        )

    tts_load_sec = getattr(active_providers.tts, "last_model_load_sec", None)
    if isinstance(tts_load_sec, (int, float)):
        model_load_timings["tts_load_sec"] = round(float(tts_load_sec), 3)

    if not keep_work_dirs and work_root.exists() and not any(work_root.iterdir()):
        work_root.rmdir()

    stage_summary: dict[str, float] = {}
    if newly_rendered > 0:
        for k, total_v in timing_totals.items():
            stage_summary[f"total_{k}"] = round(total_v, 3)
            stage_summary[f"avg_{k}"] = round(total_v / newly_rendered, 3)
    logger.info(
        "Batch timings (%d rendered, model_load=%s, stages=%s, too_short_expanded=%d)",
        newly_rendered,
        model_load_timings,
        stage_summary,
        checkpoint.too_short_expanded,
    )

    final_items = [existing_by_idx[k] for k in sorted(existing_by_idx) if k < n]
    return BatchRunSummary(
        batch_id=checkpoint.batch_id,
        out_dir=str(resolved_out),
        checkpoint_path=str(checkpoint_path),
        requested_n=n,
        newly_rendered=newly_rendered,
        resumed_skipped=resumed_skipped,
        total_completed=len(final_items),
        skipped_count=len(checkpoint.skipped_indices),
        skip_counts_by_reason=dict(checkpoint.skip_counts_by_reason),
        too_short_expanded=checkpoint.too_short_expanded,
        stage_timings_sec=stage_summary,
        model_load_timings_sec=model_load_timings,
        items=final_items,
    )
