"""Curated character pose & background asset library management (`assets/manifest.json`)."""

from __future__ import annotations

import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.base import ImageProvider
from app.providers.factory import build_providers
from app.providers.flux_image import Flux2KleinImageProvider
from app.providers.mock_image import render_mock_background, render_mock_character_pose
from app.schemas.config import BackgroundSpec, CharacterBible, CharacterPoseSpec, CharacterProfile
from app.schemas.pipeline import (
    AssetBuildSummary,
    AssetDecisionResult,
    AssetManifest,
    AssetRecord,
)
from app.scripts.validator import find_blocklist_matches

logger = get_logger(__name__)

MANIFEST_FILENAME = "manifest.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def load_asset_manifest(assets_dir: Path) -> AssetManifest:
    """Load `assets/manifest.json` or raise FileNotFoundError if absent."""
    manifest_path = assets_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Asset manifest not found: {manifest_path}")
    return AssetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def save_asset_manifest(assets_dir: Path, manifest: AssetManifest) -> Path:
    """Atomically write `assets/manifest.json`."""
    manifest.updated_at = datetime.now(UTC).isoformat()
    manifest_path = assets_dir / MANIFEST_FILENAME
    _atomic_write_text(manifest_path, manifest.model_dump_json(indent=2))
    return manifest_path


def validate_asset_prompt(prompt: str, config: ConfigBundle) -> None:
    """Enforce zero copyrighted IP, brands, or unsafe terms in asset prompts."""
    checks: list[tuple[str, list[str]]] = [
        ("violence", config.blocklist.violence),
        ("fear", config.blocklist.fear),
        ("adult_themes", config.blocklist.adult_themes),
        ("unsafe_acts", config.blocklist.unsafe_acts),
    ]
    if config.settings.safety.block_copyrighted_terms:
        checks.extend(
            [
                ("copyrighted_ip", config.blocklist.copyrighted_ip),
                ("brands", config.blocklist.brands),
            ]
        )
    for category, terms in checks:
        hits = find_blocklist_matches(prompt, terms)
        if hits:
            raise ValueError(
                f"Asset prompt rejected by blocklist ({category}): {', '.join(hits)}"
            )


def build_character_pose_prompt(
    char: CharacterProfile,
    pose: CharacterPoseSpec,
    bible: CharacterBible,
) -> str:
    """Build an original solid-background prompt for character pose generation."""
    return (
        f"{char.fixed_image_prompt}, {pose.prompt_hint}, "
        "centered full-body character on a plain solid white background, "
        "no scenery, isolated character, "
        f"{bible.art_style.prompt_suffix}"
    )


def build_background_prompt(bg: BackgroundSpec, bible: CharacterBible) -> str:
    """Build an original 9:16 storybook background prompt with zero characters."""
    return f"{bg.prompt}, {bible.art_style.prompt_suffix}"


def _pending_relative_path(kind: str, character_id: str | None, name: str) -> str:
    if kind == "character" and character_id:
        return f"pending/{character_id}/{name}.png"
    return f"pending/backgrounds/{name}.png"


def _approved_relative_path(kind: str, character_id: str | None, name: str) -> str:
    if kind == "character" and character_id:
        return f"{character_id}/{name}.png"
    return f"backgrounds/{name}.png"


def _rejected_relative_path(kind: str, character_id: str | None, name: str) -> str:
    if kind == "character" and character_id:
        return f"rejected/{character_id}/{name}.png"
    return f"rejected/backgrounds/{name}.png"


def _raw_relative_path(kind: str, character_id: str | None, name: str) -> str:
    if kind == "character" and character_id:
        return f"raw/{character_id}/{name}.png"
    return f"raw/backgrounds/{name}.png"


def _generate_single_asset_file(
    kind: str,
    character: CharacterProfile | None,
    pose_name: str,
    prompt: str,
    seed: int,
    assets_dir: Path,
    config: ConfigBundle,
    provider: ImageProvider,
) -> tuple[str, str]:
    """Generate one asset into `assets/pending/...` and return (relative_path, model_id)."""
    validate_asset_prompt(prompt, config)
    char_id = character.id if character else None
    rel_pending = _pending_relative_path(kind, char_id, pose_name)
    out_path = assets_dir / rel_pending
    raw_path = assets_dir / _raw_relative_path(kind, char_id, pose_name)

    if isinstance(provider, Flux2KleinImageProvider):
        model_name = provider.model_id
        if kind == "character":
            provider.generate_character_pose(
                prompt=prompt,
                raw_path=raw_path,
                output_path=out_path,
                gen_width=config.assets.generation_width,
                gen_height=config.assets.generation_height,
                max_dim=config.assets.max_character_dim,
                seed=seed,
            )
        else:
            provider.generate_background(
                prompt=prompt,
                output_path=out_path,
                gen_width=config.assets.bg_generation_width,
                gen_height=config.assets.bg_generation_height,
                target_width=config.assets.background_width,
                target_height=config.assets.background_height,
                seed=seed,
            )
        return rel_pending, model_name

    # Mock Pillow asset path
    if kind == "character":
        assert character is not None
        render_mock_character_pose(
            char=character,
            pose=pose_name,
            output_path=out_path,
            max_dim=config.assets.max_character_dim,
        )
    else:
        render_mock_background(
            bg_id=pose_name,
            output_path=out_path,
            width=config.assets.background_width,
            height=config.assets.background_height,
        )
    return rel_pending, "mock_pillow"


def _asset_counts(manifest: AssetManifest) -> tuple[int, int, int]:
    pending = sum(1 for a in manifest.assets if a.status == "pending")
    approved = sum(1 for a in manifest.assets if a.status == "approved")
    rejected = sum(1 for a in manifest.assets if a.status == "rejected")
    return pending, approved, rejected


def build_asset_library(
    config: ConfigBundle,
    assets_dir: Path | None = None,
    image_provider: ImageProvider | None = None,
    only_missing: bool = False,
    base_seed: int | None = None,
    force_mock: bool = False,
) -> AssetBuildSummary:
    """Generate character poses and backgrounds with status='pending' for human curation."""
    target_dir = (assets_dir or config.assets_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest = (
        load_asset_manifest(target_dir)
        if manifest_path.exists()
        else AssetManifest(assets=[], updated_at=datetime.now(UTC).isoformat())
    )
    by_id: dict[str, AssetRecord] = {rec.asset_id: rec for rec in manifest.assets}

    if image_provider is not None:
        active_provider = image_provider
    elif force_mock:
        from app.providers.mock_image import MockImageProvider

        active_provider = MockImageProvider()
    else:
        active_provider = build_providers(config).image

    seed_cursor = base_seed if base_seed is not None else config.assets.base_seed
    newly_generated = 0
    skipped_existing = 0
    model_used = (
        active_provider.model_id
        if isinstance(active_provider, Flux2KleinImageProvider)
        else "mock_pillow"
    )

    poses = config.assets.character_poses
    backgrounds = config.assets.backgrounds

    # 1. Character poses
    for char in config.character_bible.characters:
        for pose in poses:
            asset_id = f"{char.id}__{pose.id}"
            existing = by_id.get(asset_id)
            if (
                only_missing
                and existing is not None
                and existing.status != "rejected"
                and (target_dir / existing.relative_path).exists()
            ):
                skipped_existing += 1
                seed_cursor += 1
                continue

            prompt = build_character_pose_prompt(char, pose, config.character_bible)
            rel_path, model_used = _generate_single_asset_file(
                kind="character",
                character=char,
                pose_name=pose.id,
                prompt=prompt,
                seed=seed_cursor,
                assets_dir=target_dir,
                config=config,
                provider=active_provider,
            )
            now = datetime.now(UTC).isoformat()
            by_id[asset_id] = AssetRecord(
                asset_id=asset_id,
                kind="character",
                character_id=char.id,
                pose=pose.id,
                name=f"{char.name} ({pose.id})",
                relative_path=rel_path,
                prompt=prompt,
                seed=seed_cursor,
                model=model_used,
                status="pending",
                notes="",
                created_at=existing.created_at if existing else now,
                updated_at=now,
            )
            newly_generated += 1
            seed_cursor += 1

    # 2. Backgrounds
    for bg in backgrounds:
        asset_id = f"bg__{bg.id}"
        existing = by_id.get(asset_id)
        if (
            only_missing
            and existing is not None
            and existing.status != "rejected"
            and (target_dir / existing.relative_path).exists()
        ):
            skipped_existing += 1
            seed_cursor += 1
            continue

        prompt = build_background_prompt(bg, config.character_bible)
        rel_path, model_used = _generate_single_asset_file(
            kind="background",
            character=None,
            pose_name=bg.id,
            prompt=prompt,
            seed=seed_cursor,
            assets_dir=target_dir,
            config=config,
            provider=active_provider,
        )
        now = datetime.now(UTC).isoformat()
        by_id[asset_id] = AssetRecord(
            asset_id=asset_id,
            kind="background",
            character_id=None,
            pose=None,
            name=bg.id,
            relative_path=rel_path,
            prompt=prompt,
            seed=seed_cursor,
            model=model_used,
            status="pending",
            notes="",
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        newly_generated += 1
        seed_cursor += 1

    manifest.assets = sorted(by_id.values(), key=lambda r: (r.kind != "character", r.asset_id))
    saved_manifest = save_asset_manifest(target_dir, manifest)
    pending_cnt, approved_cnt, rejected_cnt = _asset_counts(manifest)
    logger.info(
        "Asset library built: newly_generated=%d, skipped=%d, pending=%d, approved=%d -> %s",
        newly_generated,
        skipped_existing,
        pending_cnt,
        approved_cnt,
        saved_manifest,
    )
    return AssetBuildSummary(
        assets_dir=str(target_dir),
        manifest_path=str(saved_manifest),
        provider_name=active_provider.provider_name,
        model_id=model_used,
        newly_generated=newly_generated,
        skipped_existing=skipped_existing,
        total_assets=len(manifest.assets),
        pending_count=pending_cnt,
        approved_count=approved_cnt,
        rejected_count=rejected_cnt,
    )


def _move_asset_file(assets_dir: Path, src_rel: str, dst_rel: str) -> str:
    src = assets_dir / src_rel
    dst = assets_dir / dst_rel
    if src.resolve() == dst.resolve():
        return dst_rel
    if not src.exists():
        if dst.exists():
            return dst_rel
        raise FileNotFoundError(f"Asset image file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return dst_rel


def approve_asset(
    assets_dir: Path,
    asset_id: str,
    notes: str = "",
) -> AssetDecisionResult:
    """Promote an asset to 'approved' and move its PNG to tracked assets/<char>/<pose>.png."""
    resolved_dir = assets_dir.expanduser().resolve()
    manifest = load_asset_manifest(resolved_dir)
    target = next((a for a in manifest.assets if a.asset_id == asset_id), None)
    if target is None:
        raise ValueError(f"Asset '{asset_id}' not found in manifest.")

    leaf_name = target.pose if target.kind == "character" and target.pose else target.name
    approved_rel = _approved_relative_path(target.kind, target.character_id, leaf_name)
    target.relative_path = _move_asset_file(resolved_dir, target.relative_path, approved_rel)
    target.status = "approved"
    if notes:
        target.notes = notes
    target.updated_at = datetime.now(UTC).isoformat()
    save_asset_manifest(resolved_dir, manifest)

    return AssetDecisionResult(
        asset_id=target.asset_id,
        kind=target.kind,
        name=target.name,
        status=target.status,
        relative_path=target.relative_path,
        seed=target.seed,
        notes=target.notes,
    )


def reject_asset(
    assets_dir: Path,
    asset_id: str,
    notes: str = "",
) -> AssetDecisionResult:
    """Mark an asset as 'rejected' and move its PNG to gitignored assets/rejected/..."""
    resolved_dir = assets_dir.expanduser().resolve()
    manifest = load_asset_manifest(resolved_dir)
    target = next((a for a in manifest.assets if a.asset_id == asset_id), None)
    if target is None:
        raise ValueError(f"Asset '{asset_id}' not found in manifest.")

    leaf_name = target.pose if target.kind == "character" and target.pose else target.name
    rejected_rel = _rejected_relative_path(target.kind, target.character_id, leaf_name)
    target.relative_path = _move_asset_file(resolved_dir, target.relative_path, rejected_rel)
    target.status = "rejected"
    if notes:
        target.notes = notes
    target.updated_at = datetime.now(UTC).isoformat()
    save_asset_manifest(resolved_dir, manifest)

    return AssetDecisionResult(
        asset_id=target.asset_id,
        kind=target.kind,
        name=target.name,
        status=target.status,
        relative_path=target.relative_path,
        seed=target.seed,
        notes=target.notes,
    )


def regenerate_asset(
    config: ConfigBundle,
    asset_id: str,
    assets_dir: Path | None = None,
    image_provider: ImageProvider | None = None,
    seed: int | None = None,
    force_mock: bool = False,
) -> AssetDecisionResult:
    """Regenerate an asset with a new seed and reset its status to 'pending'."""
    resolved_dir = (assets_dir or config.assets_dir).expanduser().resolve()
    manifest = load_asset_manifest(resolved_dir)
    target = next((a for a in manifest.assets if a.asset_id == asset_id), None)
    if target is None:
        raise ValueError(f"Asset '{asset_id}' not found in manifest.")

    if image_provider is not None:
        active_provider = image_provider
    elif force_mock:
        from app.providers.mock_image import MockImageProvider

        active_provider = MockImageProvider()
    else:
        active_provider = build_providers(config).image

    new_seed = seed if seed is not None else (target.seed + 1)
    char_profile = (
        config.character_bible.get_character(target.character_id)
        if target.kind == "character" and target.character_id
        else None
    )
    leaf_name = target.pose if target.kind == "character" and target.pose else target.name

    old_file = resolved_dir / target.relative_path
    new_rel, model_used = _generate_single_asset_file(
        kind=target.kind,
        character=char_profile,
        pose_name=leaf_name,
        prompt=target.prompt,
        seed=new_seed,
        assets_dir=resolved_dir,
        config=config,
        provider=active_provider,
    )
    if old_file.exists() and old_file.resolve() != (resolved_dir / new_rel).resolve():
        old_file.unlink()

    target.relative_path = new_rel
    target.seed = new_seed
    target.model = model_used
    target.status = "pending"
    target.notes = ""
    target.updated_at = datetime.now(UTC).isoformat()
    save_asset_manifest(resolved_dir, manifest)

    return AssetDecisionResult(
        asset_id=target.asset_id,
        kind=target.kind,
        name=target.name,
        status=target.status,
        relative_path=target.relative_path,
        seed=target.seed,
        notes=target.notes,
    )


def list_asset_records(
    assets_dir: Path,
    status_filter: str | None = None,
    kind_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Return manifest records filtered by status or kind for /assets review UI."""
    resolved_dir = assets_dir.expanduser().resolve()
    manifest_path = resolved_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return []
    manifest = load_asset_manifest(resolved_dir)
    records: list[dict[str, Any]] = []
    for rec in manifest.assets:
        if status_filter and rec.status != status_filter:
            continue
        if kind_filter and rec.kind != kind_filter:
            continue
        item = rec.model_dump()
        item["exists_on_disk"] = (resolved_dir / rec.relative_path).exists()
        records.append(item)
    return records


def assert_approved_assets_available(
    config: ConfigBundle,
    assets_dir: Path | None = None,
) -> AssetManifest:
    """Fail early with a clear error unless curated approved assets exist on disk."""
    resolved_dir = (assets_dir or config.assets_dir).expanduser().resolve()
    manifest_path = resolved_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise RuntimeError(
            f"No asset manifest found at {manifest_path}. "
            "Run Kaggle MODE=assets (or `kidstube build-assets`), fetch onto Mac, "
            "approve assets at /assets, commit & push assets/, then run batch."
        )
    manifest = load_asset_manifest(resolved_dir)
    approved_bgs = [
        a
        for a in manifest.assets
        if a.kind == "background"
        and a.status == "approved"
        and (resolved_dir / a.relative_path).exists()
    ]
    approved_chars = [
        a
        for a in manifest.assets
        if a.kind == "character"
        and a.status == "approved"
        and (resolved_dir / a.relative_path).exists()
    ]
    if not approved_bgs or not approved_chars:
        raise RuntimeError(
            "Scene composition requires approved character AND background assets "
            f"in {manifest_path} (found approved backgrounds={len(approved_bgs)}, "
            f"approved characters={len(approved_chars)}). "
            "Approve pending assets in /assets (or run `kidstube fetch` first) "
            "before running batch."
        )
    return manifest
