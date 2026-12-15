"""Visual scene generation via curated SceneComposer or ephemeral mock assets."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from app.core.config import ConfigBundle
from app.providers.base import ImageProvider
from app.providers.mock_image import render_mock_background, render_mock_character_pose
from app.render.composer import SceneComposer
from app.schemas.pipeline import AssetManifest, AssetRecord, ScriptDraft, VisualAsset
from app.visuals.assets import MANIFEST_FILENAME


def _build_ephemeral_mock_library(
    script: ScriptDraft,
    config: ConfigBundle,
    ephemeral_dir: Path,
) -> tuple[Path, AssetManifest]:
    """Generate temporary Pillow assets for a single mock run without touching assets/."""
    ephemeral_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat()
    records: list[AssetRecord] = []

    fallback_cid = config.character_bible.characters[0].id
    char_ids = list(dict.fromkeys(script.characters_used or [fallback_cid]))
    for cid in char_ids:
        char = config.character_bible.get_character(cid)
        for pose_id in ("happy", "talking", "surprised", "sad", "walking", "naughty_grin"):
            rel = f"{cid}/{pose_id}.png"
            render_mock_character_pose(
                char=char,
                pose=pose_id,
                output_path=ephemeral_dir / rel,
                max_dim=config.assets.max_character_dim,
            )
            records.append(
                AssetRecord(
                    asset_id=f"{cid}__{pose_id}",
                    kind="character",
                    character_id=cid,
                    pose=pose_id,
                    name=f"{char.name} ({pose_id})",
                    relative_path=rel,
                    prompt="ephemeral_mock_pose",
                    seed=0,
                    model="mock_pillow",
                    status="approved",
                    created_at=now,
                    updated_at=now,
                )
            )

    for bg in config.assets.backgrounds:
        rel = f"backgrounds/{bg.id}.png"
        render_mock_background(
            bg_id=bg.id,
            output_path=ephemeral_dir / rel,
            width=config.assets.background_width,
            height=config.assets.background_height,
        )
        records.append(
            AssetRecord(
                asset_id=f"bg__{bg.id}",
                kind="background",
                character_id=None,
                pose=None,
                name=bg.id,
                relative_path=rel,
                prompt="ephemeral_mock_bg",
                seed=0,
                model="mock_pillow",
                status="approved",
                created_at=now,
                updated_at=now,
            )
        )

    return ephemeral_dir, AssetManifest(assets=records, updated_at=now)


def generate_visual_assets(
    script: ScriptDraft,
    config: ConfigBundle,
    image_provider: ImageProvider,
    output_dir: Path,
) -> tuple[VisualAsset, list[VisualAsset]]:
    """Compose scene frames from approved assets (or ephemeral Pillow mock assets in mock dev)."""
    width = config.settings.render.width
    height = config.settings.render.height
    assets_dir = config.assets_dir
    manifest_exists = (assets_dir / MANIFEST_FILENAME).exists()

    if manifest_exists or image_provider.provider_name != "mock_image":
        # Strict approval gating: only approved assets in assets/manifest.json may be used.
        composer = SceneComposer.from_assets_dir(config=config, assets_dir=assets_dir)
        return composer.compose_script(
            script=script, output_dir=output_dir, width=width, height=height
        )

    # Fresh mock mode with no curated assets/ library yet: compose from ephemeral Pillow sprites
    eph_dir, eph_manifest = _build_ephemeral_mock_library(
        script=script,
        config=config,
        ephemeral_dir=output_dir / "_ephemeral_mock_assets",
    )
    composer = SceneComposer(config=config, manifest=eph_manifest, assets_dir=eph_dir)
    return composer.compose_script(script=script, output_dir=output_dir, width=width, height=height)
