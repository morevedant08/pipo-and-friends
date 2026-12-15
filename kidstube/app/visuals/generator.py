"""Visual asset generation pulling from the character bible."""

from __future__ import annotations

from pathlib import Path

from app.core.config import ConfigBundle
from app.providers.base import ImageProvider
from app.schemas.pipeline import ScriptDraft, VisualAsset


def generate_visual_assets(
    script: ScriptDraft,
    config: ConfigBundle,
    image_provider: ImageProvider,
    output_dir: Path,
) -> tuple[VisualAsset, list[VisualAsset]]:
    """Generate the title/thumbnail card (scene 0) and one image per script scene."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    width = config.settings.render.width
    height = config.settings.render.height

    featured_chars = [
        config.character_bible.get_character(cid) for cid in script.characters_used[:3]
    ]
    title_asset = image_provider.generate_title_card(
        title=script.title,
        characters=featured_chars,
        bible=config.character_bible,
        output_path=images_dir / "scene_00_title.png",
        width=width,
        height=height,
    )

    scene_assets: list[VisualAsset] = []
    for scene in script.scenes:
        asset = image_provider.generate_scene_image(
            scene=scene,
            bible=config.character_bible,
            output_path=images_dir / f"scene_{scene.scene_number:02d}.png",
            width=width,
            height=height,
        )
        scene_assets.append(asset)

    return title_asset, scene_assets
