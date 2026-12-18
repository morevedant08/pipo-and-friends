"""SceneComposer: assembles 1080x1920 scenes strictly from approved library assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.mock_image import OUTLINE, load_storybook_font
from app.render.props import (
    apply_ground_stage_cushion,
    build_reaction_badge,
    draw_contact_shadow,
    get_floor_y_ratio,
    infer_prop_for_scene,
    render_story_prop_sprite,
    trim_sprite_rgba,
)
from app.schemas.config import CharacterProfile
from app.schemas.pipeline import AssetManifest, AssetRecord, SceneLine, ScriptDraft, VisualAsset
from app.scripts.parser import (
    get_allowed_emotions,
    get_allowed_locations,
    map_emotion_to_pose,
    map_location_to_background,
)
from app.visuals.assets import assert_approved_assets_available

logger = get_logger(__name__)

_POSE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "naughty_grin",
        (
            "mine!",
            "wasn't me",
            "grumpy",
            "frown",
            "sneak",
            "mischief",
            "smirk",
            "crossed",
            "cheeky",
        ),
    ),
    ("surprised", ("whoa", "oopsie", "surpris", "amazed", "gasp", "wide eyes", "what?!")),
    ("sad", ("sorry", "apolog", "sad", "worry", "worried", "shiver", "droop", "tangled")),
    ("walking", ("walk", "hop", "run", "step", "tiptoe", "skip", "march", "twirl")),
    ("happy", ("happy", "smile", "cheer", "laugh", "giggl", "hooray", "joy", "celebrat", "wave")),
    ("talking", ("fact", "explain", "guess", "question", "tell", "say", "look", "count")),
]


@dataclass(frozen=True)
class CharacterPlacement:
    """Layout parameters for placing a character sprite onto a scene canvas."""

    character_id: str
    pose: str
    asset_path: Path
    cx_ratio: float
    bottom_y_ratio: float
    max_height_ratio: float
    flip_horizontal: bool = False


def infer_pose_for_scene(scene: SceneLine) -> str:
    """Infer an expressive pose id from scene emotion, dialogue, action hint, and prompt."""
    if "emotion" in scene.model_fields_set and scene.emotion.strip():
        return scene.emotion.strip().lower()
    haystack = f"{scene.line} {scene.action_hint} {scene.visual_prompt}".lower()
    for pose_id, keywords in _POSE_KEYWORDS:
        if any(kw in haystack for kw in keywords):
            return pose_id
    return scene.emotion.strip().lower() if scene.emotion.strip() else "talking"


def _select_reactive_listener_pose(speaker_emotion: str) -> str:
    """Pick an emotionally responsive listener pose instead of a frozen smile."""
    mapping = {
        "naughty_grin": "surprised",
        "surprised": "surprised",
        "sad": "talking",
        "talking": "talking",
        "walking": "happy",
        "happy": "happy",
    }
    return mapping.get(speaker_emotion, "happy")


def _select_shot_type(
    scene: SceneLine,
    desired_pose: str,
    secondary_id: str | None,
) -> str:
    """Alternate between 4 cinematic framing modes across story beats."""
    idx = max(1, scene.scene_number)
    low = scene.line.lower()
    if idx == 1 or (desired_pose == "surprised" and idx % 3 == 1):
        return "closeup_hero"
    if any(
        kw in low
        for kw in (
            "block",
            "tower",
            "muffin",
            "crumb",
            "soap",
            "bubble",
            "star",
            "quiz",
            "lantern",
            "guess",
            "3, 2, 1",
        )
    ) and (idx % 2 == 0 or secondary_id is None):
        return "prop_spotlight"
    if secondary_id is not None and idx % 2 == 1 and idx < 8:
        return "reaction_cut"
    if secondary_id is not None and idx >= 8:
        return "team_wide"
    return "prop_spotlight" if secondary_id is None else "reaction_cut"


def _select_reaction_badge_kind(scene: SceneLine, desired_pose: str) -> str | None:
    low = scene.line.lower()
    if "3, 2, 1" in low or "count" in low and "?" in low:
        return "countdown"
    if "?" in scene.line:
        return "surprise" if desired_pose == "surprised" else "question"
    if desired_pose in {"surprised"}:
        return "surprise"
    if any(kw in low for kw in ("sing", "rhyme", "clap", "chant", "yay")):
        return "music"
    if scene.scene_number >= 7 or desired_pose == "happy":
        return "sparkles"
    return None


def _fit_character_sprite(
    sprite: Image.Image,
    target_max_w: int,
    target_max_h: int,
    flip_horizontal: bool = False,
) -> Image.Image:
    rgba = trim_sprite_rgba(sprite)
    if flip_horizontal:
        rgba = ImageOps.mirror(rgba)
    scale = min(target_max_w / max(rgba.width, 1), target_max_h / max(rgba.height, 1))
    new_w = max(1, int(round(rgba.width * scale)))
    new_h = max(1, int(round(rgba.height * scale)))
    return rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _fit_background(bg: Image.Image, width: int, height: int) -> Image.Image:
    """Resize and center-crop a background image cleanly to `width x height`."""
    rgb = bg.convert("RGB")
    if rgb.size == (width, height):
        return rgb
    scale = max(width / max(rgb.width, 1), height / max(rgb.height, 1))
    resized_w = max(width, int(round(rgb.width * scale)))
    resized_h = max(height, int(round(rgb.height * scale)))
    resized = rgb.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    left = (resized_w - width) // 2
    top = (resized_h - height) // 2
    return resized.crop((left, top, left + width, top + height))


class SceneComposer:
    """Composes 9:16 scene & title PNGs using ONLY approved library assets."""

    def __init__(
        self,
        config: ConfigBundle,
        manifest: AssetManifest,
        assets_dir: Path,
    ) -> None:
        self._config = config
        self._assets_dir = assets_dir.expanduser().resolve()

        # Strictly index ONLY approved assets that physically exist on disk
        self._approved_backgrounds: dict[str, AssetRecord] = {}
        self._approved_characters: dict[str, dict[str, AssetRecord]] = {}

        for rec in manifest.assets:
            if rec.status != "approved":
                continue
            full_path = self._assets_dir / rec.relative_path
            if not full_path.exists():
                continue
            if rec.kind == "background":
                self._approved_backgrounds[rec.name] = rec
            elif rec.kind == "character" and rec.character_id and rec.pose:
                self._approved_characters.setdefault(rec.character_id, {})[rec.pose] = rec

        if not self._approved_backgrounds:
            raise RuntimeError(
                "SceneComposer requires at least one approved background asset. "
                "Pending or rejected backgrounds cannot be used."
            )
        if not self._approved_characters:
            raise RuntimeError(
                "SceneComposer requires at least one approved character asset. "
                "Pending or rejected character assets cannot be used."
            )

    @classmethod
    def from_assets_dir(
        cls, config: ConfigBundle, assets_dir: Path | None = None
    ) -> SceneComposer:
        resolved = (assets_dir or config.assets_dir).expanduser().resolve()
        manifest = assert_approved_assets_available(config, assets_dir=resolved)
        return cls(config=config, manifest=manifest, assets_dir=resolved)

    def _select_background(self, text_hint: str, fallback_index: int) -> AssetRecord:
        lowered = text_hint.lower()
        approved_bg_names = tuple(sorted(self._approved_backgrounds))
        allowed_locations = get_allowed_locations(self._config.assets)

        # Prefer direct keyword match across approved backgrounds first
        best_bg_id: str | None = None
        best_score = 0
        for bg_spec in self._config.assets.backgrounds:
            if bg_spec.id not in self._approved_backgrounds:
                continue
            score = sum(1 for kw in bg_spec.keywords if kw.lower() in lowered)
            if bg_spec.id.replace("_", " ") in lowered:
                score += 2
            if score > best_score:
                best_score = score
                best_bg_id = bg_spec.id

        if best_bg_id is not None:
            return self._approved_backgrounds[best_bg_id]

        # Otherwise try mapping location token / phrase onto closest approved background
        mapped_bg = map_location_to_background(
            text_hint.split()[0] if text_hint.strip() else "",
            allowed_locations=allowed_locations,
            assets=self._config.assets,
            approved_backgrounds=approved_bg_names,
        )
        if mapped_bg and mapped_bg in self._approved_backgrounds:
            return self._approved_backgrounds[mapped_bg]

        ordered = sorted(self._approved_backgrounds.values(), key=lambda r: r.name)
        chosen = ordered[fallback_index % len(ordered)]
        logger.warning(
            "SceneComposer could not match background for hint %r; using approved fallback %r.",
            text_hint[:80],
            chosen.name,
        )
        return chosen

    def _select_character_pose(
        self,
        char_id: str,
        desired_pose: str,
        scene_number: int | None = None,
    ) -> AssetRecord:
        poses = self._approved_characters.get(char_id)
        if not poses:
            raise RuntimeError(
                f"No approved assets found for character '{char_id}'. "
                "Approve at least one pose in /assets before composing."
            )
        if desired_pose in poses:
            return poses[desired_pose]

        approved_pose_keys = tuple(poses.keys())
        mapped = map_emotion_to_pose(
            desired_pose,
            allowed_emotions=get_allowed_emotions(self._config.assets),
            approved_poses=approved_pose_keys,
            character_id=char_id,
            scene_number=scene_number,
        )
        if mapped and mapped in poses:
            return poses[mapped]

        for fallback_pose in ("talking", "happy", "walking", "surprised", "sad", "naughty_grin"):
            if fallback_pose in poses:
                logger.warning(
                    "SceneComposer fell back for '%s' emotion %r -> approved pose %r.",
                    char_id,
                    desired_pose,
                    fallback_pose,
                )
                return poses[fallback_pose]
        first_key = sorted(poses)[0]
        logger.warning(
            "SceneComposer fell back for '%s' emotion %r -> first approved pose %r.",
            char_id,
            desired_pose,
            first_key,
        )
        return poses[first_key]

    def _detect_secondary_character(
        self,
        scene: SceneLine,
        primary_id: str,
        *,
        fallback_candidates: list[str] | tuple[str, ...] = (),
    ) -> str | None:
        haystack = f"{scene.visual_prompt} {scene.line}".lower()
        for char in self._config.character_bible.characters:
            if char.id == primary_id or char.id not in self._approved_characters:
                continue
            if char.name.lower() in haystack:
                return char.id
        if scene.scene_number >= 2:
            for cid in fallback_candidates:
                if cid != primary_id and cid in self._approved_characters:
                    return cid
        return None

    def compose_scene(
        self,
        scene: SceneLine,
        script_title: str,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
        *,
        fallback_companions: list[str] | tuple[str, ...] = (),
    ) -> VisualAsset:
        """Compose a single 1080x1920 scene keeping top badge and bottom caption areas clear."""
        bg_rec = self._select_background(
            f"{scene.location} {scene.visual_prompt} {scene.action_hint} {script_title}",
            fallback_index=max(0, scene.scene_number - 1),
        )
        bg_abs_path = self._assets_dir / bg_rec.relative_path
        bg_img = Image.open(bg_abs_path)
        floor_y_ratio = get_floor_y_ratio(bg_rec.name)
        canvas = _fit_background(bg_img, width=width, height=height).convert("RGBA")
        canvas = apply_ground_stage_cushion(canvas, bg_rec.name, floor_y_ratio)

        desired_pose = infer_pose_for_scene(scene)
        primary_rec = self._select_character_pose(
            scene.speaker_id, desired_pose, scene_number=scene.scene_number
        )
        secondary_id = self._detect_secondary_character(
            scene, primary_id=scene.speaker_id, fallback_candidates=fallback_companions
        )
        shot_type = _select_shot_type(scene, desired_pose, secondary_id)
        if shot_type == "closeup_hero":
            secondary_id = None

        prop_id = infer_prop_for_scene(
            f"{script_title} {scene.location} {scene.line}",
            scene_number=scene.scene_number,
        )
        prop_layer: dict[str, object] | None = None
        if shot_type == "prop_spotlight":
            prop_layer = {
                "prop_id": prop_id,
                "cx_ratio": 0.69,
                "bottom_y_ratio": round(floor_y_ratio, 3),
                "size_ratio": 0.25,
            }

        badge_kind = _select_reaction_badge_kind(scene, desired_pose)
        reaction_badge_layer: dict[str, object] | None = (
            {
                "kind": badge_kind,
                "cx_ratio": 0.68 if shot_type == "closeup_hero" else 0.43,
                "y_ratio": 0.22 if shot_type == "closeup_hero" else 0.26,
            }
            if badge_kind is not None
            else None
        )

        placements: list[CharacterPlacement] = []
        listener_scale = float(self._config.settings.render.listener_scale_factor)
        if shot_type == "closeup_hero":
            placements.append(
                CharacterPlacement(
                    character_id=scene.speaker_id,
                    pose=primary_rec.pose or desired_pose,
                    asset_path=self._assets_dir / primary_rec.relative_path,
                    cx_ratio=0.45,
                    bottom_y_ratio=round(min(0.73, floor_y_ratio + 0.025), 3),
                    max_height_ratio=0.54,
                    flip_horizontal=(scene.scene_number % 2 == 0 and desired_pose == "walking"),
                )
            )
            secondary_layer: dict[str, object] | None = None
        elif secondary_id is None or shot_type == "prop_spotlight":
            placements.append(
                CharacterPlacement(
                    character_id=scene.speaker_id,
                    pose=primary_rec.pose or desired_pose,
                    asset_path=self._assets_dir / primary_rec.relative_path,
                    cx_ratio=0.29 if prop_layer is not None else 0.45,
                    bottom_y_ratio=floor_y_ratio,
                    max_height_ratio=0.47,
                    flip_horizontal=False,
                )
            )
            secondary_layer = None
        else:
            react_pose = _select_reactive_listener_pose(desired_pose)
            sec_rec = self._select_character_pose(
                secondary_id, react_pose, scene_number=scene.scene_number
            )
            sec_scale = (
                min(0.88, listener_scale + 0.08) if shot_type == "reaction_cut" else listener_scale
            )
            placements.append(
                CharacterPlacement(
                    character_id=scene.speaker_id,
                    pose=primary_rec.pose or desired_pose,
                    asset_path=self._assets_dir / primary_rec.relative_path,
                    cx_ratio=0.28,
                    bottom_y_ratio=floor_y_ratio,
                    max_height_ratio=0.45,
                    flip_horizontal=False,
                )
            )
            placements.append(
                CharacterPlacement(
                    character_id=secondary_id,
                    pose=sec_rec.pose or react_pose,
                    asset_path=self._assets_dir / sec_rec.relative_path,
                    cx_ratio=0.67,
                    bottom_y_ratio=round(floor_y_ratio - 0.01, 3),
                    max_height_ratio=round(0.45 * sec_scale, 3),
                    flip_horizontal=True,
                )
            )
            secondary_layer = {
                "character_id": secondary_id,
                "pose": placements[1].pose,
                "asset_id": sec_rec.asset_id,
                "asset_path": str(placements[1].asset_path),
                "cx_ratio": placements[1].cx_ratio,
                "bottom_y_ratio": placements[1].bottom_y_ratio,
                "max_height_ratio": placements[1].max_height_ratio,
                "flip_horizontal": placements[1].flip_horizontal,
            }

        # Seat characters & props directly on stage ground with contact shadows above safe captions
        stage_floor_cap = int(height * 0.735)
        for placement in reversed(placements):
            sprite = Image.open(placement.asset_path)
            max_w = int(width * (0.76 if shot_type == "closeup_hero" else 0.46))
            max_h = int(height * placement.max_height_ratio)
            fitted = _fit_character_sprite(
                sprite,
                target_max_w=max_w,
                target_max_h=max_h,
                flip_horizontal=placement.flip_horizontal,
            )
            paste_x = int(width * placement.cx_ratio) - fitted.width // 2
            paste_x = max(14, min(width - fitted.width - 14, paste_x))
            anchor_bot = min(int(height * placement.bottom_y_ratio), stage_floor_cap)
            draw_contact_shadow(
                canvas,
                cx=paste_x + fitted.width // 2,
                ground_y=anchor_bot,
                sprite_width=fitted.width,
            )
            paste_y = max(int(height * 0.10), anchor_bot - fitted.height)
            canvas.alpha_composite(fitted, dest=(paste_x, paste_y))

        if prop_layer is not None:
            prop_sz = max(64, int(round(width * float(str(prop_layer["size_ratio"])))))
            prop_img = render_story_prop_sprite(
                str(prop_layer["prop_id"]),
                size=prop_sz,
                assets_dir=self._assets_dir,
            )
            px = int(round(width * float(str(prop_layer["cx_ratio"])))) - prop_img.width // 2
            raw_p_bot = int(round(height * float(str(prop_layer["bottom_y_ratio"]))))
            p_bot = min(raw_p_bot, stage_floor_cap)
            draw_contact_shadow(
                canvas,
                cx=px + prop_img.width // 2,
                ground_y=p_bot,
                sprite_width=prop_img.width,
            )
            p_top = max(int(height * 0.14), p_bot - prop_img.height)
            canvas.alpha_composite(prop_img, dest=(px, p_top))

        if reaction_badge_layer is not None:
            b_img = build_reaction_badge(str(reaction_badge_layer["kind"]), width)
            rb_cx = int(round(width * float(str(reaction_badge_layer["cx_ratio"]))))
            rb_cy = int(round(height * float(str(reaction_badge_layer["y_ratio"]))))
            bx = rb_cx - b_img.width // 2
            by = rb_cy - b_img.height // 2
            canvas.alpha_composite(b_img, dest=(max(12, bx), max(int(height * 0.10), by)))

        # Top speaker badge (cleanly inside top/right safe margins)
        draw = ImageDraw.Draw(canvas)
        speaker = self._config.character_bible.get_character(scene.speaker_id)
        badge_font = load_storybook_font(max(14, int(round(38 * width / 1080.0))))
        safe_x1 = max(24, int(round(width * 0.04)))
        safe_x2 = min(width - 24, int(round(width * 0.82)))
        draw.rounded_rectangle(
            [(safe_x1, int(height * 0.04)), (safe_x2, int(height * 0.09))],
            radius=max(12, int(round(32 * width / 1080.0))),
            fill="#FFFFFF",
            outline=OUTLINE,
            width=max(2, int(round(4 * width / 1080.0))),
        )
        draw.text(
            ((safe_x1 + safe_x2) // 2, int(height * 0.065)),
            f"{self._config.character_bible.channel_name}  •  {speaker.name}",
            fill=OUTLINE,
            font=badge_font,
            anchor="mm",
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(output_path, format="PNG")

        fallbacks: list[str] = []
        if primary_rec.pose != desired_pose:
            fallbacks.append(
                f"pose '{scene.emotion or desired_pose}' -> approved pose '{primary_rec.pose}'"
            )
        norm_loc = "_".join((scene.location or "").strip().lower().split())
        if norm_loc and norm_loc != bg_rec.name:
            fallbacks.append(f"location '{scene.location}' -> background '{bg_rec.name}'")

        char_ids = [p.character_id for p in placements]
        return VisualAsset(
            scene_number=scene.scene_number,
            image_path=str(output_path),
            prompt_used=f"{scene.visual_prompt} [composed: bg={bg_rec.name}, chars={char_ids}]",
            character_ids=char_ids,
            motion_effect=scene.motion_effect,
            provider_name="scene_composer",
            composition_details={
                "scene_number": scene.scene_number,
                "speaker_id": scene.speaker_id,
                "requested_emotion": scene.emotion,
                "inferred_pose": desired_pose,
                "used_pose": primary_rec.pose or desired_pose,
                "character_asset_id": primary_rec.asset_id,
                "character_status": primary_rec.status,
                "requested_location": scene.location,
                "used_background": bg_rec.name,
                "background_asset_id": bg_rec.asset_id,
                "background_status": bg_rec.status,
                "secondary_character_id": secondary_id,
                "shot_type": shot_type,
                "floor_y_ratio": floor_y_ratio,
                "fallbacks": fallbacks,
                "layers": {
                    "background_id": bg_rec.name,
                    "background_path": str(bg_abs_path),
                    "floor_y_ratio": floor_y_ratio,
                    "shot_type": shot_type,
                    "speaker_name": speaker.name,
                    "speaker": {
                        "character_id": scene.speaker_id,
                        "pose": placements[0].pose,
                        "asset_id": primary_rec.asset_id,
                        "asset_path": str(placements[0].asset_path),
                        "cx_ratio": placements[0].cx_ratio,
                        "bottom_y_ratio": placements[0].bottom_y_ratio,
                        "max_height_ratio": placements[0].max_height_ratio,
                        "flip_horizontal": placements[0].flip_horizontal,
                    },
                    "secondary": secondary_layer,
                    "prop": prop_layer,
                    "reaction_badge": reaction_badge_layer,
                },
            },
        )

    def compose_title_card(
        self,
        script: ScriptDraft,
        characters: list[CharacterProfile],
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        """Compose a 9:16 title/thumbnail card from approved background and character assets."""
        bg_rec = self._select_background(
            f"{script.title} {script.description}",
            fallback_index=0,
        )
        canvas = _fit_background(
            Image.open(self._assets_dir / bg_rec.relative_path), width=width, height=height
        ).convert("RGBA")

        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(
            [(65, 95), (width - 65, 430)],
            radius=48,
            fill="#FFFFFF",
            outline=OUTLINE,
            width=7,
        )
        brand_font = load_storybook_font(42)
        title_font = load_storybook_font(50)
        draw.text(
            (width // 2, 165),
            self._config.character_bible.channel_name.upper(),
            fill="#2A9D8F",
            font=brand_font,
            anchor="mm",
        )

        lines: list[str] = []
        current: list[str] = []
        for word in script.title.split():
            trial = " ".join([*current, word])
            if len(trial) <= 26:
                current.append(word)
            else:
                if current:
                    lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))

        y_start = 250 if len(lines) <= 2 else 230
        for idx, line in enumerate(lines[:3]):
            draw.text(
                (width // 2, y_start + idx * 66), line, fill=OUTLINE, font=title_font, anchor="mm"
            )

        approved_featured = [c for c in characters if c.id in self._approved_characters][:3]
        if not approved_featured:
            first_cid = sorted(self._approved_characters)[0]
            approved_featured = [self._config.character_bible.get_character(first_cid)]

        if len(approved_featured) == 1:
            slots = [(0.50, 0.84, 0.44, False)]
        elif len(approved_featured) == 2:
            slots = [(0.30, 0.83, 0.36, False), (0.70, 0.83, 0.36, True)]
        else:
            slots = [
                (0.22, 0.86, 0.31, False),
                (0.78, 0.86, 0.31, True),
                (0.50, 0.78, 0.35, False),
            ]

        for char, (cx_ratio, bot_ratio, h_ratio, flip) in zip(
            approved_featured, slots, strict=False
        ):
            rec = self._select_character_pose(char.id, "happy")
            fitted = _fit_character_sprite(
                Image.open(self._assets_dir / rec.relative_path),
                target_max_w=int(width * 0.45),
                target_max_h=int(height * h_ratio),
                flip_horizontal=flip,
            )
            px = max(16, min(width - fitted.width - 16, int(width * cx_ratio) - fitted.width // 2))
            py = max(450, int(height * bot_ratio) - fitted.height)
            canvas.alpha_composite(fitted, dest=(px, py))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(output_path, format="PNG")
        return VisualAsset(
            scene_number=0,
            image_path=str(output_path),
            prompt_used=(
                f"Title card for '{script.title}' [composed: bg={bg_rec.name}, "
                f"chars={[c.id for c in approved_featured]}]; "
                f"{self._config.character_bible.art_style.prompt_suffix}"
            ),
            character_ids=[c.id for c in approved_featured],
            motion_effect="zoom_in",
            provider_name="scene_composer",
            composition_details={
                "scene_number": 0,
                "used_background": bg_rec.name,
                "background_asset_id": bg_rec.asset_id,
                "background_status": bg_rec.status,
                "featured_characters": [c.id for c in approved_featured],
                "fallbacks": [],
            },
        )

    def compose_script(
        self,
        script: ScriptDraft,
        output_dir: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> tuple[VisualAsset, list[VisualAsset]]:
        """Compose title card (scene 0) and all script scenes into `output_dir/images`."""
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        featured_chars = [
            self._config.character_bible.get_character(cid)
            for cid in script.characters_used[:3]
        ]
        title_asset = self.compose_title_card(
            script=script,
            characters=featured_chars,
            output_path=images_dir / "scene_00_title.png",
            width=width,
            height=height,
        )

        scene_assets: list[VisualAsset] = []
        cast_order = list(script.characters_used)
        for scene in script.scenes:
            companions = [cid for cid in cast_order if cid != scene.speaker_id]
            asset = self.compose_scene(
                scene=scene,
                script_title=script.title,
                output_path=images_dir / f"scene_{scene.scene_number:02d}.png",
                width=width,
                height=height,
                fallback_companions=companions,
            )
            scene_assets.append(asset)

        logger.info(
            "SceneComposer built title + %d scene frames from approved assets in %s",
            len(scene_assets),
            self._assets_dir,
        )
        return title_asset, scene_assets
