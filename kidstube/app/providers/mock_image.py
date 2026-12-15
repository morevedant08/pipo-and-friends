"""Mock Image provider rendering flat 2D storybook vector scenes via Pillow."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.logging import get_logger
from app.providers.base import ImageProvider
from app.schemas.config import CharacterBible, CharacterProfile
from app.schemas.pipeline import SceneLine, VisualAsset
from app.visuals.cutout import trim_and_resize_rgba

logger = get_logger(__name__)

OUTLINE = "#2B2D42"

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def load_storybook_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a rounded kid-friendly font with cross-platform fallback."""
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _draw_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    fill: str,
    outline: str = OUTLINE,
    width: int = 4,
) -> None:
    points: list[tuple[float, float]] = []
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = outer_r if i % 2 == 0 else inner_r
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(points, fill=fill, outline=outline, width=width)


def _draw_storybook_background(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    scene_number: int,
) -> None:
    sky_colors = ["#CBEFFF", "#D8F3DC", "#FFF1C9", "#E8DEFF", "#D5F5EE"]
    sky = sky_colors[scene_number % len(sky_colors)]
    draw.rectangle([(0, 0), (width, height)], fill=sky)

    # Sun & seamless puffy clouds positioned cleanly below top badge
    draw.ellipse([(835, 275), (985, 425)], fill="#FFE066", outline=OUTLINE, width=6)
    clouds = [(210, 340), (540, 295), (735, 425)]
    for cx, cy in clouds:
        # Draw dark outline puffs first, then seamless white fill on top
        draw.ellipse(
            [(cx - 90, cy - 35), (cx + 90, cy + 45)], fill=OUTLINE, outline=OUTLINE, width=4
        )
        draw.ellipse(
            [(cx - 55, cy - 68), (cx + 55, cy + 25)], fill=OUTLINE, outline=OUTLINE, width=4
        )
    for cx, cy in clouds:
        draw.ellipse([(cx - 84, cy - 29), (cx + 84, cy + 39)], fill="#FFFFFF")
        draw.ellipse([(cx - 49, cy - 62), (cx + 49, cy + 20)], fill="#FFFFFF")

    # Rolling pastel hills
    draw.ellipse(
        [(-200, int(height * 0.64)), (int(width * 0.85), int(height * 1.15))],
        fill="#95D5B2",
        outline=OUTLINE,
        width=6,
    )
    draw.ellipse(
        [(int(width * 0.2), int(height * 0.68)), (width + 220, int(height * 1.18))],
        fill="#74C69D",
        outline=OUTLINE,
        width=6,
    )


def _draw_character(
    draw: ImageDraw.ImageDraw,
    char: CharacterProfile,
    cx: int,
    cy: int,
    scale: float = 1.0,
) -> None:
    """Draw original flat 2D storybook vector characters matching character_bible.yaml."""
    s = scale
    ol = char.palette.outline
    w = max(4, int(7 * s))

    def box(dx1: float, dy1: float, dx2: float, dy2: float) -> list[tuple[float, float]]:
        return [(cx + dx1 * s, cy + dy1 * s), (cx + dx2 * s, cy + dy2 * s)]

    cid = char.id
    if cid == "pipo":
        # Big fluffy white-tipped tail (compact enough not to cover side co-stars)
        draw.ellipse(box(75, 40, 235, 170), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(165, 52, 235, 142), fill="#FFFFFF", outline=ol, width=w)
        # Round body & head
        draw.ellipse(box(-125, 20, 125, 230), fill=char.palette.primary, outline=ol, width=w)
        draw.polygon(
            [
                (cx - 115 * s, cy - 90 * s),
                (cx - 150 * s, cy - 235 * s),
                (cx - 40 * s, cy - 140 * s),
            ],
            fill=char.palette.primary,
            outline=ol,
            width=w,
        )
        draw.polygon(
            [
                (cx + 115 * s, cy - 90 * s),
                (cx + 150 * s, cy - 235 * s),
                (cx + 40 * s, cy - 140 * s),
            ],
            fill=char.palette.primary,
            outline=ol,
            width=w,
        )
        draw.ellipse(box(-145, -165, 145, 75), fill=char.palette.primary, outline=ol, width=w)
        # Warm cream cheeks
        draw.ellipse(box(-125, -50, -35, 30), fill=char.palette.secondary)
        draw.ellipse(box(35, -50, 125, 30), fill=char.palette.secondary)
        # Small green explorer scarf
        draw.rounded_rectangle(
            [(cx - 110 * s, cy + 40 * s), (cx + 110 * s, cy + 92 * s)],
            radius=int(24 * s),
            fill=char.palette.accent,
            outline=ol,
            width=w,
        )
        draw.polygon(
            [(cx + 25 * s, cy + 78 * s), (cx + 85 * s, cy + 165 * s), (cx + 15 * s, cy + 170 * s)],
            fill=char.palette.accent,
            outline=ol,
            width=w,
        )
    elif cid == "luna":
        # Tall lavender bunny ears with golden star mark on right ear
        draw.ellipse(box(-105, -295, -25, -80), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(25, -295, 105, -80), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-85, -265, -45, -110), fill=char.palette.secondary)
        draw.ellipse(box(45, -265, 85, -110), fill=char.palette.secondary)
        _draw_star(
            draw,
            cx + 65 * s,
            cy - 205 * s,
            26 * s,
            12 * s,
            fill=char.palette.accent,
            outline=ol,
            width=max(2, int(3 * s)),
        )
        # Round body & head
        draw.ellipse(box(-110, 20, 110, 230), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-135, -145, 135, 85), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-45, 50, 45, 155), fill=char.palette.secondary)
    elif cid == "bobo":
        # Plump soft grey-green hippo
        draw.ellipse(box(-175, -10, 175, 245), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-115, -180, -55, -115), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(55, -180, 115, -115), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-145, -155, 145, 70), fill=char.palette.primary, outline=ol, width=w)
        # Wide rounded hippo snout & coral polka patch
        draw.ellipse(box(-115, -45, 115, 75), fill=char.palette.secondary, outline=ol, width=w)
        draw.ellipse(box(-55, -20, -25, 5), fill=ol)
        draw.ellipse(box(25, -20, 55, 5), fill=ol)
        draw.ellipse(box(40, 110, 110, 175), fill=char.palette.accent, outline=ol, width=w)
    elif cid == "grumpo":
        # Spiky teal hedgehog-monster spikes
        for angle_deg in range(-160, 20, 28):
            rad = math.radians(angle_deg)
            tx = cx + 215 * s * math.cos(rad)
            ty = cy - 25 * s + 215 * s * math.sin(rad)
            b1 = (cx + 125 * s * math.cos(rad - 0.2), cy - 25 * s + 125 * s * math.sin(rad - 0.2))
            b2 = (cx + 125 * s * math.cos(rad + 0.2), cy - 25 * s + 125 * s * math.sin(rad + 0.2))
            draw.polygon([(tx, ty), b1, b2], fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-150, -140, 150, 195), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-95, 20, 95, 165), fill=char.palette.secondary, outline=ol, width=w)
    elif cid == "trixy":
        # Orange-and-violet raccoon with striped tail
        for idx, stripe_col in enumerate(["#FF7B00", "#8338EC", "#FF7B00", "#8338EC"]):
            ox = 105 + idx * 38
            draw.ellipse(box(ox, 35, ox + 58, 130), fill=stripe_col, outline=ol, width=w)
        draw.ellipse(box(-120, 25, 120, 225), fill=char.palette.primary, outline=ol, width=w)
        draw.polygon(
            [
                (cx - 125 * s, cy - 95 * s),
                (cx - 140 * s, cy - 220 * s),
                (cx - 45 * s, cy - 145 * s),
            ],
            fill=char.palette.secondary,
            outline=ol,
            width=w,
        )
        draw.polygon(
            [
                (cx + 125 * s, cy - 95 * s),
                (cx + 140 * s, cy - 220 * s),
                (cx + 45 * s, cy - 145 * s),
            ],
            fill=char.palette.secondary,
            outline=ol,
            width=w,
        )
        draw.ellipse(box(-140, -155, 140, 75), fill=char.palette.primary, outline=ol, width=w)
        # Raccoon bandit mask
        draw.rounded_rectangle(
            [(cx - 115 * s, cy - 88 * s), (cx + 115 * s, cy - 15 * s)],
            radius=int(32 * s),
            fill=char.palette.secondary,
            outline=ol,
            width=w,
        )
    else:
        # Professor Hoot: owl in round glasses
        draw.ellipse(box(-145, -35, 145, 225), fill=char.palette.primary, outline=ol, width=w)
        draw.ellipse(box(-95, 20, 95, 200), fill=char.palette.secondary, outline=ol, width=w)
        draw.ellipse(box(-130, -170, 130, 55), fill=char.palette.primary, outline=ol, width=w)
        # Round blue glasses
        glass_w = max(5, int(10 * s))
        draw.ellipse(
            box(-105, -110, -10, -15), fill="#FFFFFF", outline=char.palette.accent, width=glass_w
        )
        draw.ellipse(
            box(10, -110, 105, -15), fill="#FFFFFF", outline=char.palette.accent, width=glass_w
        )
        draw.line(
            [(cx - 10 * s, cy - 62 * s), (cx + 10 * s, cy - 62 * s)],
            fill=char.palette.accent,
            width=max(4, int(8 * s)),
        )
        # Tiny red bow tie
        bow_w = max(3, int(4 * s))
        draw.polygon(
            [(cx, cy + 45 * s), (cx - 42 * s, cy + 25 * s), (cx - 42 * s, cy + 65 * s)],
            fill="#E63946",
            outline=ol,
            width=bow_w,
        )
        draw.polygon(
            [(cx, cy + 45 * s), (cx + 42 * s, cy + 25 * s), (cx + 42 * s, cy + 65 * s)],
            fill="#E63946",
            outline=ol,
            width=bow_w,
        )

    # Shared friendly facial features (eyes + nose/beak + expression)
    eye_y = -62 if cid != "bobo" else -85
    eye_w = max(2, int(4 * s))
    draw.ellipse(
        box(-65, eye_y - 22, -25, eye_y + 18), fill="#FFFFFF", outline=ol, width=eye_w
    )
    draw.ellipse(
        box(25, eye_y - 22, 65, eye_y + 18), fill="#FFFFFF", outline=ol, width=eye_w
    )
    draw.ellipse(box(-52, eye_y - 10, -32, eye_y + 10), fill=ol)
    draw.ellipse(box(32, eye_y - 10, 52, eye_y + 10), fill=ol)

    if cid == "grumpo":
        # Silly permanent grumpy frown & slanted eyebrows
        brow_w = max(4, int(7 * s))
        draw.line([(cx - 72 * s, cy - 98 * s), (cx - 22 * s, cy - 78 * s)], fill=ol, width=brow_w)
        draw.line([(cx + 72 * s, cy - 98 * s), (cx + 22 * s, cy - 78 * s)], fill=ol, width=brow_w)
        draw.arc(box(-42, -5, 42, 35), start=195, end=345, fill=ol, width=brow_w)
    elif cid == "professor_hoot":
        draw.polygon(
            [(cx - 18 * s, cy - 35 * s), (cx + 18 * s, cy - 35 * s), (cx, cy - 5 * s)],
            fill="#FFB703",
            outline=ol,
            width=eye_w,
        )
    else:
        if cid != "bobo":
            draw.ellipse(box(-14, -22, 14, -2), fill=ol)
            draw.arc(box(-36, -15, 36, 28), start=15, end=165, fill=ol, width=max(4, int(6 * s)))
        else:
            draw.arc(box(-45, 10, 45, 50), start=15, end=165, fill=ol, width=max(4, int(6 * s)))


def _draw_pose_overlay(
    draw: ImageDraw.ImageDraw,
    char: CharacterProfile,
    pose: str,
    cx: int,
    cy: int,
    scale: float,
) -> None:
    """Apply simple Pillow expression/pose variations for mock character asset libraries."""
    s = scale
    ol = char.palette.outline
    w = max(3, int(5 * s))
    if pose == "surprised":
        draw.ellipse(
            [(cx - 18 * s, cy + 4 * s), (cx + 18 * s, cy + 42 * s)],
            fill="#FF758F",
            outline=ol,
            width=w,
        )
    elif pose == "talking":
        draw.chord(
            [(cx - 26 * s, cy - 2 * s), (cx + 26 * s, cy + 40 * s)],
            start=0,
            end=180,
            fill="#FF758F",
            outline=ol,
            width=w,
        )
    elif pose == "sad":
        draw.arc(
            [(cx - 32 * s, cy + 8 * s), (cx + 32 * s, cy + 44 * s)],
            start=200,
            end=340,
            fill=ol,
            width=w,
        )
    elif pose == "naughty_grin":
        draw.arc(
            [(cx - 38 * s, cy - 10 * s), (cx + 38 * s, cy + 32 * s)],
            start=10,
            end=170,
            fill=ol,
            width=w,
        )
        draw.line(
            [(cx - 65 * s, cy - 102 * s), (cx - 18 * s, cy - 86 * s)],
            fill=ol,
            width=w,
        )


def render_mock_character_pose(
    char: CharacterProfile,
    pose: str,
    output_path: Path,
    max_dim: int = 768,
) -> Path:
    """Render a transparent RGBA Pillow character pose sprite for local/mock asset testing."""
    canvas_size = 768
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    _draw_character(draw, char, cx=canvas_size // 2, cy=int(canvas_size * 0.56), scale=1.28)
    _draw_pose_overlay(
        draw, char, pose=pose, cx=canvas_size // 2, cy=int(canvas_size * 0.56), scale=1.28
    )

    if pose == "walking":
        img = img.rotate(-6, resample=Image.Resampling.BICUBIC, expand=False)

    trimmed = trim_and_resize_rgba(img, max_dim=max_dim, pad_px=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trimmed.save(output_path, format="PNG", optimize=True)
    return output_path


def render_mock_background(
    bg_id: str,
    output_path: Path,
    width: int = 720,
    height: int = 1280,
) -> Path:
    """Render a distinct storybook background PNG for local/mock scene composition."""
    palettes = {
        "garden": ("#CBEFFF", "#95D5B2", "#74C69D", "#FFE066"),
        "kitchen": ("#FFF3D6", "#F8EDEB", "#E8C5A5", "#FFD166"),
        "playground": ("#BDE0FE", "#A7E8BD", "#80ED99", "#FFCA3A"),
        "classroom": ("#FFE8D6", "#DDB892", "#B08968", "#4CC9F0"),
        "night_sky": ("#2B2D42", "#3D405B", "#264653", "#FFE66D"),
        "playroom": ("#FDF0D5", "#CDEAC0", "#B5E2FA", "#FFADAD"),
        "festive_courtyard": ("#3C2A4D", "#5E4378", "#48335E", "#FFD166"),
    }
    sky, hill1, hill2, orb = palettes.get(bg_id, ("#CBEFFF", "#95D5B2", "#74C69D", "#FFE066"))

    img = Image.new("RGB", (width, height), sky)
    draw = ImageDraw.Draw(img)

    # Sun/moon orb
    orb_x = int(width * 0.78)
    orb_y = int(height * 0.16)
    orb_r = int(width * 0.10)
    draw.ellipse(
        [(orb_x - orb_r, orb_y - orb_r), (orb_x + orb_r, orb_y + orb_r)],
        fill=orb,
        outline=OUTLINE,
        width=4,
    )

    if bg_id in {"night_sky", "festive_courtyard"}:
        for sx, sy in [(110, 220), (260, 150), (420, 260), (610, 390), (180, 440)]:
            _draw_star(draw, sx, sy, 18, 8, fill="#FFE66D", width=2)
    else:
        clouds = [(int(width * 0.28), int(height * 0.24)), (int(width * 0.56), int(height * 0.18))]
        for cx, cy in clouds:
            draw.ellipse(
                [(cx - 64, cy - 28), (cx + 64, cy + 32)],
                fill="#FFFFFF",
                outline=OUTLINE,
                width=3,
            )

    if bg_id in {"kitchen", "classroom", "playroom"}:
        # Cozy interior wall + floor band
        floor_y = int(height * 0.62)
        draw.rectangle([(0, floor_y), (width, height)], fill=hill1, outline=OUTLINE, width=4)
        draw.rectangle(
            [(60, int(height * 0.26)), (int(width * 0.44), int(height * 0.48))],
            fill="#FFFDF7",
            outline=OUTLINE,
            width=4,
        )
    else:
        draw.ellipse(
            [(-150, int(height * 0.62)), (int(width * 0.88), int(height * 1.15))],
            fill=hill1,
            outline=OUTLINE,
            width=5,
        )
        draw.ellipse(
            [(int(width * 0.18), int(height * 0.68)), (width + 180, int(height * 1.18))],
            fill=hill2,
            outline=OUTLINE,
            width=5,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)
    return output_path


class MockImageProvider(ImageProvider):
    """Zero-cost local Pillow vector illustrator for consistent 9:16 scene PNGs."""

    @property
    def provider_name(self) -> str:
        return "mock_image"

    def generate_scene_image(
        self,
        scene: SceneLine,
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        char = bible.get_character(scene.speaker_id)

        img = Image.new("RGB", (width, height), "#CBEFFF")
        draw = ImageDraw.Draw(img)
        _draw_storybook_background(draw, width, height, scene.scene_number)

        # Draw speaker character centrally in the upper-middle storybook stage
        _draw_character(draw, char, cx=width // 2, cy=int(height * 0.50), scale=1.45)

        # Top badge showing channel & speaker
        badge_font = load_storybook_font(44)
        draw.rounded_rectangle(
            [(70, 75), (width - 70, 175)],
            radius=36,
            fill="#FFFFFF",
            outline=OUTLINE,
            width=5,
        )
        draw.text(
            (width // 2, 125),
            f"{bible.channel_name}  •  {char.name}",
            fill=OUTLINE,
            font=badge_font,
            anchor="mm",
        )

        img.save(output_path, format="PNG")
        logger.info("MockImageProvider saved scene %d image -> %s", scene.scene_number, output_path)
        return VisualAsset(
            scene_number=scene.scene_number,
            image_path=str(output_path),
            prompt_used=scene.visual_prompt,
            character_ids=[char.id],
            motion_effect=scene.motion_effect,
            provider_name=self.provider_name,
        )

    def generate_title_card(
        self,
        title: str,
        characters: list[CharacterProfile],
        bible: CharacterBible,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
    ) -> VisualAsset:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        img = Image.new("RGB", (width, height), "#FFF1C9")
        draw = ImageDraw.Draw(img)
        _draw_storybook_background(draw, width, height, scene_number=0)

        # Banner card at top (kept compact so sky & characters breathe)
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
            bible.channel_name.upper(),
            fill="#2A9D8F",
            font=brand_font,
            anchor="mm",
        )

        # Word-wrap title nicely inside banner
        words = title.split()
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            trial = " ".join(current + [word])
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

        # Showcase up to 3 featured characters side-by-side without overlapping faces
        featured = characters[:3] if characters else [bible.characters[0]]
        if len(featured) == 1:
            positions = [(width // 2, int(height * 0.57), 1.45)]
        elif len(featured) == 2:
            positions = [
                (int(width * 0.30), int(height * 0.58), 1.10),
                (int(width * 0.70), int(height * 0.58), 1.10),
            ]
        else:
            positions = [
                (int(width * 0.21), int(height * 0.65), 0.84),
                (int(width * 0.79), int(height * 0.65), 0.84),
                (int(width * 0.50), int(height * 0.52), 0.96),
            ]

        for char, (px, py, pscale) in zip(featured, positions, strict=False):
            _draw_character(draw, char, cx=px, cy=py, scale=pscale)

        prompt_used = (
            f"Title card for '{title}' featuring {', '.join(c.name for c in featured)}; "
            f"{bible.art_style.prompt_suffix}"
        )
        img.save(output_path, format="PNG")
        logger.info("MockImageProvider saved title/thumbnail card -> %s", output_path)
        return VisualAsset(
            scene_number=0,
            image_path=str(output_path),
            prompt_used=prompt_used,
            character_ids=[c.id for c in featured],
            motion_effect="zoom_in",
            provider_name=self.provider_name,
        )
