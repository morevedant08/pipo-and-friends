"""Grounded stage props, contact shadows, terrain cushions, and comic reaction badges."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

from app.providers.mock_image import OUTLINE, load_storybook_font

GROUND_FLOOR_Y_RATIOS: dict[str, float] = {
    "playroom": 0.682,
    "playground": 0.684,
    "kitchen": 0.680,
    "garden": 0.684,
    "classroom": 0.680,
    "night_sky": 0.684,
    "festive_courtyard": 0.682,
}

DEFAULT_FLOOR_Y_RATIO = 0.682

PROP_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("block_tower", ("block", "tower", "brick", "stack", "build", "sharing_blocks")),
    (
        "blueberry_muffins",
        ("muffin", "blueberry", "cookie", "crumb", "kitchen", "bakery", "trixy_cookie"),
    ),
    ("soap_bubbles", ("soap", "bubble", "wash", "puddle", "muddy", "brush", "teeth", "wash_hands")),
    ("glowing_star", ("star", "twinkle", "moon", "night", "sky", "why_stars")),
    (
        "quiz_mystery_card",
        ("quiz", "riddle", "animal", "giraffe", "horse", "sleep", "guess", "hoot_animal"),
    ),
    ("paper_lantern", ("lantern", "festival", "ribbon", "diwali", "glow", "lantern_festival")),
    ("paint_brushes", ("paint", "chalk", "rainbow", "color", "colour", "draw", "mural")),
    ("garden_flower", ("flower", "butterfly", "nectar", "garden", "sprout", "spring", "daisy")),
)


def trim_sprite_rgba(img: Image.Image, pad: int = 2) -> Image.Image:
    """Crop empty transparent margins so the sprite's bottom touches real painted shoes."""
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba
    x1 = max(0, bbox[0] - pad)
    y1 = max(0, bbox[1] - pad)
    x2 = min(rgba.width, bbox[2] + pad)
    y2 = min(rgba.height, bbox[3] + pad)
    return rgba.crop((x1, y1, x2, y2))


def get_floor_y_ratio(background_id: str) -> float:
    return GROUND_FLOOR_Y_RATIOS.get(background_id, DEFAULT_FLOOR_Y_RATIO)


def infer_prop_for_scene(text_hint: str, *, scene_number: int = 1) -> str:
    """Select the storybook prop id matching a scene's story beat or topic."""
    lowered = text_hint.lower()
    best_id = "block_tower"
    best_hits = 0
    for prop_id, keywords in PROP_KEYWORDS:
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_id = prop_id
    if best_hits > 0:
        return best_id
    cycle = ("block_tower", "garden_flower", "glowing_star", "quiz_mystery_card")
    return cycle[max(0, scene_number - 1) % len(cycle)]


def apply_ground_stage_cushion(
    canvas: Image.Image,
    background_id: str,
    floor_y_ratio: float,
) -> Image.Image:
    """Add a cohesive storybook stage hill/rug at foot level so scenes feel anchored."""
    if background_id not in {"night_sky", "festive_courtyard"}:
        return canvas
    out = canvas.convert("RGBA")
    w, h = out.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    horizon_y = int(round(h * (floor_y_ratio - 0.055)))
    hill_top = int(round(h * (floor_y_ratio - 0.11)))

    if background_id == "night_sky":
        # Cozy moonlit grassy hill slope + glowing rim so characters stand firmly on land
        draw.chord(
            [(-int(w * 0.25), hill_top), (int(w * 1.25), int(h * 1.15))],
            start=180,
            end=360,
            fill=(45, 78, 96, 232),
        )
        draw.chord(
            [(-int(w * 0.18), horizon_y), (int(w * 1.18), int(h * 1.18))],
            start=180,
            end=360,
            fill=(62, 108, 114, 240),
        )
        # Warm woven blanket patch right beneath the characters' feet
        mat_y1 = int(round(h * (floor_y_ratio - 0.032)))
        mat_y2 = int(round(h * (floor_y_ratio + 0.045)))
        draw.ellipse(
            [(int(w * 0.07), mat_y1), (int(w * 0.93), mat_y2)],
            fill=(244, 162, 97, 235),
            outline=OUTLINE,
            width=max(2, int(round(4 * w / 1080.0))),
        )
    else:
        # Warm sandstone courtyard rug beneath festive dancers
        mat_y1 = int(round(h * (floor_y_ratio - 0.030)))
        mat_y2 = int(round(h * (floor_y_ratio + 0.045)))
        draw.ellipse(
            [(int(w * 0.08), mat_y1), (int(w * 0.92), mat_y2)],
            fill=(255, 224, 150, 175),
            outline=(180, 120, 60, 180),
            width=max(2, int(round(3 * w / 1080.0))),
        )

    return Image.alpha_composite(out, overlay)


def draw_contact_shadow(
    frame_rgb: Image.Image,
    cx: int,
    ground_y: int,
    sprite_width: int,
    height_offset_px: float = 0.0,
    opacity_scale: float = 1.0,
) -> None:
    """Paste a soft elliptical floor shadow directly under a grounded character's shoes."""
    lift_factor = max(0.55, 1.0 - abs(height_offset_px) / 70.0)
    sh_w = max(24, int(round(sprite_width * 0.62 * lift_factor)))
    sh_h = max(8, int(round(sh_w * 0.19)))
    alpha_outer = max(12, min(115, int(round(68 * lift_factor * opacity_scale))))
    alpha_inner = max(20, min(145, int(round(98 * lift_factor * opacity_scale))))

    patch = Image.new("RGBA", (sh_w + 8, sh_h + 8), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    draw.ellipse([(2, 2), (sh_w + 5, sh_h + 5)], fill=(25, 28, 44, alpha_outer))
    inset_x = max(6, sh_w // 6)
    inset_y = max(3, sh_h // 5)
    draw.ellipse(
        [(inset_x, inset_y), (sh_w + 7 - inset_x, sh_h + 7 - inset_y)],
        fill=(18, 20, 34, alpha_inner),
    )

    px = cx - patch.width // 2
    py = ground_y - patch.height // 2 - max(2, sh_h // 6)
    if (
        px < frame_rgb.width
        and py < frame_rgb.height
        and px + patch.width > 0
        and py + patch.height > 0
    ):
        frame_rgb.paste(patch, (px, py), patch)


def render_story_prop_sprite(
    prop_id: str,
    size: int = 320,
    *,
    assets_dir: Path | None = None,
    wobble_deg: float = 0.0,
) -> Image.Image:
    """Return a transparent RGBA storybook prop (approved PNG override if present, else vector)."""
    if assets_dir is not None:
        custom_path = assets_dir / "props" / f"{prop_id}.png"
        if custom_path.exists():
            with Image.open(custom_path) as raw:
                trimmed = trim_sprite_rgba(raw)
                scale = size / float(max(trimmed.width, trimmed.height, 1))
                return trimmed.resize(
                    (max(16, int(round(trimmed.width * scale))),
                     max(16, int(round(trimmed.height * scale)))),
                    Image.Resampling.LANCZOS,
                )

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    lw = max(2, int(round(size * 0.022)))

    if prop_id == "block_tower":
        specs = [
            ((0.20, 0.72, 0.80, 0.96), "#FF6B6B", "#FFE066"),
            ((0.24, 0.48, 0.76, 0.72), "#4ECDC4", "#FFFFFF"),
            ((0.29, 0.25, 0.71, 0.48), "#FFD166", "#2B2D42"),
            ((0.36, 0.06, 0.64, 0.25), "#A78BFA", "#FFE066"),
        ]
        for (x1f, y1f, x2f, y2f), fill_c, dot_c in specs:
            x1, y1, x2, y2 = int(size * x1f), int(size * y1f), int(size * x2f), int(size * y2f)
            draw.rounded_rectangle(
                [(x1, y1), (x2, y2)],
                radius=max(6, size // 28),
                fill=fill_c,
                outline=OUTLINE,
                width=lw,
            )
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            r = max(4, (y2 - y1) // 5)
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=dot_c, outline=OUTLINE, width=2)
    elif prop_id == "blueberry_muffins":
        # Ceramic plate + golden muffin + bright blueberries
        draw.ellipse(
            [(int(size * 0.08), int(size * 0.68)), (int(size * 0.92), int(size * 0.92))],
            fill="#FFFFFF",
            outline=OUTLINE,
            width=lw,
        )
        draw.polygon(
            [
                (int(size * 0.28), int(size * 0.56)),
                (int(size * 0.72), int(size * 0.56)),
                (int(size * 0.65), int(size * 0.80)),
                (int(size * 0.35), int(size * 0.80)),
            ],
            fill="#F4A261",
            outline=OUTLINE,
            width=lw,
        )
        draw.chord(
            [(int(size * 0.20), int(size * 0.24)), (int(size * 0.80), int(size * 0.68))],
            start=170,
            end=370,
            fill="#F8C87A",
            outline=OUTLINE,
            width=lw,
        )
        for bx, by in [(0.38, 0.42), (0.54, 0.34), (0.62, 0.48), (0.45, 0.52), (0.20, 0.82)]:
            r = max(4, int(size * 0.052))
            cx, cy = int(size * bx), int(size * by)
            draw.ellipse(
                [(cx - r, cy - r), (cx + r, cy + r)], fill="#4361EE", outline=OUTLINE, width=2
            )
    elif prop_id == "soap_bubbles":
        # Minty soap bar + floating iridescent bubbles
        draw.rounded_rectangle(
            [(int(size * 0.20), int(size * 0.66)), (int(size * 0.72), int(size * 0.92))],
            radius=max(10, size // 12),
            fill="#72EFDD",
            outline=OUTLINE,
            width=lw,
        )
        for bx, by, br, tint in [
            (0.46, 0.38, 0.17, (190, 240, 255, 195)),
            (0.70, 0.24, 0.13, (235, 210, 255, 195)),
            (0.28, 0.22, 0.10, (255, 225, 240, 195)),
            (0.76, 0.52, 0.11, (200, 255, 235, 195)),
        ]:
            cx, cy, r = int(size * bx), int(size * by), int(size * br)
            draw.ellipse(
                [(cx - r, cy - r), (cx + r, cy + r)], fill=tint, outline="#4EA8DE", width=lw
            )
            hr = max(3, r // 4)
            draw.ellipse(
                [(cx - r // 2, cy - r // 2), (cx - r // 2 + hr, cy - r // 2 + hr)],
                fill="#FFFFFF",
            )
    elif prop_id == "glowing_star":
        pts: list[tuple[int, int]] = []
        cx, cy = size // 2, int(size * 0.48)
        r_out, r_in = int(size * 0.40), int(size * 0.18)
        for idx in range(10):
            ang = math.radians(-90 + idx * 36)
            rad = r_out if idx % 2 == 0 else r_in
            pts.append((int(round(cx + rad * math.cos(ang))), int(round(cy + rad * math.sin(ang)))))
        draw.polygon(pts, fill="#FFE066", outline=OUTLINE, width=lw)
        draw.ellipse([(cx - 20, cy - 12), (cx - 8, cy)], fill=OUTLINE)
        draw.ellipse([(cx + 8, cy - 12), (cx + 20, cy)], fill=OUTLINE)
        draw.arc([(cx - 18, cy - 4), (cx + 18, cy + 16)], start=15, end=165, fill=OUTLINE, width=lw)
    elif prop_id == "quiz_mystery_card":
        draw.rounded_rectangle(
            [(int(size * 0.16), int(size * 0.12)), (int(size * 0.84), int(size * 0.88))],
            radius=max(12, size // 12),
            fill="#FFF3B0",
            outline=OUTLINE,
            width=lw,
        )
        draw.rounded_rectangle(
            [(int(size * 0.22), int(size * 0.18)), (int(size * 0.78), int(size * 0.82))],
            radius=max(8, size // 16),
            fill="#7209B7",
            outline=OUTLINE,
            width=max(2, lw // 2),
        )
        q_font = load_storybook_font(max(24, int(round(size * 0.44))))
        draw.text((size // 2, size // 2), "?", fill="#FFE033", font=q_font, anchor="mm")
    elif prop_id == "paper_lantern":
        draw.line([(size // 2, 6), (size // 2, int(size * 0.22))], fill=OUTLINE, width=lw)
        draw.ellipse(
            [(int(size * 0.22), int(size * 0.22)), (int(size * 0.78), int(size * 0.76))],
            fill="#FF758F",
            outline=OUTLINE,
            width=lw,
        )
        draw.ellipse(
            [(int(size * 0.34), int(size * 0.24)), (int(size * 0.66), int(size * 0.74))],
            fill="#FFE066",
            outline=OUTLINE,
            width=max(2, lw // 2),
        )
        draw.rectangle(
            [(int(size * 0.36), int(size * 0.74)), (int(size * 0.64), int(size * 0.84))],
            fill="#F4A261",
            outline=OUTLINE,
            width=lw,
        )
    else:
        # Paintbrush / flower bright storybook medallion fallback
        draw.ellipse(
            [(int(size * 0.18), int(size * 0.18)), (int(size * 0.82), int(size * 0.82))],
            fill="#FFADAD",
            outline=OUTLINE,
            width=lw,
        )
        draw.ellipse(
            [(int(size * 0.32), int(size * 0.32)), (int(size * 0.68), int(size * 0.68))],
            fill="#FFE066",
            outline=OUTLINE,
            width=lw,
        )

    trimmed = trim_sprite_rgba(canvas, pad=4)
    if abs(wobble_deg) > 0.2:
        trimmed = trimmed.rotate(wobble_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return trimmed


def build_reaction_badge(
    badge_kind: str,
    width: int,
    *,
    label_text: str = "",
) -> Image.Image:
    """Create a bright comic reaction bubble (`?!`, `!`, `sparkles`, `music`, `countdown`)."""
    scale = max(0.3, width / 1080.0)
    sz = max(48, int(round(132 * scale)))
    patch = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    lw = max(2, int(round(4 * scale)))
    font = load_storybook_font(max(18, int(round(48 * scale))))

    if badge_kind in {"surprise", "question"}:
        sym = "?!" if badge_kind == "surprise" else "?"
        bg = "#FFE033" if badge_kind == "surprise" else "#A0E7E5"
        draw.ellipse([(6, 6), (sz - 12, sz - 18)], fill=bg, outline=OUTLINE, width=lw)
        draw.polygon(
            [(sz // 3, sz - 22), (sz // 2 - 4, sz - 18), (sz // 4, sz - 4)],
            fill=bg,
            outline=OUTLINE,
        )
        draw.text((sz // 2 - 3, sz // 2 - 4), sym, fill=OUTLINE, font=font, anchor="mm")
    elif badge_kind == "music":
        draw.rounded_rectangle(
            [(6, 10), (sz - 6, sz - 10)],
            radius=max(12, sz // 4),
            fill="#FFD6FF",
            outline=OUTLINE,
            width=lw,
        )
        draw.text((sz // 2, sz // 2), "♪ ♫", fill="#5E17EB", font=font, anchor="mm")
    elif badge_kind == "countdown":
        draw.ellipse([(6, 6), (sz - 6, sz - 6)], fill="#FF595E", outline="#FFFFFF", width=lw)
        draw.text(
            (sz // 2, sz // 2),
            label_text or "3-2-1!",
            fill="#FFFFFF",
            font=load_storybook_font(max(16, int(round(32 * scale)))),
            anchor="mm",
        )
    else:
        # Sparkle cluster for happy reveals & celebrations
        for cx, cy, rr, col in [
            (0.45, 0.45, 0.30, "#FFE033"),
            (0.76, 0.28, 0.16, "#FF9F1C"),
            (0.24, 0.72, 0.14, "#72EFDD"),
        ]:
            x0, y0, rad = int(sz * cx), int(sz * cy), max(6, int(sz * rr))
            pts = [
                (x0, y0 - rad),
                (x0 + rad // 3, y0 - rad // 3),
                (x0 + rad, y0),
                (x0 + rad // 3, y0 + rad // 3),
                (x0, y0 + rad),
                (x0 - rad // 3, y0 + rad // 3),
                (x0 - rad, y0),
                (x0 - rad // 3, y0 - rad // 3),
            ]
            draw.polygon(pts, fill=col, outline=OUTLINE, width=max(1, lw // 2))
    return patch
