"""Word-by-word highlighted safe-area caption chunking and compact RGBA patch rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.providers.mock_image import OUTLINE, load_storybook_font
from app.schemas.config import CharacterBible
from app.schemas.pipeline import WordTiming


@dataclass(frozen=True)
class CaptionOverlay:
    """Single timed caption state (1-3 word chunk + active word highlight inside safe zone)."""

    text: str
    speaker_name: str
    accent_color: str
    start_sec: float
    end_sec: float
    image_path: str
    words: tuple[str, ...] = ()
    active_word_index: int = 0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x1, y1, x2, y2) in video pixels


def compute_caption_safe_rect(
    width: int,
    height: int,
    *,
    safe_left_frac: float = 0.04,
    safe_right_frac: float = 0.82,
    safe_top_frac: float = 0.10,
    safe_bottom_frac: float = 0.78,
) -> tuple[int, int, int, int]:
    """Return `(x1, y1, x2, y2)` guaranteed inside the YouTube Shorts safe zone."""
    x1 = max(8, int(round(width * safe_left_frac)))
    x2 = min(width - 8, int(round(width * safe_right_frac)))
    if x2 - x1 < max(120, width // 3):
        x2 = min(width - 8, x1 + max(120, width // 2))
    y_top = max(8, int(round(height * safe_top_frac)))
    y_bottom = min(height - 8, int(round(height * safe_bottom_frac)))
    return (x1, y_top, x2, y_bottom)


def build_caption_chunks(
    word_timings: list[WordTiming],
    bible: CharacterBible,
    max_words_per_chunk: int = 3,
) -> list[tuple[str, str, str, float, float]]:
    """Group word-level timings into 1-3 word chunks staying inside scene/speaker bounds."""
    groups = _group_word_chunks(word_timings, max_words_per_chunk=max_words_per_chunk)
    chunks: list[tuple[str, str, str, float, float]] = []
    for idx, (group_words, start, end) in enumerate(groups):
        char = bible.get_character(group_words[0].speaker_id)
        text = " ".join(w.word for w in group_words)
        if idx + 1 < len(groups):
            next_start = groups[idx + 1][1]
            end = min(max(end, min(end + 0.12, next_start - 0.02)), next_start)
        start_sec = round(start, 3)
        end_sec = round(max(end, start + 0.18), 3)
        chunks.append((text, char.name, char.palette.primary, start_sec, end_sec))
    return chunks


def _group_word_chunks(
    word_timings: list[WordTiming],
    *,
    max_words_per_chunk: int = 3,
) -> list[tuple[list[WordTiming], float, float]]:
    if not word_timings:
        return []
    capped = max(1, min(int(max_words_per_chunk), 3))
    groups: list[tuple[list[WordTiming], float, float]] = []
    buffer: list[WordTiming] = []

    def flush() -> None:
        if not buffer:
            return
        start = float(buffer[0].start_sec)
        end = max(float(buffer[-1].end_sec), start + 0.18)
        groups.append((list(buffer), start, end))
        buffer.clear()

    for wt in word_timings:
        if buffer and (
            wt.scene_number != buffer[-1].scene_number
            or wt.speaker_id != buffer[-1].speaker_id
            or len(buffer) >= capped
        ):
            flush()
        buffer.append(wt)
    flush()
    return groups


def render_caption_patch(
    *,
    words: tuple[str, ...],
    active_word_index: int,
    speaker_name: str,
    accent_color: str,
    width: int,
    height: int,
    safe_left_frac: float = 0.04,
    safe_right_frac: float = 0.82,
    safe_top_frac: float = 0.10,
    safe_bottom_frac: float = 0.78,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Render a compact transparent RGBA caption patch positioned strictly inside safe bounds."""
    sx1, _sy_top, sx2, sy_bot = compute_caption_safe_rect(
        width,
        height,
        safe_left_frac=safe_left_frac,
        safe_right_frac=safe_right_frac,
        safe_top_frac=safe_top_frac,
        safe_bottom_frac=safe_bottom_frac,
    )
    safe_w = max(100, sx2 - sx1)
    scale = min(width / 1080.0, height / 1920.0)

    banner_h = max(36, int(round(104 * scale)))
    pill_h = max(15, int(round(34 * scale)))
    gap_y = max(2, int(round(5 * scale)))

    # Place sleek caption card near bottom safe limit (~0.705..0.778*H) so ground & shoes stay clear
    box_y2 = sy_bot - max(4, int(round(8 * scale)))
    box_y1 = box_y2 - banner_h
    pill_y1 = box_y1 - gap_y - pill_h
    bbox = (sx1, pill_y1, sx2, box_y2)
    patch_w = sx2 - sx1
    patch_h = max(1, box_y2 - pill_y1)

    patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)

    speaker_font_size = max(11, int(round(25 * scale)))
    speaker_font = load_storybook_font(speaker_font_size)

    # Fit word font size cleanly inside `safe_w` with generous high-contrast legibility
    font_size = max(15, int(round(56 * scale)))
    caption_font = load_storybook_font(font_size)
    display_words = [w for w in words if w.strip()] or [""]
    pad_x_word = max(4, int(round(14 * scale)))
    gap_word = max(6, int(round(18 * scale)))
    max_text_w = int(safe_w * 0.90)

    def measure_words(font_obj: Any) -> tuple[list[int], int, int]:
        widths: list[int] = []
        max_h = 0
        for token in display_words:
            tb = draw.textbbox((0, 0), token, font=font_obj)
            widths.append(max(8, int(round(tb[2] - tb[0]))))
            max_h = max(max_h, int(round(tb[3] - tb[1])))
        total = sum(widths) + gap_word * max(0, len(widths) - 1)
        return widths, max_h, total

    word_widths, word_h, words_total_w = measure_words(caption_font)
    while words_total_w > max_text_w and font_size > 12:
        font_size -= 3
        caption_font = load_storybook_font(font_size)
        word_widths, word_h, words_total_w = measure_words(caption_font)

    # Compact pill for speaker name (left-centered in safe area)
    pill_min_w = max(int(round(240 * scale)), len(speaker_name) * int(speaker_font_size * 0.8) + 28)
    pill_w = min(patch_w - 8, pill_min_w)
    pill_x1 = max(0, (patch_w - pill_w) // 2)
    outline_w = max(2, int(round(4 * scale)))
    draw.rounded_rectangle(
        [(pill_x1, 0), (pill_x1 + pill_w, pill_h)],
        radius=max(8, pill_h // 2),
        fill=accent_color,
        outline=OUTLINE,
        width=outline_w,
    )
    draw.text(
        (patch_w // 2, pill_h // 2),
        speaker_name.upper(),
        fill=OUTLINE,
        font=speaker_font,
        anchor="mm",
    )

    # Main rounded dark backdrop card inside [0 .. patch_w]
    b_top = pill_h + gap_y
    b_bot = patch_h - 1
    draw.rounded_rectangle(
        [(0, b_top), (patch_w - 1, b_bot)],
        radius=max(10, int(round(32 * scale))),
        fill=(24, 26, 40, 236),
        outline="#FFFFFF",
        width=outline_w,
    )

    # Draw words left-to-right centered inside the card, highlighting ONLY active_word_index
    cur_x = (patch_w - words_total_w) // 2
    center_y = (b_top + b_bot) // 2
    stroke_w = max(1, int(round(3 * scale)))
    for w_idx, token in enumerate(display_words):
        ww = word_widths[w_idx]
        w_cx = cur_x + ww // 2
        if w_idx == active_word_index:
            hl_pad_y = max(4, int(round(10 * scale)))
            hx1 = max(6, cur_x - pad_x_word // 2)
            hx2 = min(patch_w - 7, cur_x + ww + pad_x_word // 2)
            hy1 = max(b_top + 4, center_y - word_h // 2 - hl_pad_y)
            hy2 = min(b_bot - 4, center_y + word_h // 2 + hl_pad_y)
            draw.rounded_rectangle(
                [(hx1, hy1), (hx2, hy2)],
                radius=max(6, int(round(16 * scale))),
                fill="#FFE033",
            )
            draw.text(
                (w_cx, center_y),
                token,
                fill="#1D1E2C",
                font=caption_font,
                anchor="mm",
            )
        else:
            draw.text(
                (w_cx, center_y),
                token,
                fill="#FFFFFF",
                font=caption_font,
                anchor="mm",
                stroke_width=stroke_w,
                stroke_fill="#1D1E2C",
            )
        cur_x += ww + gap_word

    return patch, bbox


def render_caption_overlays(
    word_timings: list[WordTiming],
    bible: CharacterBible,
    output_dir: Path,
    width: int = 1080,
    height: int = 1920,
    max_words_per_chunk: int = 3,
    *,
    safe_left_frac: float = 0.04,
    safe_right_frac: float = 0.82,
    safe_top_frac: float = 0.10,
    safe_bottom_frac: float = 0.78,
    save_full_frames: bool = False,
) -> list[CaptionOverlay]:
    """Build timed 1-3 word highlight slices + compact RGBA patches inside Shorts safe zone."""
    captions_dir = output_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    groups = _group_word_chunks(word_timings, max_words_per_chunk=max_words_per_chunk)
    overlays: list[CaptionOverlay] = []

    slice_idx = 0
    for g_idx, (group_words, _g_start, g_end) in enumerate(groups):
        char = bible.get_character(group_words[0].speaker_id)
        word_tuple = tuple(w.word for w in group_words)
        group_tail_end = g_end
        if g_idx + 1 < len(groups):
            next_g_start = groups[g_idx + 1][1]
            group_tail_end = min(max(g_end, min(g_end + 0.12, next_g_start - 0.02)), next_g_start)

        for w_idx, wt in enumerate(group_words):
            w_start = float(wt.start_sec)
            if w_idx + 1 < len(group_words):
                w_end = max(w_start + 0.06, float(group_words[w_idx + 1].start_sec))
            else:
                w_end = max(w_start + 0.12, group_tail_end)

            patch, bbox = render_caption_patch(
                words=word_tuple,
                active_word_index=w_idx,
                speaker_name=char.name,
                accent_color=char.palette.primary,
                width=width,
                height=height,
                safe_left_frac=safe_left_frac,
                safe_right_frac=safe_right_frac,
                safe_top_frac=safe_top_frac,
                safe_bottom_frac=safe_bottom_frac,
            )
            out_path = captions_dir / f"caption_{slice_idx:03d}.png"
            if save_full_frames:
                full_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                full_img.alpha_composite(patch, dest=(bbox[0], bbox[1]))
                full_img.save(out_path, format="PNG")
            else:
                patch.save(out_path, format="PNG")

            overlays.append(
                CaptionOverlay(
                    text=" ".join(word_tuple),
                    speaker_name=char.name,
                    accent_color=char.palette.primary,
                    start_sec=round(w_start, 3),
                    end_sec=round(w_end, 3),
                    image_path=str(out_path),
                    words=word_tuple,
                    active_word_index=w_idx,
                    bbox=bbox,
                )
            )
            slice_idx += 1

    return overlays
