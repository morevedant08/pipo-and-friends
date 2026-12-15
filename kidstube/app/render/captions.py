"""Caption chunking and transparent PNG overlay rendering for FFmpeg."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from app.providers.mock_image import OUTLINE, load_storybook_font
from app.schemas.config import CharacterBible
from app.schemas.pipeline import WordTiming


@dataclass(frozen=True)
class CaptionOverlay:
    """Single timed caption chunk and rendered RGBA PNG overlay."""

    text: str
    speaker_name: str
    accent_color: str
    start_sec: float
    end_sec: float
    image_path: str


def build_caption_chunks(
    word_timings: list[WordTiming],
    bible: CharacterBible,
    max_words_per_chunk: int = 4,
) -> list[tuple[str, str, str, float, float]]:
    """Group word-level timings into readable caption chunks staying inside scene bounds."""
    if not word_timings:
        return []

    chunks: list[tuple[str, str, str, float, float]] = []
    buffer: list[WordTiming] = []

    def flush() -> None:
        if not buffer:
            return
        char = bible.get_character(buffer[0].speaker_id)
        text = " ".join(w.word for w in buffer)
        start = buffer[0].start_sec
        end = max(buffer[-1].end_sec, start + 0.25)
        chunks.append((text, char.name, char.palette.primary, start, end))
        buffer.clear()

    for wt in word_timings:
        if buffer and (
            wt.scene_number != buffer[-1].scene_number
            or wt.speaker_id != buffer[-1].speaker_id
            or len(buffer) >= max_words_per_chunk
        ):
            flush()
        buffer.append(wt)
    flush()

    # Extend non-overlapping gaps slightly up to next chunk start for smooth reading
    smoothed: list[tuple[str, str, str, float, float]] = []
    for idx, (text, speaker, color, start, end) in enumerate(chunks):
        if idx + 1 < len(chunks):
            next_start = chunks[idx + 1][3]
            end = min(max(end, min(end + 0.15, next_start - 0.02)), next_start)
        smoothed.append((text, speaker, color, round(start, 3), round(max(end, start + 0.2), 3)))
    return smoothed


def render_caption_overlays(
    word_timings: list[WordTiming],
    bible: CharacterBible,
    output_dir: Path,
    width: int = 1080,
    height: int = 1920,
    max_words_per_chunk: int = 4,
) -> list[CaptionOverlay]:
    """Render each caption chunk as a crisp transparent 1080x1920 RGBA PNG overlay."""
    captions_dir = output_dir / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    chunks = build_caption_chunks(
        word_timings=word_timings,
        bible=bible,
        max_words_per_chunk=max_words_per_chunk,
    )
    speaker_font = load_storybook_font(34)
    caption_font = load_storybook_font(62)

    overlays: list[CaptionOverlay] = []
    for idx, (text, speaker_name, accent_color, start_sec, end_sec) in enumerate(chunks):
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)

        # Speaker pill above caption box
        pill_w, pill_h = 280, 56
        pill_x1 = (width - pill_w) // 2
        pill_y1 = int(height * 0.72)
        draw.rounded_rectangle(
            [(pill_x1, pill_y1), (pill_x1 + pill_w, pill_y1 + pill_h)],
            radius=28,
            fill=accent_color,
            outline=OUTLINE,
            width=4,
        )
        draw.text(
            (width // 2, pill_y1 + pill_h // 2),
            speaker_name.upper(),
            fill=OUTLINE,
            font=speaker_font,
            anchor="mm",
        )

        # High-contrast caption banner
        box_x1, box_y1 = 70, pill_y1 + pill_h + 14
        box_x2, box_y2 = width - 70, pill_y1 + pill_h + 170
        draw.rounded_rectangle(
            [(box_x1, box_y1), (box_x2, box_y2)],
            radius=36,
            fill=(43, 45, 66, 232),
            outline="#FFFFFF",
            width=5,
        )
        draw.text(
            (width // 2, (box_y1 + box_y2) // 2),
            text,
            fill="#FFE66D",
            font=caption_font,
            anchor="mm",
            stroke_width=3,
            stroke_fill="#1D1E2C",
        )

        out_path = captions_dir / f"caption_{idx:03d}.png"
        canvas.save(out_path, format="PNG")
        overlays.append(
            CaptionOverlay(
                text=text,
                speaker_name=speaker_name,
                accent_color=accent_color,
                start_sec=start_sec,
                end_sec=end_sec,
                image_path=str(out_path),
            )
        )

    return overlays
