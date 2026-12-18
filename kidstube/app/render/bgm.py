"""Procedural copyright-free background music presets in PCM16 WAV format."""

from __future__ import annotations

import array
import math
import wave
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 24000


@dataclass(frozen=True)
class MusicPreset:
    """Simple procedural instrumental loop configuration."""

    id: str
    bpm: float
    melody_hz: tuple[float, ...]
    bass_hz: tuple[float, ...]
    timbre: str  # marimba | ukulele | celesta | pizzicato | woodblock | chimes


MUSIC_PRESETS: dict[str, MusicPreset] = {
    "playful_marimba": MusicPreset(
        id="playful_marimba",
        bpm=126.0,
        melody_hz=(523.25, 659.25, 783.99, 659.25, 587.33, 659.25, 783.99, 1046.50),
        bass_hz=(261.63, 261.63, 196.00, 196.00),
        timbre="marimba",
    ),
    "sunny_ukulele": MusicPreset(
        id="sunny_ukulele",
        bpm=118.0,
        melody_hz=(392.00, 493.88, 587.33, 493.88, 587.33, 659.25, 587.33, 783.99),
        bass_hz=(196.00, 293.66, 261.63, 196.00),
        timbre="ukulele",
    ),
    "starry_celesta": MusicPreset(
        id="starry_celesta",
        bpm=108.0,
        melody_hz=(698.46, 880.00, 1046.50, 880.00, 783.99, 880.00, 1046.50, 1174.66),
        bass_hz=(174.61, 220.00, 261.63, 174.61),
        timbre="celesta",
    ),
    "hopping_pizzicato": MusicPreset(
        id="hopping_pizzicato",
        bpm=132.0,
        melody_hz=(587.33, 739.99, 880.00, 739.99, 659.25, 739.99, 880.00, 1174.66),
        bass_hz=(146.83, 220.00, 196.00, 220.00),
        timbre="pizzicato",
    ),
    "cozy_woodblocks": MusicPreset(
        id="cozy_woodblocks",
        bpm=116.0,
        melody_hz=(523.25, 587.33, 659.25, 523.25, 659.25, 783.99, 659.25, 880.00),
        bass_hz=(261.63, 220.00, 174.61, 196.00),
        timbre="woodblock",
    ),
    "carnival_chimes": MusicPreset(
        id="carnival_chimes",
        bpm=122.0,
        melody_hz=(493.88, 587.33, 783.99, 659.25, 587.33, 783.99, 880.00, 987.77),
        bass_hz=(196.00, 246.94, 293.66, 196.00),
        timbre="chimes",
    ),
}

MUSIC_STYLE_ORDER: tuple[str, ...] = tuple(MUSIC_PRESETS.keys())


def resolve_music_style(style: str | None = None, *, batch_index: int = 0) -> str:
    """Resolve explicit preset name or pick deterministically across `MUSIC_STYLE_ORDER`."""
    if style and style != "auto" and style in MUSIC_PRESETS:
        return style
    return MUSIC_STYLE_ORDER[batch_index % len(MUSIC_STYLE_ORDER)]


def generate_royalty_free_bgm(
    output_path: Path,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    style: str = "playful_marimba",
    batch_index: int = 0,
) -> Path:
    """Synthesize a cozy cheerful kids' loop with fade-in/out and distinct style timbre."""
    preset = MUSIC_PRESETS[resolve_music_style(style, batch_index=batch_index)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = max(int(duration_sec * sample_rate), 1)
    beat_samples = max(int((60.0 / preset.bpm / 2.0) * sample_rate), 1)
    fade_in_samples = max(int(0.65 * sample_rate), 1)
    fade_out_samples = max(int(1.20 * sample_rate), 1)

    samples = array.array("h")
    mel_n = len(preset.melody_hz)
    bass_n = len(preset.bass_hz)
    for i in range(total_samples):
        beat_idx = i // beat_samples
        pos_in_beat = (i % beat_samples) / beat_samples
        note_freq = preset.melody_hz[beat_idx % mel_n]
        bass_freq = preset.bass_hz[(beat_idx // 2) % bass_n]

        t = i / sample_rate
        if preset.timbre == "celesta":
            note_env = math.exp(-3.4 * pos_in_beat) * min(1.0, pos_in_beat / 0.04)
            melody = (
                0.70 * math.sin(2.0 * math.pi * note_freq * t)
                + 0.30 * math.sin(4.0 * math.pi * note_freq * t)
            ) * note_env
        elif preset.timbre == "ukulele":
            note_env = math.exp(-4.2 * pos_in_beat) * min(1.0, pos_in_beat / 0.02)
            melody = (
                0.65 * math.sin(2.0 * math.pi * note_freq * t)
                + 0.25 * math.sin(6.0 * math.pi * note_freq * t)
            ) * note_env
        elif preset.timbre == "pizzicato":
            note_env = math.exp(-6.2 * pos_in_beat) * min(1.0, pos_in_beat / 0.015)
            melody = math.sin(2.0 * math.pi * note_freq * t) * note_env
        elif preset.timbre == "woodblock":
            note_env = math.exp(-5.0 * pos_in_beat) * min(1.0, pos_in_beat / 0.02)
            tick_env = math.exp(-26.0 * pos_in_beat)
            tick = 0.22 * math.sin(2.0 * math.pi * 1120.0 * t) * tick_env
            melody = 0.72 * math.sin(2.0 * math.pi * note_freq * t) * note_env + tick
        elif preset.timbre == "chimes":
            note_env = math.exp(-3.6 * pos_in_beat) * min(1.0, pos_in_beat / 0.03)
            melody = (
                0.65 * math.sin(2.0 * math.pi * note_freq * t)
                + 0.35 * math.sin(3.0 * math.pi * note_freq * t)
            ) * note_env
        else:
            note_env = math.exp(-4.6 * pos_in_beat) * min(1.0, pos_in_beat / 0.03)
            melody = (
                0.78 * math.sin(2.0 * math.pi * note_freq * t)
                + 0.22 * math.sin(4.0 * math.pi * note_freq * t)
            ) * note_env

        bass_env = 0.40 + 0.60 * math.exp(-2.8 * pos_in_beat)
        bass = 0.32 * bass_env * math.sin(2.0 * math.pi * bass_freq * t)
        mixed = 0.24 * (melody + bass)

        if i < fade_in_samples:
            mixed *= i / fade_in_samples
        if total_samples - i < fade_out_samples:
            mixed *= max(0.0, (total_samples - i) / fade_out_samples)

        samples.append(max(-32767, min(32767, int(mixed * 32767))))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())

    return output_path
