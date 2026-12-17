"""Procedural royalty-free playful background music generator."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 24000
# Cheerful C-major pentatonic marimba/xylophone loop (frequencies in Hz)
_MELODY_NOTES = [
    523.25,  # C5
    659.25,  # E5
    783.99,  # G5
    880.00,  # A5
    783.99,  # G5
    659.25,  # E5
    587.33,  # D5
    659.25,  # E5
]
_BASS_NOTES = [261.63, 261.63, 349.23, 392.00]  # C4, C4, F4, G4


def generate_royalty_free_bgm(
    output_path: Path,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Synthesize a gentle, 100% original kids' marimba-style background music WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    effective_sr = max(int(sample_rate), 8000)
    total_samples = max(int(effective_sr * duration_sec), 1)
    beat_sec = 0.42
    beat_samples = int(effective_sr * beat_sec)
    samples: list[int] = []

    for i in range(total_samples):
        beat_idx = i // beat_samples
        pos_in_beat = (i % beat_samples) / beat_samples
        t = i / effective_sr

        melody_freq = _MELODY_NOTES[beat_idx % len(_MELODY_NOTES)]
        bass_freq = _BASS_NOTES[(beat_idx // 2) % len(_BASS_NOTES)]

        # Plucky xylophone envelope (fast attack, smooth exponential decay)
        pluck_env = min(1.0, pos_in_beat * 18.0) * math.exp(-4.2 * pos_in_beat)
        pad_env = 0.5 + 0.5 * math.sin(math.pi * pos_in_beat)

        melody_wave = 0.70 * math.sin(2.0 * math.pi * melody_freq * t) + 0.18 * math.sin(
            4.0 * math.pi * melody_freq * t
        )
        bass_wave = 0.55 * math.sin(2.0 * math.pi * bass_freq * t)

        # Gentle fade-in and fade-out at track edges
        edge_env = 1.0
        fade_samples = int(effective_sr * 0.8)
        if i < fade_samples:
            edge_env = i / max(fade_samples, 1)
        elif i > total_samples - fade_samples:
            edge_env = (total_samples - i) / max(fade_samples, 1)

        amplitude = 7500.0 * edge_env
        val = amplitude * (0.65 * pluck_env * melody_wave + 0.35 * pad_env * bass_wave)
        samples.append(int(max(-32767, min(32767, val))))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(effective_sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    logger.info(
        "Generated procedural royalty-free BGM (%.2fs @ %d Hz) -> %s",
        duration_sec,
        effective_sr,
        output_path,
    )
    return output_path
