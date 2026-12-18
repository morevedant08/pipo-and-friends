"""Procedural kids-safe sound effects (pop, whoosh, giggle_chime, boing) rendered in PCM16."""

from __future__ import annotations

import array
import math
import random
import wave
from pathlib import Path
from typing import Any

from app.schemas.pipeline import ScriptDraft, VoiceSynthesisResult

SFX_CATALOG: tuple[str, ...] = ("pop", "whoosh", "giggle_chime", "boing")


def _clamp16(val: float) -> int:
    return max(-32767, min(32767, int(round(val))))


def synthesize_sfx_samples(kind: str, sample_rate: int = 24000) -> list[int]:
    """Generate clean normalized float->PCM16 mono waveform for one kid-friendly SFX."""
    rng = random.Random(42)
    out: list[int] = []
    if kind == "pop":
        dur = 0.11
        n = int(dur * sample_rate)
        phase = 0.0
        for i in range(n):
            t = i / sample_rate
            freq = 190.0 + 430.0 * (i / max(n - 1, 1))
            phase += 2.0 * math.pi * freq / sample_rate
            env = math.sin(math.pi * min(1.0, t / dur)) ** 1.3
            out.append(_clamp16(0.55 * env * math.sin(phase) * 32767.0))
        return out

    if kind == "whoosh":
        dur = 0.18
        n = int(dur * sample_rate)
        lp = 0.0
        phase = 0.0
        for i in range(n):
            u = i / max(n - 1, 1)
            env = math.sin(math.pi * u) ** 1.5
            noise = rng.uniform(-1.0, 1.0)
            lp = 0.72 * lp + 0.28 * noise
            phase += 2.0 * math.pi * (140.0 + 180.0 * u) / sample_rate
            tone = 0.25 * math.sin(phase) + 0.75 * lp
            out.append(_clamp16(0.42 * env * tone * 32767.0))
        return out

    if kind == "giggle_chime":
        notes = (659.25, 783.99, 1046.5)  # E5 - G5 - C6 ascending friendly chime
        step_dur = 0.09
        n_step = int(step_dur * sample_rate)
        for freq in notes:
            for i in range(n_step):
                u = i / max(n_step - 1, 1)
                env = math.exp(-5.0 * u) * min(1.0, u / 0.08)
                sig = math.sin(2.0 * math.pi * freq * (i / sample_rate))
                sig += 0.3 * math.sin(4.0 * math.pi * freq * (i / sample_rate))
                out.append(_clamp16(0.48 * env * sig * 32767.0))
        return out

    # boing
    dur = 0.20
    n = int(dur * sample_rate)
    phase = 0.0
    for i in range(n):
        u = i / max(n - 1, 1)
        freq = 220.0 + 210.0 * math.sin(math.pi * min(1.0, u * 1.4)) * (1.0 - 0.35 * u)
        phase += 2.0 * math.pi * freq / sample_rate
        env = math.exp(-3.2 * u) * min(1.0, u / 0.06)
        out.append(_clamp16(0.50 * env * math.sin(phase) * 32767.0))
    return out


def plan_sfx_cues(script: ScriptDraft, voice: VoiceSynthesisResult) -> list[dict[str, Any]]:
    """Select 2-4 sparse, story-aligned SFX timestamps at gaps or funny/action beats."""
    cues: list[dict[str, Any]] = []
    timings = list(voice.scene_timings)
    if not timings:
        return cues

    scene_map = {s.scene_number: s for s in script.scenes}
    # 1. Opening bright pop right at hook end / Scene 1 entry
    if len(timings) >= 2:
        t1 = max(0.05, float(timings[1].start_sec) - 0.14)
        cues.append(
            {
                "kind": "pop",
                "time_sec": round(t1, 3),
                "scene_number": timings[1].scene_number,
            }
        )

    # 2. Gentle whoosh mid-story at a scene transition (~40% through)
    if len(timings) >= 5:
        mid_idx = len(timings) // 2
        t_mid = max(0.2, float(timings[mid_idx].start_sec) - 0.16)
        cues.append(
            {
                "kind": "whoosh",
                "time_sec": round(t_mid, 3),
                "scene_number": timings[mid_idx].scene_number,
            }
        )

    # 3. Boing or sparkle on the first funny/naughty/surprised scene transition after Scene 1
    for t_seg in timings[2:-1]:
        sc = scene_map.get(t_seg.scene_number)
        if sc and sc.emotion in {"naughty_grin", "surprised"}:
            t_b = max(0.2, float(t_seg.start_sec) - 0.14)
            if all(abs(t_b - c["time_sec"]) >= 3.0 for c in cues):
                cues.append(
                    {
                        "kind": "boing",
                        "time_sec": round(t_b, 3),
                        "scene_number": sc.scene_number,
                    }
                )
                break

    # 4. Giggle-like chime right as the resolution / say-along finale enters
    if len(timings) >= 3:
        last_t = max(0.5, float(timings[-1].start_sec) - 0.18)
        if all(abs(last_t - c["time_sec"]) >= 3.0 for c in cues):
            cues.append(
                {
                    "kind": "giggle_chime",
                    "time_sec": round(last_t, 3),
                    "scene_number": timings[-1].scene_number,
                }
            )

    return cues[:4]


def build_sfx_track(
    output_path: Path,
    duration_sec: float,
    cues: list[dict[str, Any]],
    *,
    sample_rate: int = 24000,
    gain_db: float = -15.0,
) -> tuple[Path, list[dict[str, Any]]]:
    """Render sparse SFX cues onto a silent PCM16 mono track matching `duration_sec`."""
    total_samples = max(int(round(duration_sec * sample_rate)), 1)
    buf = [0] * total_samples
    lin_gain = 10.0 ** (gain_db / 20.0)
    applied: list[dict[str, Any]] = []

    for cue in cues:
        kind = str(cue.get("kind", "pop"))
        start_sample = max(0, int(round(float(cue.get("time_sec", 0.0)) * sample_rate)))
        sfx_pcm = synthesize_sfx_samples(kind, sample_rate=sample_rate)
        if start_sample >= total_samples:
            continue
        end_sample = min(total_samples, start_sample + len(sfx_pcm))
        for i, idx in enumerate(range(start_sample, end_sample)):
            mixed = buf[idx] + int(round(sfx_pcm[i] * lin_gain))
            buf[idx] = max(-32767, min(32767, mixed))
        applied.append(dict(cue))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", buf)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return output_path, applied
