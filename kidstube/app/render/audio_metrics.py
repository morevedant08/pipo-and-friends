"""Audio measurement utilities and mandatory silent_voice / voice_inaudible guards."""

from __future__ import annotations

import array
import json
import math
import re
import shutil
import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_VOLUMEDETECT_MEAN_RE = re.compile(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?|-inf)\s*dB")
_VOLUMEDETECT_MAX_RE = re.compile(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?|-inf)\s*dB")
_ASTATS_RMS_RE = re.compile(r"RMS level dB:\s*(-?[0-9]+(?:\.[0-9]+)?|-inf)")
_ASTATS_PEAK_RE = re.compile(r"Peak level dB:\s*(-?[0-9]+(?:\.[0-9]+)?|-inf)")


class AudioValidationError(RuntimeError):
    """Raised when synthesized voice or mixed video audio fails mandatory quality guards."""

    def __init__(
        self,
        category: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.category = category
        self.details = details or {}
        prefixed = message if message.startswith(f"[{category}]") else f"[{category}] {message}"
        super().__init__(prefixed)


class AudioStats(BaseModel):
    """Amplitude, RMS, and duration statistics for 16-bit PCM audio."""

    sample_rate: int
    channels: int
    sample_width: int
    num_samples: int
    duration_sec: float
    peak: float
    rms: float
    peak_db: float
    rms_db: float
    active_rms_db: float | None = None


def amplitude_to_db(value: float, floor_db: float = -120.0) -> float:
    """Convert normalized linear amplitude (0..1) into dBFS."""
    if value <= 0.0:
        return floor_db
    return round(max(floor_db, 20.0 * math.log10(value)), 3)


def _parse_db(raw: str, floor_db: float = -120.0) -> float:
    if raw == "-inf":
        return floor_db
    return round(float(raw), 3)


def compute_pcm16_stats(
    samples: Sequence[int],
    sample_rate: int,
    *,
    channels: int = 1,
    active_frame_threshold: float = 0.002,
) -> AudioStats:
    """Compute peak, RMS, dBFS, and active-speech RMS from int16 PCM samples."""
    total = len(samples)
    effective_rate = max(sample_rate, 1)
    effective_ch = max(channels, 1)
    duration_sec = round(total / float(effective_rate * effective_ch), 4)
    if total == 0:
        return AudioStats(
            sample_rate=effective_rate,
            channels=effective_ch,
            sample_width=2,
            num_samples=0,
            duration_sec=0.0,
            peak=0.0,
            rms=0.0,
            peak_db=-120.0,
            rms_db=-120.0,
            active_rms_db=-120.0,
        )

    peak_int = 0
    sum_sq = 0.0
    frame_size = max(int(effective_rate * effective_ch * 0.02), 1)
    active_sq_sum = 0.0
    active_count = 0
    cur_sq = 0.0
    cur_n = 0

    for sample in samples:
        abs_s = abs(int(sample))
        if abs_s > peak_int:
            peak_int = abs_s
        norm = sample / 32767.0
        sq = norm * norm
        sum_sq += sq
        cur_sq += sq
        cur_n += 1
        if cur_n >= frame_size:
            frame_rms = math.sqrt(cur_sq / cur_n)
            if frame_rms >= active_frame_threshold:
                active_sq_sum += cur_sq
                active_count += cur_n
            cur_sq = 0.0
            cur_n = 0

    if cur_n > 0:
        frame_rms = math.sqrt(cur_sq / cur_n)
        if frame_rms >= active_frame_threshold:
            active_sq_sum += cur_sq
            active_count += cur_n

    peak = round(min(1.0, peak_int / 32767.0), 6)
    rms = round(math.sqrt(sum_sq / total), 6)
    active_rms = math.sqrt(active_sq_sum / active_count) if active_count > 0 else rms

    return AudioStats(
        sample_rate=effective_rate,
        channels=effective_ch,
        sample_width=2,
        num_samples=total,
        duration_sec=duration_sec,
        peak=peak,
        rms=rms,
        peak_db=amplitude_to_db(peak),
        rms_db=amplitude_to_db(rms),
        active_rms_db=amplitude_to_db(active_rms),
    )


def measure_wav_stats(
    wav_path: Path,
    *,
    max_duration_sec: float | None = None,
    active_frame_threshold: float = 0.002,
) -> AudioStats:
    """Read a PCM WAV file and compute peak/RMS/duration statistics."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()
        if sample_width != 2:
            raise ValueError(
                f"Expected 16-bit PCM WAV at '{wav_path}', got sample_width={sample_width}"
            )
        if max_duration_sec is not None and max_duration_sec > 0.0:
            nframes = min(nframes, max(1, int(round(max_duration_sec * sample_rate))))
        raw = wf.readframes(nframes)

    arr = array.array("h")
    arr.frombytes(raw)
    if arr and sys_byteorder_is_big():
        arr.byteswap()
    return compute_pcm16_stats(
        arr,
        sample_rate,
        channels=channels,
        active_frame_threshold=active_frame_threshold,
    )


def sys_byteorder_is_big() -> bool:
    import sys

    return sys.byteorder == "big"


def find_first_active_speech_sec(
    wav_path: Path,
    *,
    peak_threshold: float = 0.015,
    window_sec: float = 0.02,
    scan_limit_sec: float = 5.0,
) -> float | None:
    """Return timestamp (seconds) of the first active speech window in a 16-bit PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = max(wf.getnchannels(), 1)
        sample_width = wf.getsampwidth()
        sr = max(wf.getframerate(), 1)
        if sample_width != 2:
            return None
        max_frames = min(wf.getnframes(), int(round(scan_limit_sec * sr)))
        raw = wf.readframes(max_frames)
    if not raw:
        return None
    arr = array.array("h")
    arr.frombytes(raw)
    if arr and sys_byteorder_is_big():
        arr.byteswap()
    step = max(1, int(round(sr * window_sec))) * channels
    for start_idx in range(0, len(arr), step):
        seg = arr[start_idx : start_idx + step]
        if seg and (max(abs(s) for s in seg) / 32767.0) >= peak_threshold:
            return round((start_idx // channels) / float(sr), 3)
    return None


def resample_wav_to_mono_pcm16(
    src_path: Path,
    dst_path: Path,
    *,
    target_sample_rate: int = 24000,
    duration_sec: float | None = None,
    gain_db: float = 0.0,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Normalize any WAV into 16-bit mono PCM at `target_sample_rate` (default 24 kHz)."""
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path:
        raise RuntimeError("Required binary 'ffmpeg' was not found on PATH.")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    filters = [f"aresample={target_sample_rate}:async=1"]
    if abs(gain_db) >= 0.05:
        filters.append(f"volume={gain_db:.3f}dB")
    if duration_sec is not None:
        dur_str = f"{max(duration_sec, 0.05):.3f}"
        filters.append(f"apad=whole_dur={dur_str}")
        filters.append(f"atrim=duration={dur_str}")
    filters.append(f"aformat=sample_rates={target_sample_rate}:channel_layouts=mono")

    cmd = [
        bin_path,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-af",
        ",".join(filters),
        "-c:a",
        "pcm_s16le",
        "-ar",
        str(target_sample_rate),
        "-ac",
        "1",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg WAV normalization failed for '{src_path}':\n{proc.stderr}"
        )
    return dst_path


def measure_media_audio_stats(
    media_path: Path,
    *,
    ffmpeg_bin: str | None = None,
) -> dict[str, float]:
    """Measure rendered MP4/WAV loudness using FFmpeg `volumedetect` and `astats`."""
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path:
        raise RuntimeError("Required binary 'ffmpeg' was not found on PATH.")
    cmd = [
        bin_path,
        "-nostats",
        "-i",
        str(media_path),
        "-vn",
        "-af",
        "volumedetect,astats=metadata=0:measure_perchannel=0",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg audio inspection failed for '{media_path}':\n{proc.stderr}"
        )
    output = (proc.stderr or "") + "\n" + (proc.stdout or "")
    mean_match = _VOLUMEDETECT_MEAN_RE.search(output)
    max_match = _VOLUMEDETECT_MAX_RE.search(output)
    rms_matches = _ASTATS_RMS_RE.findall(output)
    peak_matches = _ASTATS_PEAK_RE.findall(output)

    metrics: dict[str, float] = {}
    if mean_match:
        metrics["mean_volume_db"] = _parse_db(mean_match.group(1))
    if max_match:
        metrics["max_volume_db"] = _parse_db(max_match.group(1))
    if rms_matches:
        metrics["rms_db"] = _parse_db(rms_matches[-1])
    if peak_matches:
        metrics["peak_db"] = _parse_db(peak_matches[-1])
    return metrics


def probe_audio_stream(
    media_path: Path,
    *,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Return codec/sample_rate/channels/duration metadata for the first audio stream."""
    bin_path = ffprobe_bin or shutil.which("ffprobe")
    if not bin_path:
        raise RuntimeError("Required binary 'ffprobe' was not found on PATH.")
    cmd = [
        bin_path,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration",
        "-of",
        "json",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    return dict(streams[0]) if streams else {}
