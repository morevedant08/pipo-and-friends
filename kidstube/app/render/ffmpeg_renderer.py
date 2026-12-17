"""FFmpeg 9:16 Shorts video assembler with motion effects, burned-in captions, and BGM mix."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.render.audio_metrics import (
    AudioValidationError,
    measure_media_audio_stats,
    measure_wav_stats,
    probe_audio_stream,
    resample_wav_to_mono_pcm16,
)
from app.render.bgm import generate_royalty_free_bgm
from app.render.captions import CaptionOverlay, render_caption_overlays
from app.schemas.pipeline import RenderResult, VisualAsset, VoiceSynthesisResult

logger = get_logger(__name__)


def _require_binary(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise RuntimeError(
            f"Required binary '{name}' was not found on PATH. Install FFmpeg to render Shorts."
        )
    return resolved


def _run_ffmpeg(cmd: list[str]) -> None:
    logger.debug("Running FFmpeg command: %s", shlex.join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (code {proc.returncode}): {shlex.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}"
        )


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Inspect rendered MP4 properties via ffprobe."""
    ffprobe_bin = _require_binary("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)  # type: ignore[no-any-return]


def _render_animated_scene_clip(
    ffmpeg_bin: str,
    image_path: Path,
    duration_sec: float,
    motion_effect: str,
    out_clip: Path,
    width: int,
    height: int,
    fps: int,
    preset: str = "veryfast",
    ffmpeg_threads: int = 0,
) -> None:
    """Animate a still 9:16 image using FFmpeg pan/zoom/bounce into a silent MP4 segment."""
    frames = max(int(round(duration_sec * fps)), 1)
    dur_str = f"{duration_sec:.3f}"

    if motion_effect == "pan_left":
        up_w, up_h = int(width * 1.12), int(height * 1.12)
        vf = (
            f"scale={up_w}:{up_h},"
            f"crop={width}:{height}:x='(iw-ow)*(1-min(t/{dur_str},1))':y='(ih-oh)/2',"
            f"fps={fps},format=yuv420p"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-t",
            dur_str,
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-an",
            *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads > 0 else []),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "18",
            str(out_clip),
        ]
    elif motion_effect == "pan_right":
        up_w, up_h = int(width * 1.12), int(height * 1.12)
        vf = (
            f"scale={up_w}:{up_h},"
            f"crop={width}:{height}:x='(iw-ow)*min(t/{dur_str},1)':y='(ih-oh)/2',"
            f"fps={fps},format=yuv420p"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-t",
            dur_str,
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-an",
            *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads > 0 else []),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "18",
            str(out_clip),
        ]
    elif motion_effect == "bounce":
        up_w, up_h = int(width * 1.08), int(height * 1.08)
        vf = (
            f"scale={up_w}:{up_h},"
            f"crop={width}:{height}:x='(iw-ow)/2':y='(ih-oh)/2 + 16*sin(t*4.5)',"
            f"fps={fps},format=yuv420p"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-t",
            dur_str,
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-an",
            *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads > 0 else []),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "18",
            str(out_clip),
        ]
    else:
        # Smooth Ken Burns zoom_in
        up_w, up_h = int(width * 1.5), int(height * 1.5)
        vf = (
            f"scale={up_w}:{up_h},"
            f"zoompan=z='1+0.07*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={width}x{height}:fps={fps},"
            f"format=yuv420p"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-t",
            dur_str,
            "-an",
            *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads > 0 else []),
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "18",
            str(out_clip),
        ]

    _run_ffmpeg(cmd)


def _apply_caption_overlays(
    ffmpeg_bin: str,
    input_video: Path,
    overlays: list[CaptionOverlay],
    output_video: Path,
    work_dir: Path,
    batch_size: int = 15,
    preset: str = "veryfast",
    ffmpeg_threads: int = 0,
) -> str:
    """Burn timed PNG caption overlays onto video in manageable FFmpeg filter batches."""
    if not overlays:
        shutil.copy2(input_video, output_video)
        return ""

    current_video = input_video
    last_cmd = ""
    total_batches = (len(overlays) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        batch = overlays[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        target_video = (
            output_video
            if batch_idx == total_batches - 1
            else (work_dir / f"captioned_batch_{batch_idx:02d}.mp4")
        )

        cmd: list[str] = [ffmpeg_bin, "-y", "-i", str(current_video)]
        for ov in batch:
            cmd.extend(["-i", ov.image_path])

        filter_steps: list[str] = []
        in_label = "[0:v]"
        for idx, ov in enumerate(batch, start=1):
            out_label = f"[v{idx}]"
            filter_steps.append(
                f"{in_label}[{idx}:v]overlay=0:0:enable='between(t,{ov.start_sec:.3f},{ov.end_sec:.3f})'{out_label}"
            )
            in_label = out_label

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_steps),
                "-map",
                in_label,
                "-an",
                *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads > 0 else []),
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(target_video),
            ]
        )
        _run_ffmpeg(cmd)
        last_cmd = shlex.join(cmd)
        current_video = target_video

    return last_cmd


def render_short_video(
    title_asset: VisualAsset,
    scene_assets: list[VisualAsset],
    voice: VoiceSynthesisResult,
    config: ConfigBundle,
    output_dir: Path,
) -> tuple[RenderResult, list[CaptionOverlay]]:
    """Assemble vertical 9:16 MP4 with animated scenes, burned-in captions, and BGM."""
    ffmpeg_bin = _require_binary("ffmpeg")
    render_cfg = config.settings.render

    work_dir = output_dir / "render_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Map scene_number -> VisualAsset (0 = title/hook card, 1..N = scenes)
    asset_map: dict[int, VisualAsset] = {0: title_asset}
    for asset in scene_assets:
        asset_map[asset.scene_number] = asset

    # Build clip sequence aligned with voice scene_timings
    clip_paths: list[Path] = []
    rendered_video_sec = 0.0
    test_limit = render_cfg.test_max_duration_sec
    max_seg_cap = (
        max(test_limit / min(max(len(voice.scene_timings), 1), 3), 0.5)
        if test_limit is not None
        else None
    )
    for idx, timing in enumerate(voice.scene_timings):
        raw_seg_dur = max(timing.end_sec - timing.start_sec, 0.5)
        if test_limit is not None and max_seg_cap is not None:
            remaining = test_limit - rendered_video_sec
            if remaining < 0.5 and clip_paths:
                break
            seg_dur = round(min(raw_seg_dur, max_seg_cap, max(remaining, 0.5)), 3)
        else:
            seg_dur = raw_seg_dur

        asset = asset_map.get(timing.scene_number, title_asset)
        clip_path = work_dir / f"clip_{idx:02d}_scene_{timing.scene_number:02d}.mp4"
        _render_animated_scene_clip(
            ffmpeg_bin=ffmpeg_bin,
            image_path=Path(asset.image_path),
            duration_sec=seg_dur,
            motion_effect=asset.motion_effect,
            out_clip=clip_path,
            width=render_cfg.width,
            height=render_cfg.height,
            fps=render_cfg.fps,
            preset=render_cfg.preset,
            ffmpeg_threads=render_cfg.ffmpeg_threads,
        )
        clip_paths.append(clip_path)
        rendered_video_sec += seg_dur

    # Append a short cheerful outro card if within max_duration_sec
    if test_limit is not None:
        outro_dur = 0.0
        effective_video_sec = rendered_video_sec
    else:
        remaining_budget = float(render_cfg.max_duration_sec) - voice.duration_sec
        outro_dur = min(render_cfg.outro_card_sec, max(0.0, remaining_budget))
        effective_video_sec = voice.duration_sec + outro_dur
    if outro_dur >= 0.8:
        outro_clip = work_dir / "clip_99_outro.mp4"
        _render_animated_scene_clip(
            ffmpeg_bin=ffmpeg_bin,
            image_path=Path(title_asset.image_path),
            duration_sec=outro_dur,
            motion_effect="zoom_in",
            out_clip=outro_clip,
            width=render_cfg.width,
            height=render_cfg.height,
            fps=render_cfg.fps,
        )
        clip_paths.append(outro_clip)
    else:
        outro_dur = 0.0

    total_duration = round(
        min(float(render_cfg.max_duration_sec), effective_video_sec),
        3,
    )

    # Concatenate animated silent clips using relative names in concat_clips.txt
    # so spaces or apostrophes in parent directories never break FFmpeg's parser.
    concat_file = work_dir / "concat_clips.txt"
    concat_lines = [f"file '{p.name}'" for p in clip_paths]
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    base_silent_mp4 = work_dir / "base_silent.mp4"
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(base_silent_mp4),
        ]
    )

    # Render and burn in synced caption overlays
    overlays = render_caption_overlays(
        word_timings=voice.word_timings,
        bible=config.character_bible,
        output_dir=output_dir,
        width=render_cfg.width,
        height=render_cfg.height,
        max_words_per_chunk=render_cfg.caption_max_words_per_chunk,
    )
    active_overlays = (
        [
            CaptionOverlay(
                text=ov.text,
                speaker_name=ov.speaker_name,
                accent_color=ov.accent_color,
                start_sec=ov.start_sec,
                end_sec=round(min(ov.end_sec, total_duration), 3),
                image_path=ov.image_path,
            )
            for ov in overlays
            if ov.start_sec < total_duration
        ]
        if test_limit is not None
        else overlays
    )
    captioned_mp4 = work_dir / "captioned_silent.mp4"
    _apply_caption_overlays(
        ffmpeg_bin=ffmpeg_bin,
        input_video=base_silent_mp4,
        overlays=active_overlays,
        output_video=captioned_mp4,
        work_dir=work_dir,
        preset=render_cfg.preset,
        ffmpeg_threads=render_cfg.ffmpeg_threads,
    )

    # Generate royalty-free procedural BGM, normalize voice & BGM at 24 kHz mono,
    # enforce [silent_voice] & [voice_inaudible] guards, and mix with normalize=0.
    target_sr = max(int(render_cfg.target_audio_sample_rate), 8000)
    dur_str = f"{total_duration:.3f}"
    audio_debug_dir = output_dir / "audio_debug"
    audio_debug_dir.mkdir(parents=True, exist_ok=True)
    debug_voice_wav = audio_debug_dir / "voice.wav"
    debug_bgm_wav = audio_debug_dir / "bgm.wav"
    audio_report_path = audio_debug_dir / "audio_report.json"

    voice_src = Path(voice.combined_audio_path)
    voice_input_stats = measure_wav_stats(voice_src, max_duration_sec=total_duration)
    raw_speech_rms_db = (
        voice_input_stats.active_rms_db
        if voice_input_stats.active_rms_db is not None
        else voice_input_stats.rms_db
    )
    if voice_input_stats.peak < 0.02 or raw_speech_rms_db < -50.5:
        raise AudioValidationError(
            "silent_voice",
            f"Input voice track is silent (peak={voice_input_stats.peak:.4f}, "
            f"speech_rms_db={raw_speech_rms_db:.2f} dBFS).",
        )

    # Normalize speech gently toward -18.0 dBFS active RMS (preserving -0.7 dBFS peak headroom)
    # so final MP4 mean volume lands cleanly within [-30, -14] dB without clipping.
    max_safe_voice_gain_db = -0.7 - voice_input_stats.peak_db
    voice_gain_db = round(
        min(max_safe_voice_gain_db, max(-6.0, -18.0 - raw_speech_rms_db)),
        3,
    )
    resample_wav_to_mono_pcm16(
        voice_src,
        debug_voice_wav,
        target_sample_rate=target_sr,
        duration_sec=total_duration,
        gain_db=voice_gain_db,
        ffmpeg_bin=ffmpeg_bin,
    )
    debug_voice_stats = measure_wav_stats(debug_voice_wav)
    speech_rms_db = (
        debug_voice_stats.active_rms_db
        if debug_voice_stats.active_rms_db is not None
        else debug_voice_stats.rms_db
    )
    if debug_voice_stats.peak < 0.02 or speech_rms_db < -50.5:
        raise AudioValidationError(
            "silent_voice",
            f"Prepared voice track is silent (peak={debug_voice_stats.peak:.4f}, "
            f"speech_rms_db={speech_rms_db:.2f} dBFS).",
        )

    bgm_path = output_dir / "audio" / "bgm.wav"
    generate_royalty_free_bgm(bgm_path, duration_sec=total_duration, sample_rate=target_sr)
    raw_bgm_stats = measure_wav_stats(bgm_path)

    if render_cfg.bgm_target_below_voice_db is not None:
        desired_bgm_rms_db = speech_rms_db - float(render_cfg.bgm_target_below_voice_db)
        bgm_gain_db = round(max(-60.0, min(12.0, desired_bgm_rms_db - raw_bgm_stats.rms_db)), 3)
    else:
        bgm_gain_db = round(float(render_cfg.bgm_volume_db), 3)

    if render_cfg.enable_bgm_ducking:
        bgm_prep_filter = (
            f"[0:a]aresample={target_sr}:async=1,volume={bgm_gain_db:.3f}dB,"
            f"atrim=duration={dur_str}[bscaled];"
            f"[1:a]aresample={target_sr}:async=1,atrim=duration={dur_str}[vsc];"
            f"[bscaled][vsc]sidechaincompress=threshold=-30dB:ratio=3:attack=20:release=250,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[bout]"
        )
    else:
        bgm_prep_filter = (
            f"[0:a]aresample={target_sr}:async=1,volume={bgm_gain_db:.3f}dB,"
            f"atrim=duration={dur_str},"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[bout]"
        )
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(bgm_path),
            "-i",
            str(debug_voice_wav),
            "-filter_complex",
            bgm_prep_filter,
            "-map",
            "[bout]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            "-t",
            dur_str,
            str(debug_bgm_wav),
        ]
    )

    prepared_bgm_stats = measure_wav_stats(debug_bgm_wav)
    voice_over_bgm_db = round(speech_rms_db - prepared_bgm_stats.rms_db, 3)
    if voice_over_bgm_db < float(render_cfg.min_voice_over_bgm_db):
        raise AudioValidationError(
            "voice_inaudible",
            f"Speech RMS ({speech_rms_db:.2f} dBFS) is only {voice_over_bgm_db:.2f} dB "
            f"above BGM ({prepared_bgm_stats.rms_db:.2f} dBFS); "
            f"minimum required is {render_cfg.min_voice_over_bgm_db:.1f} dB.",
        )

    final_video_path = output_dir / "short.mp4"
    thumbnail_path = output_dir / "thumbnail.png"
    shutil.copy2(title_asset.image_path, thumbnail_path)

    audio_filter = (
        f"[1:a]aresample={target_sr}:async=1,"
        f"aformat=sample_rates={target_sr}:channel_layouts=mono[voice];"
        f"[2:a]aresample={target_sr}:async=1,"
        f"aformat=sample_rates={target_sr}:channel_layouts=mono[bgm];"
        f"[voice][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
    )
    final_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(captioned_mp4),
        "-i",
        str(debug_voice_wav),
        "-i",
        str(debug_bgm_wav),
        "-filter_complex",
        audio_filter,
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-t",
        dur_str,
        *(["-threads", str(render_cfg.ffmpeg_threads)] if render_cfg.ffmpeg_threads > 0 else []),
        "-c:v",
        render_cfg.video_codec,
        "-preset",
        render_cfg.preset,
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(render_cfg.crf),
        "-c:a",
        render_cfg.audio_codec,
        "-ar",
        str(target_sr),
        "-ac",
        "1",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(final_video_path),
    ]
    _run_ffmpeg(final_cmd)

    # Verify final MP4 properties & write audio_report.json
    meta = probe_video_metadata(final_video_path)
    audio_stream = probe_audio_stream(final_video_path)
    final_audio_stats = measure_media_audio_stats(final_video_path, ffmpeg_bin=ffmpeg_bin)
    probed_duration = float(meta["format"]["duration"])
    streams = meta.get("streams", [])
    video_streams = [
        s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"
    ]
    probed_w = int(video_streams[0]["width"]) if video_streams else render_cfg.width
    probed_h = int(video_streams[0]["height"]) if video_streams else render_cfg.height

    report_payload = {
        "voice_provider": voice.provider_name,
        "sample_rates": {
            "voice_input_hz": voice_input_stats.sample_rate,
            "bgm_raw_hz": raw_bgm_stats.sample_rate,
            "debug_wav_hz": target_sr,
            "final_mp4_audio_hz": int(audio_stream.get("sample_rate", target_sr))
            if audio_stream
            else target_sr,
        },
        "line_metrics": [m.model_dump() for m in voice.line_metrics],
        "voice_stats": {
            "duration_sec": debug_voice_stats.duration_sec,
            "voice_gain_db": voice_gain_db,
            "peak": debug_voice_stats.peak,
            "rms": debug_voice_stats.rms,
            "peak_db": debug_voice_stats.peak_db,
            "rms_db": debug_voice_stats.rms_db,
            "active_rms_db": speech_rms_db,
        },
        "bgm_stats": {
            "raw_rms_db": raw_bgm_stats.rms_db,
            "mix_gain_db": bgm_gain_db,
            "ducking_enabled": bool(render_cfg.enable_bgm_ducking),
            "mixed_rms_db": prepared_bgm_stats.rms_db,
            "mixed_peak_db": prepared_bgm_stats.peak_db,
        },
        "mix": {
            "amix_normalize": False,
            "target_below_voice_db": render_cfg.bgm_target_below_voice_db,
            "min_required_diff_db": render_cfg.min_voice_over_bgm_db,
            "voice_over_bgm_db": voice_over_bgm_db,
            "passed": True,
        },
        "final_mp4_audio": {
            "stream": audio_stream,
            "stats": final_audio_stats,
        },
    }
    audio_report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    logger.info(
        "Rendered 9:16 MP4 (%dx%d, %.2fs, speech=%.1fdB, bgm=%.1fdB, +%.1fdB delta, "
        "final_rms=%s dB) -> %s",
        probed_w,
        probed_h,
        probed_duration,
        speech_rms_db,
        prepared_bgm_stats.rms_db,
        voice_over_bgm_db,
        final_audio_stats.get("rms_db", "n/a"),
        final_video_path,
    )
    result = RenderResult(
        video_path=str(final_video_path),
        thumbnail_path=str(thumbnail_path),
        bgm_audio_path=str(debug_bgm_wav),
        duration_sec=round(probed_duration, 3),
        width=probed_w,
        height=probed_h,
        fps=render_cfg.fps,
        captions_count=len(overlays),
        ffmpeg_command=shlex.join(final_cmd),
        audio_debug_dir=str(audio_debug_dir),
        audio_report_path=str(audio_report_path),
    )
    return result, overlays
