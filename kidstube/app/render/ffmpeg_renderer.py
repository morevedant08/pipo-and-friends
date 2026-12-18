"""Single-pass 9:16 procedural animation renderer with safe captions, BGM ducking, and SFX."""

from __future__ import annotations

import array
import json
import math
import shlex
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.mock_image import OUTLINE, load_storybook_font
from app.render.audio_metrics import (
    AudioValidationError,
    measure_media_audio_stats,
    measure_wav_stats,
    probe_audio_stream,
    resample_wav_to_mono_pcm16,
)
from app.render.bgm import generate_royalty_free_bgm, resolve_music_style
from app.render.captions import CaptionOverlay, render_caption_overlays
from app.render.composer import _fit_background, _fit_character_sprite
from app.render.props import (
    DEFAULT_FLOOR_Y_RATIO,
    apply_ground_stage_cushion,
    build_reaction_badge,
    draw_contact_shadow,
    render_story_prop_sprite,
)
from app.render.sfx import build_sfx_track, plan_sfx_cues
from app.schemas.pipeline import (
    RenderResult,
    ScriptDraft,
    VisualAsset,
    VoiceSynthesisResult,
)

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


def _extract_frame_envelopes(wav_path: Path, fps: int, total_frames: int) -> list[float]:
    """Compute smoothed per-frame normalized speech RMS energy [0..1] from mono PCM16 WAV."""
    if total_frames <= 0 or not wav_path.exists():
        return [0.0] * max(total_frames, 0)
    with wave.open(str(wav_path), "rb") as wf:
        sr = max(wf.getframerate(), 1)
        nchannels = max(wf.getnchannels(), 1)
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2 or not raw:
        return [0.0] * total_frames

    pcm = array.array("h")
    pcm.frombytes(raw)
    total_samples = len(pcm) // nchannels
    samples_per_frame = max(1, int(round(sr / float(max(fps, 1)))))

    raw_rms: list[float] = []
    for f_idx in range(total_frames):
        s0 = f_idx * samples_per_frame * nchannels
        s1 = min(len(pcm), s0 + samples_per_frame * nchannels)
        if s0 >= total_samples * nchannels or s1 <= s0:
            raw_rms.append(0.0)
            continue
        acc = 0.0
        step = nchannels
        count = 0
        for i in range(s0, s1, step):
            v = pcm[i] / 32767.0
            acc += v * v
            count += 1
        raw_rms.append(math.sqrt(acc / max(count, 1)))

    # Normalize to P90/max active energy and apply smooth attack/decay
    non_zero = sorted(v for v in raw_rms if v > 0.004)
    ref = non_zero[min(len(non_zero) - 1, int(len(non_zero) * 0.90))] if non_zero else 0.15
    ref = max(ref, 0.04)

    smoothed: list[float] = []
    prev = 0.0
    for r in raw_rms:
        norm = min(1.0, r / ref) if r > 0.004 else 0.0
        alpha = 0.50 if norm >= prev else 0.25
        prev = prev + alpha * (norm - prev)
        smoothed.append(round(prev, 4))
    return smoothed


def _fit_cover_overscan(
    bg: Image.Image, width: int, height: int, overscan: float = 1.12
) -> Image.Image:
    ow = max(width + 4, int(round(width * overscan)))
    oh = max(height + 4, int(round(height * overscan)))
    return _fit_background(bg, width=ow, height=oh)


def _crop_camera_frame(
    bg_buf: Image.Image,
    width: int,
    height: int,
    progress: float,
    motion_effect: str,
    t_sec: float,
) -> Image.Image:
    """Apply smooth per-frame camera pan/zoom/bounce over pre-fitted overscan background."""
    bw, bh = bg_buf.size
    margin_x = max(0, bw - width)
    margin_y = max(0, bh - height)
    p = max(0.0, min(1.0, progress))

    if motion_effect == "pan_left":
        x0 = int(round(margin_x * (1.0 - p)))
        y0 = margin_y // 2
        return bg_buf.crop((x0, y0, x0 + width, y0 + height))
    if motion_effect == "pan_right":
        x0 = int(round(margin_x * p))
        y0 = margin_y // 2
        return bg_buf.crop((x0, y0, x0 + width, y0 + height))
    if motion_effect == "bounce":
        x0 = margin_x // 2
        y_off = int(round(min(margin_y // 2, 10) * math.sin(t_sec * 4.2)))
        y0 = max(0, min(margin_y, margin_y // 2 + y_off))
        return bg_buf.crop((x0, y0, x0 + width, y0 + height))

    # zoom_in or zoom_out: interpolate crop window between full `bw x bh` and `width x height`
    zoom_frac = p if motion_effect == "zoom_in" else (1.0 - p)
    cw = max(width, int(round(bw - margin_x * zoom_frac)))
    ch = max(height, int(round(bh - margin_y * zoom_frac)))
    x0 = (bw - cw) // 2
    y0 = (bh - ch) // 2
    cropped = bg_buf.crop((x0, y0, x0 + cw, y0 + ch))
    if cropped.size != (width, height):
        return cropped.resize((width, height), Image.Resampling.BILINEAR)
    return cropped


def _make_badge_patch(
    channel_name: str,
    speaker_name: str,
    width: int,
    height: int,
    safe_left_frac: float,
    safe_right_frac: float,
) -> tuple[Image.Image, int, int] | None:
    if not speaker_name:
        return None
    scale = min(width / 1080.0, height / 1920.0)
    sx1 = max(8, int(round(width * safe_left_frac)))
    sx2 = min(width - 8, int(round(width * safe_right_frac)))
    bw = max(80, sx2 - sx1)
    by1 = max(6, int(round(height * 0.038)))
    bh = max(24, int(round(height * 0.050)))
    patch = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    font = load_storybook_font(max(11, int(round(34 * scale))))
    draw.rounded_rectangle(
        [(0, 0), (bw - 1, bh - 1)],
        radius=max(8, bh // 2),
        fill=(255, 255, 255, 232),
        outline=OUTLINE,
        width=max(2, int(round(4 * scale))),
    )
    draw.text(
        (bw // 2, bh // 2),
        f"{channel_name}  •  {speaker_name}",
        fill=OUTLINE,
        font=font,
        anchor="mm",
    )
    return patch, sx1, by1


def _build_render_timeline(
    *,
    title_asset: VisualAsset,
    scene_assets: list[VisualAsset],
    voice: VoiceSynthesisResult,
    title_card_sec: float,
    outro_dur: float,
    total_duration: float,
    test_limit: float | None,
) -> list[dict[str, Any]]:
    """Build contiguous `(start, end, asset, speaker_name, is_outro, is_speaking)` segments."""
    asset_map: dict[int, VisualAsset] = {a.scene_number: a for a in scene_assets}
    first_scene_asset = scene_assets[0] if scene_assets else title_asset
    segments: list[dict[str, Any]] = []

    raw_timings = list(voice.scene_timings)
    if test_limit is not None and raw_timings:
        # Compress proportional segments cleanly so tiny test renders test multi-scene transitions
        avail = max(total_duration - outro_dur, 1.0)
        sample_count = min(len(raw_timings), 3)
        per_dur = avail / float(sample_count)
        cursor = 0.0
        for idx in range(sample_count):
            t_seg = raw_timings[idx]
            target_asset = first_scene_asset if t_seg.scene_number == 0 else asset_map.get(
                t_seg.scene_number, first_scene_asset
            )
            seg_end = avail if idx == sample_count - 1 else round(cursor + per_dur, 3)
            segments.append(
                {
                    "start": round(cursor, 3),
                    "end": round(seg_end, 3),
                    "asset": target_asset,
                    "scene_number": t_seg.scene_number,
                    "speaker_id": t_seg.speaker_id,
                    "is_outro": False,
                    "is_speaking": True,
                }
            )
            cursor = seg_end
    else:
        speech_end = max(0.0, total_duration - outro_dur)
        t_intro = max(0.0, min(0.5, float(title_card_sec)))
        if t_intro >= 0.08:
            segments.append(
                {
                    "start": 0.0,
                    "end": round(t_intro, 3),
                    "asset": title_asset,
                    "scene_number": 0,
                    "speaker_id": "",
                    "is_outro": False,
                    "is_speaking": False,
                }
            )
        for idx, timing in enumerate(raw_timings):
            s0 = max(t_intro if idx == 0 else float(timing.start_sec), 0.0)
            s1 = (
                speech_end
                if idx == len(raw_timings) - 1
                else min(speech_end, float(raw_timings[idx + 1].start_sec))
            )
            if s1 <= s0:
                continue
            # Segment 0 speaks the hook directly inside Scene 1's immediate action frame!
            if timing.scene_number == 0:
                target_asset = first_scene_asset
            else:
                target_asset = asset_map.get(timing.scene_number, first_scene_asset)
            segments.append(
                {
                    "start": round(s0, 3),
                    "end": round(s1, 3),
                    "asset": target_asset,
                    "scene_number": timing.scene_number,
                    "speaker_id": timing.speaker_id,
                    "is_outro": False,
                    "is_speaking": True,
                }
            )

    if outro_dur >= 0.3:
        out_start = round(max(0.0, total_duration - outro_dur), 3)
        segments.append(
            {
                "start": out_start,
                "end": round(total_duration, 3),
                "asset": title_asset,
                "scene_number": 999,
                "speaker_id": "",
                "is_outro": True,
                "is_speaking": False,
            }
        )

    if not segments:
        segments.append(
            {
                "start": 0.0,
                "end": round(total_duration, 3),
                "asset": first_scene_asset,
                "scene_number": 1,
                "speaker_id": "",
                "is_outro": False,
                "is_speaking": True,
            }
        )
    return segments


def render_short_video(
    title_asset: VisualAsset,
    scene_assets: list[VisualAsset],
    voice: VoiceSynthesisResult,
    config: ConfigBundle,
    output_dir: Path,
    *,
    script: ScriptDraft | None = None,
    music_style: str | None = None,
    batch_index: int = 0,
) -> tuple[RenderResult, list[CaptionOverlay]]:
    """Render vertical 9:16 MP4 with procedural character animation, safe captions, BGM & SFX."""
    ffmpeg_bin = _require_binary("ffmpeg")
    render_cfg = config.settings.render
    width = int(render_cfg.width)
    height = int(render_cfg.height)
    fps = max(1, int(render_cfg.fps))

    work_dir = output_dir / "render_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    test_limit = render_cfg.test_max_duration_sec
    if test_limit is not None:
        outro_dur = 0.0
        total_duration = round(min(float(test_limit), max(float(voice.duration_sec), 1.0)), 3)
    else:
        remaining_budget = max(0.0, float(render_cfg.max_duration_sec) - float(voice.duration_sec))
        raw_outro = min(float(render_cfg.outro_card_sec), 1.0, remaining_budget)
        outro_dur = round(raw_outro, 3) if raw_outro >= 0.3 else 0.0
        total_duration = round(
            min(float(render_cfg.max_duration_sec), float(voice.duration_sec) + outro_dur), 3
        )

    # 1. Prepare audio FIRST: normalize voice, ducked styled BGM, sparse SFX + audio guards
    target_sr = max(int(render_cfg.target_audio_sample_rate), 8000)
    dur_str = f"{total_duration:.3f}"
    audio_debug_dir = output_dir / "audio_debug"
    audio_debug_dir.mkdir(parents=True, exist_ok=True)
    debug_voice_wav = audio_debug_dir / "voice.wav"
    debug_bgm_wav = audio_debug_dir / "bgm.wav"
    debug_sfx_wav = audio_debug_dir / "sfx.wav"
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

    resolved_music = resolve_music_style(
        music_style or render_cfg.bgm_style, batch_index=batch_index
    )
    bgm_path = output_dir / "audio" / "bgm.wav"
    generate_royalty_free_bgm(
        bgm_path,
        duration_sec=total_duration,
        sample_rate=target_sr,
        style=resolved_music,
        batch_index=batch_index,
    )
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
            f"[bscaled][vsc]sidechaincompress=threshold=-30dB:ratio=3.5:attack=20:release=250,"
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

    sfx_applied: list[dict[str, Any]] = []
    use_sfx = bool(render_cfg.sfx_enabled and script is not None)
    if use_sfx and script is not None:
        cues = [
            c
            for c in plan_sfx_cues(script, voice)
            if float(c.get("time_sec", 0.0)) < max(0.2, total_duration - 0.3)
        ]
        if cues:
            build_sfx_track(
                debug_sfx_wav,
                duration_sec=total_duration,
                cues=cues,
                sample_rate=target_sr,
                gain_db=float(render_cfg.sfx_volume_db),
            )
            sfx_applied = cues
        else:
            use_sfx = False

    # 2. Build safe-area word-by-word highlight captions & load compact patches into RAM
    overlays = render_caption_overlays(
        word_timings=voice.word_timings,
        bible=config.character_bible,
        output_dir=output_dir,
        width=width,
        height=height,
        max_words_per_chunk=render_cfg.caption_max_words_per_chunk,
        safe_left_frac=render_cfg.caption_safe_left_frac,
        safe_right_frac=render_cfg.caption_safe_right_frac,
        safe_top_frac=render_cfg.caption_safe_top_frac,
        safe_bottom_frac=render_cfg.caption_safe_bottom_frac,
        save_full_frames=False,
    )
    if test_limit is not None:
        overlays = [
            CaptionOverlay(
                text=ov.text,
                speaker_name=ov.speaker_name,
                accent_color=ov.accent_color,
                start_sec=ov.start_sec,
                end_sec=round(min(ov.end_sec, total_duration), 3),
                image_path=ov.image_path,
                words=ov.words,
                active_word_index=ov.active_word_index,
                bbox=ov.bbox,
            )
            for ov in overlays
            if ov.start_sec < total_duration
        ]

    caption_patches: list[tuple[float, float, Image.Image, int, int]] = []
    for ov in overlays:
        with Image.open(ov.image_path) as raw_patch:
            patch_img = raw_patch.convert("RGBA")
        caption_patches.append((ov.start_sec, ov.end_sec, patch_img, ov.bbox[0], ov.bbox[1]))

    # 3. Preload backgrounds, character sprites, dimmed listeners & stream procedural animation
    timeline = _build_render_timeline(
        title_asset=title_asset,
        scene_assets=scene_assets,
        voice=voice,
        title_card_sec=float(render_cfg.title_card_sec),
        outro_dur=outro_dur,
        total_duration=total_duration,
        test_limit=test_limit,
    )

    bg_cache: dict[str, Image.Image] = {}
    cushion_cache: dict[tuple[str, float], Image.Image] = {}
    speaker_sprite_cache: dict[tuple[str, bool, int, int], Image.Image] = {}
    listener_sprite_cache: dict[tuple[str, bool, int, int], Image.Image] = {}
    scaled_sprite_cache: dict[tuple[tuple[str, bool, int, int], int, int], Image.Image] = {}
    prop_sprite_cache: dict[tuple[str, int], Image.Image] = {}
    scaled_prop_cache: dict[tuple[str, int, int, int], Image.Image] = {}
    reaction_cache: dict[str, Image.Image] = {}
    badge_cache: dict[str, tuple[Image.Image, int, int] | None] = {}

    def get_bg(path_str: str) -> Image.Image:
        cached = bg_cache.get(path_str)
        if cached is not None:
            return cached
        with Image.open(path_str) as raw_bg:
            buf = _fit_cover_overscan(raw_bg, width=width, height=height, overscan=1.12)
        bg_cache[path_str] = buf
        return buf

    def get_stage_cushion(bg_id: str, floor_y: float) -> Image.Image | None:
        if bg_id not in {"night_sky", "festive_courtyard"}:
            return None
        key = (bg_id, round(floor_y, 3))
        cached = cushion_cache.get(key)
        if cached is None:
            blank = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            cached = apply_ground_stage_cushion(blank, bg_id, floor_y)
            cushion_cache[key] = cached
        return cached

    def get_prop_base(prop_id: str, size_px: int) -> Image.Image:
        key = (prop_id, size_px)
        cached = prop_sprite_cache.get(key)
        if cached is None:
            cached = render_story_prop_sprite(
                prop_id, size=size_px, assets_dir=config.assets_dir
            )
            prop_sprite_cache[key] = cached
        return cached

    def get_reaction_patch(kind: str) -> Image.Image:
        cached = reaction_cache.get(kind)
        if cached is None:
            cached = build_reaction_badge(kind, width)
            reaction_cache[kind] = cached
        return cached

    def get_speaker_base(path_str: str, flip: bool, max_w: int, max_h: int) -> Image.Image:
        key = (path_str, flip, max_w, max_h)
        cached = speaker_sprite_cache.get(key)
        if cached is not None:
            return cached
        with Image.open(path_str) as raw_sp:
            fitted = _fit_character_sprite(
                raw_sp, target_max_w=max_w, target_max_h=max_h, flip_horizontal=flip
            )
        speaker_sprite_cache[key] = fitted
        return fitted

    def get_listener_base(path_str: str, flip: bool, max_w: int, max_h: int) -> Image.Image:
        key = (path_str, flip, max_w, max_h)
        cached = listener_sprite_cache.get(key)
        if cached is not None:
            return cached
        with Image.open(path_str) as raw_sp:
            fitted = _fit_character_sprite(
                raw_sp, target_max_w=max_w, target_max_h=max_h, flip_horizontal=flip
            )
        dim_factor = max(0.30, min(1.0, float(render_cfg.listener_dim_factor)))
        rgb = fitted.convert("RGB")
        dimmed_rgb = ImageEnhance.Brightness(rgb).enhance(dim_factor)
        dimmed = dimmed_rgb.convert("RGBA")
        dimmed.putalpha(fitted.getchannel("A"))
        listener_sprite_cache[key] = dimmed
        return dimmed

    def get_scaled_speaker(
        base_key: tuple[str, bool, int, int], base_img: Image.Image, tw: int, th: int
    ) -> Image.Image:
        q_w = max(8, ((tw + 1) // 4) * 4)
        q_h = max(8, ((th + 1) // 4) * 4)
        ckey = (base_key, q_w, q_h)
        cached = scaled_sprite_cache.get(ckey)
        if cached is not None:
            return cached
        if abs(q_w - base_img.width) <= 2 and abs(q_h - base_img.height) <= 2:
            scaled_sprite_cache[ckey] = base_img
            return base_img
        if len(scaled_sprite_cache) > 400:
            scaled_sprite_cache.clear()
        resized = base_img.resize((q_w, q_h), Image.Resampling.BILINEAR)
        scaled_sprite_cache[ckey] = resized
        return resized

    total_frames = max(1, int(round(total_duration * fps)))
    frame_envs = _extract_frame_envelopes(debug_voice_wav, fps=fps, total_frames=total_frames)
    stage_floor_cap = int(round(height * 0.735))
    top_stage_floor = int(round(height * render_cfg.caption_safe_top_frac))
    trans_sec = max(0.0, float(render_cfg.scene_transition_sec))
    bob_amp = float(render_cfg.speaking_bob_px) * (height / 1920.0)
    squash_amp = float(render_cfg.speaking_squash_amp)
    sway_amp = float(render_cfg.speaking_sway_px) * (width / 1080.0)

    final_video_path = output_dir / "short.mp4"
    thumbnail_path = output_dir / "thumbnail.png"
    shutil.copy2(title_asset.image_path, thumbnail_path)

    if use_sfx:
        audio_filter = (
            f"[1:a]aresample={target_sr}:async=1,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[voice];"
            f"[2:a]aresample={target_sr}:async=1,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[bgm];"
            f"[3:a]aresample={target_sr}:async=1,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[sfx];"
            f"[voice][bgm][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        sfx_inputs = ["-i", str(debug_sfx_wav)]
    else:
        audio_filter = (
            f"[1:a]aresample={target_sr}:async=1,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[voice];"
            f"[2:a]aresample={target_sr}:async=1,"
            f"aformat=sample_rates={target_sr}:channel_layouts=mono[bgm];"
            f"[voice][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        sfx_inputs = []

    final_cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(debug_voice_wav),
        "-i",
        str(debug_bgm_wav),
        *sfx_inputs,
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

    stderr_log = work_dir / "ffmpeg_encode.log"
    with stderr_log.open("wb") as err_fh:
        proc = subprocess.Popen(
            final_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=err_fh,
        )
        assert proc.stdin is not None
        seg_ptr = 0
        cap_ptr = 0
        prev_seg_idx = -1
        crossfade_from: Image.Image | None = None
        last_base_frame: Image.Image | None = None
        prev_speaker_id: str | None = None

        try:
            for f_idx in range(total_frames):
                t = f_idx / float(fps)
                while seg_ptr + 1 < len(timeline) and t >= float(timeline[seg_ptr]["end"]):
                    seg_ptr += 1
                seg = timeline[seg_ptr]
                seg_start = float(seg["start"])
                seg_end = float(seg["end"])
                seg_dur = max(0.1, seg_end - seg_start)
                local_t = max(0.0, t - seg_start)
                progress = max(0.0, min(1.0, local_t / seg_dur))
                asset: VisualAsset = seg["asset"]
                layers = (
                    asset.composition_details.get("layers")
                    if isinstance(asset.composition_details, dict)
                    else None
                )

                if seg_ptr != prev_seg_idx:
                    if prev_seg_idx >= 0 and last_base_frame is not None and trans_sec > 0.0:
                        crossfade_from = last_base_frame.copy()
                    else:
                        crossfade_from = None
                    prev_speaker_id = (
                        str(timeline[prev_seg_idx].get("speaker_id") or "")
                        if prev_seg_idx >= 0
                        else None
                    )
                    prev_seg_idx = seg_ptr

                layer_bg = (
                    str(layers.get("background_path", "")) if isinstance(layers, dict) else ""
                )
                if isinstance(layers, dict) and Path(layer_bg).exists():
                    bg_buf = get_bg(str(layers["background_path"]))
                    frame_rgb = _crop_camera_frame(
                        bg_buf,
                        width=width,
                        height=height,
                        progress=progress,
                        motion_effect=asset.motion_effect,
                        t_sec=t,
                    ).copy()

                    bg_id = str(layers.get("background_id") or "")
                    floor_y = float(layers.get("floor_y_ratio", DEFAULT_FLOOR_Y_RATIO))
                    cushion = get_stage_cushion(bg_id, floor_y)
                    if cushion is not None:
                        frame_rgb.paste(cushion, (0, 0), cushion)

                    # Listener (grounded shadow + subtle breath + reactive pose)
                    sec_info = layers.get("secondary")
                    sec_path_str = (
                        str(sec_info.get("asset_path", "")) if isinstance(sec_info, dict) else ""
                    )
                    if isinstance(sec_info, dict) and Path(sec_path_str).exists():
                        sec_max_w = int(width * 0.45)
                        sec_max_h = int(height * float(sec_info.get("max_height_ratio", 0.36)))
                        sec_flip = bool(sec_info.get("flip_horizontal", True))
                        sec_sprite = get_listener_base(
                            sec_path_str, sec_flip, sec_max_w, sec_max_h
                        )
                        sec_cx = float(sec_info.get("cx_ratio", 0.67))
                        sx = int(width * sec_cx) - sec_sprite.width // 2
                        sx = max(12, min(width - sec_sprite.width - 12, sx))
                        sec_ground = min(
                            int(height * float(sec_info.get("bottom_y_ratio", floor_y - 0.01))),
                            stage_floor_cap,
                        )
                        draw_contact_shadow(
                            frame_rgb,
                            cx=sx + sec_sprite.width // 2,
                            ground_y=sec_ground,
                            sprite_width=sec_sprite.width,
                            opacity_scale=0.82,
                        )
                        sec_breath = int(round(math.sin(t * 2.4) * 3.0 * (height / 1920.0)))
                        sy = max(top_stage_floor, sec_ground - sec_sprite.height + sec_breath)
                        frame_rgb.paste(sec_sprite, (sx, sy), sec_sprite)

                    # Story prop (pop-in bounce + grounded shadow right on stage floor)
                    prop_info = layers.get("prop")
                    if isinstance(prop_info, dict) and prop_info.get("prop_id"):
                        p_id = str(prop_info["prop_id"])
                        p_sz_frac = float(prop_info.get("size_ratio", 0.24))
                        p_size = max(48, int(round(width * p_sz_frac)))
                        p_base = get_prop_base(p_id, p_size)
                        p_pop = (
                            0.65 + 0.35 * (1.0 - (1.0 - local_t / 0.22) ** 3)
                            if local_t < 0.22
                            else 1.0 + 0.03 * math.sin(t * 4.2)
                        )
                        pw = max(12, ((int(round(p_base.width * p_pop)) + 1) // 4) * 4)
                        ph = max(12, ((int(round(p_base.height * p_pop)) + 1) // 4) * 4)
                        pkey = (p_id, p_size, pw, ph)
                        anim_prop = scaled_prop_cache.get(pkey)
                        if anim_prop is None:
                            if len(scaled_prop_cache) > 250:
                                scaled_prop_cache.clear()
                            anim_prop = (
                                p_base
                                if abs(pw - p_base.width) <= 2
                                else p_base.resize((pw, ph), Image.Resampling.BILINEAR)
                            )
                            scaled_prop_cache[pkey] = anim_prop
                        p_cx = int(round(width * float(prop_info.get("cx_ratio", 0.68))))
                        p_ground = min(
                            int(round(height * float(prop_info.get("bottom_y_ratio", floor_y)))),
                            stage_floor_cap,
                        )
                        p_bob = -abs(math.sin(t * 3.8)) * 6.0 * (height / 1920.0)
                        draw_contact_shadow(
                            frame_rgb,
                            cx=p_cx,
                            ground_y=p_ground,
                            sprite_width=anim_prop.width,
                            height_offset_px=p_bob,
                            opacity_scale=0.90,
                        )
                        px_p = max(
                            12,
                            min(width - anim_prop.width - 12, p_cx - anim_prop.width // 2),
                        )
                        py_p = max(
                            top_stage_floor, p_ground - anim_prop.height + int(round(p_bob))
                        )
                        frame_rgb.paste(anim_prop, (px_p, py_p), anim_prop)

                    # Speaking character (bob, RMS squash/stretch, sway, live shadow)
                    sp_info = layers.get("speaker")
                    sp_path_str = (
                        str(sp_info.get("asset_path", "")) if isinstance(sp_info, dict) else ""
                    )
                    if isinstance(sp_info, dict) and Path(sp_path_str).exists():
                        shot_mode = str(layers.get("shot_type") or "")
                        has_sec = sec_info is not None
                        w_frac = (
                            0.76
                            if shot_mode == "closeup_hero"
                            else (0.58 if not has_sec else 0.46)
                        )
                        sp_max_w = int(width * w_frac)
                        sp_max_h = int(height * float(sp_info.get("max_height_ratio", 0.46)))
                        sp_flip = bool(sp_info.get("flip_horizontal", False))
                        sp_path = sp_path_str
                        sp_key = (sp_path, sp_flip, sp_max_w, sp_max_h)
                        base_sp = get_speaker_base(sp_path, sp_flip, sp_max_w, sp_max_h)

                        env = frame_envs[f_idx]
                        speaking_now = bool(seg.get("is_speaking", True))
                        eff_env = max(env, 0.28) if speaking_now else 0.0

                        # Opening pop on frame 0..0.15s; enter slide on scene switch
                        pop_scale = 1.0
                        slide_offset_x = 0
                        if seg_ptr == 0 and local_t < 0.16:
                            u0 = local_t / 0.16
                            pop_scale = 0.90 + 0.10 * (1.0 - (1.0 - u0) ** 3)
                        elif seg_ptr > 0 and trans_sec > 0.0 and local_t < trans_sec:
                            cur_sid = str(seg.get("speaker_id") or "")
                            if cur_sid != prev_speaker_id:
                                u_s = local_t / trans_sec
                                ease_out = 1.0 - (1.0 - u_s) ** 3
                                dir_sign = -1 if (seg_ptr % 2 == 1) else 1
                                shift_px = dir_sign * width * 0.22 * (1.0 - ease_out)
                                slide_offset_x = int(round(shift_px))

                        stretch_y = (
                            1.0
                            + squash_amp * (0.45 + 0.55 * math.sin(t * 14.0)) * eff_env
                        ) * pop_scale
                        denom = max(pop_scale, 0.5)
                        squash_x = pop_scale / math.sqrt(max(0.76, stretch_y / denom))
                        tw = max(8, int(round(base_sp.width * squash_x)))
                        th = max(8, int(round(base_sp.height * stretch_y)))
                        anim_sp = get_scaled_speaker(sp_key, base_sp, tw, th)

                        bob_y = -abs(math.sin(t * 5.8)) * bob_amp * (0.40 + 0.60 * eff_env)
                        sway_x = math.sin(t * 2.7) * sway_amp * (0.45 + 0.55 * eff_env)

                        sp_cx = float(sp_info.get("cx_ratio", 0.45))
                        anchor_x = int(width * sp_cx + sway_x) + slide_offset_x
                        sp_ground = min(
                            int(height * float(sp_info.get("bottom_y_ratio", floor_y))),
                            stage_floor_cap,
                        )
                        px = max(8, min(width - anim_sp.width - 8, anchor_x - anim_sp.width // 2))
                        draw_contact_shadow(
                            frame_rgb,
                            cx=px + anim_sp.width // 2,
                            ground_y=sp_ground,
                            sprite_width=anim_sp.width,
                            height_offset_px=bob_y,
                        )
                        anchor_bot = sp_ground + int(round(bob_y))
                        max_py = max(top_stage_floor - 20, height - anim_sp.height - 8)
                        py = max(top_stage_floor - 20, min(max_py, anchor_bot - anim_sp.height))
                        frame_rgb.paste(anim_sp, (px, py), anim_sp)

                    # Comic reaction popup (`?!`, `?`, sparkles, music notes, countdown)
                    rb_info = layers.get("reaction_badge")
                    if isinstance(rb_info, dict) and rb_info.get("kind"):
                        rb_patch = get_reaction_patch(str(rb_info["kind"]))
                        rb_float = int(round(math.sin(t * 6.0) * 6.0 * (height / 1920.0)))
                        rb_cx_px = int(round(width * float(rb_info.get("cx_ratio", 0.45))))
                        rb_cy_px = int(round(height * float(rb_info.get("y_ratio", 0.24))))
                        rbx = rb_cx_px - rb_patch.width // 2
                        rby = rb_cy_px - rb_patch.height // 2 + rb_float
                        rbx = max(8, min(width - rb_patch.width - 8, rbx))
                        rby = max(top_stage_floor, min(stage_floor_cap - rb_patch.height, rby))
                        frame_rgb.paste(rb_patch, (rbx, rby), rb_patch)

                    sp_name = str(layers.get("speaker_name") or "")
                    if sp_name:
                        if sp_name not in badge_cache:
                            badge_cache[sp_name] = _make_badge_patch(
                                config.character_bible.channel_name,
                                sp_name,
                                width,
                                height,
                                render_cfg.caption_safe_left_frac,
                                render_cfg.caption_safe_right_frac,
                            )
                        binfo = badge_cache[sp_name]
                        if binfo is not None:
                            b_patch, bx, by = binfo
                            frame_rgb.paste(b_patch, (bx, by), b_patch)
                else:
                    # Fallback path for synthetic flat image VisualAssets passed directly in tests
                    bg_buf = get_bg(asset.image_path)
                    frame_rgb = _crop_camera_frame(
                        bg_buf,
                        width=width,
                        height=height,
                        progress=progress,
                        motion_effect=asset.motion_effect,
                        t_sec=t,
                    ).copy()

                # Smooth quick crossfade between adjacent scenes BEFORE sharp captions
                if crossfade_from is not None and trans_sec > 0.0 and local_t < trans_sec:
                    alpha = max(0.0, min(1.0, local_t / trans_sec))
                    last_base_frame = frame_rgb.copy()
                    frame_rgb = Image.blend(crossfade_from, frame_rgb, alpha)
                else:
                    last_base_frame = frame_rgb.copy()

                # Overlay word-by-word highlighted caption patch
                while cap_ptr < len(caption_patches) and t >= caption_patches[cap_ptr][1]:
                    cap_ptr += 1
                if cap_ptr < len(caption_patches):
                    cs, ce, c_patch, cx, cy = caption_patches[cap_ptr]
                    if cs <= t <= ce:
                        frame_rgb.paste(c_patch, (cx, cy), c_patch)

                proc.stdin.write(frame_rgb.tobytes())
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
        ret_code = proc.wait()
        if ret_code != 0:
            err_text = stderr_log.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                f"FFmpeg procedural encode failed (code {ret_code}): {shlex.join(final_cmd)}\n"
                f"STDERR:\n{err_text}"
            )

    # 4. Probe final MP4 properties & write rich audio_report.json
    meta = probe_video_metadata(final_video_path)
    audio_stream = probe_audio_stream(final_video_path)
    final_audio_stats = measure_media_audio_stats(final_video_path, ffmpeg_bin=ffmpeg_bin)
    probed_duration = float(meta["format"]["duration"])
    streams = meta.get("streams", [])
    video_streams = [
        s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"
    ]
    probed_w = int(video_streams[0]["width"]) if video_streams else width
    probed_h = int(video_streams[0]["height"]) if video_streams else height

    cam_seq: list[str] = [str(a.motion_effect) for a in scene_assets]
    safe_bounds = {
        "left_frac": render_cfg.caption_safe_left_frac,
        "right_frac": render_cfg.caption_safe_right_frac,
        "top_frac": render_cfg.caption_safe_top_frac,
        "bottom_frac": render_cfg.caption_safe_bottom_frac,
    }
    report_payload = {
        "voice_provider": voice.provider_name,
        "voice_ids_used": dict(voice.voice_ids_used),
        "voice_speeds_used": dict(voice.voice_speeds_used),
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
            "first_word_start_sec": voice.word_timings[0].start_sec if voice.word_timings else None,
        },
        "bgm_stats": {
            "music_style": resolved_music,
            "raw_rms_db": raw_bgm_stats.rms_db,
            "mix_gain_db": bgm_gain_db,
            "ducking_enabled": bool(render_cfg.enable_bgm_ducking),
            "mixed_rms_db": prepared_bgm_stats.rms_db,
            "mixed_peak_db": prepared_bgm_stats.peak_db,
        },
        "sfx": {
            "enabled": use_sfx,
            "volume_db": render_cfg.sfx_volume_db,
            "events": sfx_applied,
        },
        "mix": {
            "amix_normalize": False,
            "target_below_voice_db": render_cfg.bgm_target_below_voice_db,
            "min_required_diff_db": render_cfg.min_voice_over_bgm_db,
            "voice_over_bgm_db": voice_over_bgm_db,
            "passed": True,
        },
        "caption_safe_bounds": safe_bounds,
        "motion_style": render_cfg.motion_style,
        "camera_sequence": cam_seq,
        "final_mp4_audio": {
            "stream": audio_stream,
            "stats": final_audio_stats,
        },
    }
    audio_report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    logger.info(
        "Rendered procedural 9:16 MP4 (%dx%d, %.2fs, music=%s, sfx=%d, speech=%.1fdB, "
        "bgm=%.1fdB, +%.1fdB delta, final_rms=%s dB) -> %s",
        probed_w,
        probed_h,
        probed_duration,
        resolved_music,
        len(sfx_applied),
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
        fps=fps,
        captions_count=len(overlays),
        ffmpeg_command=shlex.join(final_cmd),
        audio_debug_dir=str(audio_debug_dir),
        audio_report_path=str(audio_report_path),
        music_style=resolved_music,
        motion_style=render_cfg.motion_style,
        caption_style=render_cfg.caption_style,
        camera_sequence=cam_seq,
        sfx_events=sfx_applied,
    )
    return result, overlays
