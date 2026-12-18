"""Quality Round tests: hooks, length, 21 topics, voice-lab, SFX, animation, safe captions."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.cli import main as cli_main
from app.core.config import ConfigBundle
from app.db.models import ContentAttribute
from app.pipeline.batch import run_batch_pipeline
from app.providers.kokoro_tts import KokoroTTSProvider, run_voice_lab
from app.providers.mock_llm import MockLLMProvider
from app.publish.verify import verify_batch_directory
from app.render.audio_metrics import find_first_active_speech_sec
from app.render.bgm import MUSIC_STYLE_ORDER, generate_royalty_free_bgm, resolve_music_style
from app.render.captions import compute_caption_safe_rect, render_caption_overlays
from app.render.sfx import SFX_CATALOG, build_sfx_track, plan_sfx_cues, synthesize_sfx_samples
from app.schemas.pipeline import (
    AssetManifest,
    AssetRecord,
    BatchVideoMetadata,
    TopicCandidate,
    WordTiming,
)
from app.scripts.parser import assign_camera_sequence
from app.scripts.prompts import build_script_prompt
from app.scripts.validator import validate_script_draft
from app.topics.selector import select_diverse_batch_seeds


def test_20plus_topics_and_3_kokoro_voices_per_character(test_config: ConfigBundle) -> None:
    seeds = test_config.settings.topics.evergreen_seeds
    assert len(seeds) >= 20
    formats_present = {s.format for s in seeds}
    assert len(formats_present) == 7

    picked_6 = select_diverse_batch_seeds(seeds, 6)
    assert len(picked_6) == 6
    assert len({s.format for s in picked_6}) == 6
    assert len({s.hook_type_hint for s in picked_6 if s.hook_type_hint}) == 6

    for char in test_config.character_bible.characters:
        assert len(char.voice_style.kokoro_voice_options) == 3
        assert char.voice_style.kokoro_voice in char.voice_style.kokoro_voice_options
        assert char.voice_style.kokoro_speed is not None
        assert 0.80 <= char.voice_style.kokoro_speed < 1.0


def test_hook_validator_rejects_greetings_and_long_hooks(test_config: ConfigBundle) -> None:
    fmt = test_config.formats.get_format("moral_mini_story")
    topic = TopicCandidate(
        topic_key="hook_rule_check",
        title="Hook Quality Check",
        theme="Kind sharing",
        format_id="moral_mini_story",
    )
    prompt = build_script_prompt(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
        config_dir=test_config.config_dir,
    )
    assert "9 or 10 scenes" in prompt
    assert "72 to 94 words" in prompt
    assert "repeatable line kids can say along" in prompt
    assert "max 8 words" in prompt

    good, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    assert validate_script_draft(good, topic=topic, config=test_config).passed is True

    greeting_hook = good.model_copy(update={"hook": "Hello kids! Welcome back today!"})
    res_greet = validate_script_draft(greeting_hook, topic=topic, config=test_config)
    assert res_greet.passed is False
    assert any("greeting" in e.lower() for e in res_greet.hard_errors)

    long_hook = good.model_copy(
        update={"hook": "Wait right there everybody look at all these extra words"}
    )
    res_long = validate_script_draft(long_hook, topic=topic, config=test_config)
    assert res_long.passed is False
    assert any("hook_timing" in e for e in res_long.hard_errors)

    long_scene1 = good.model_copy(
        update={
            "scenes": [
                good.scenes[0].model_copy(
                    update={"line": "One two three four five six seven eight nine ten eleven."}
                ),
                *good.scenes[1:],
            ]
        }
    )
    res_s1 = validate_script_draft(long_scene1, topic=topic, config=test_config)
    assert res_s1.passed is False
    assert any("First scene has" in e for e in res_s1.hard_errors)


def test_speaker_switch_pauses_initial_delay_and_voice_lab(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fmt = test_config.formats.get_format("moral_mini_story")
    topic = TopicCandidate(
        topic_key="pause_check",
        title="Sharing Blocks",
        theme="Sharing",
        format_id="moral_mini_story",
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/espeak-ng")

    def fake_factory(_lang_code: str):
        def _pipe(text: str, voice: str, speed: float):
            n_samp = int(1.2 * 24000)
            audio = [0.25 if (i % 12 < 6) else -0.25 for i in range(n_samp)]
            yield (text, "ph", audio)

        return _pipe

    kokoro = KokoroTTSProvider(languages=test_config.languages, pipeline_factory=fake_factory)
    res = kokoro.synthesize_script(
        draft,
        test_config.character_bible,
        tmp_path / "tts_out",
        initial_silence_sec=0.15,
        inter_speaker_pause_sec=0.20,
        same_speaker_pause_sec=0.10,
    )
    assert res.word_timings[0].start_sec <= 0.50
    first_wav = find_first_active_speech_sec(Path(res.combined_audio_path))
    assert first_wav is not None and first_wav <= 0.50
    assert res.voice_ids_used
    assert res.voice_speeds_used

    # Scene 1->2 is grumpo->grumpo (0.10s); Scene 2->3 switches speaker (0.20s)
    pause_same = round(res.scene_timings[1].end_sec - res.scene_timings[1].start_sec - 1.20, 2)
    pause_switch = round(res.scene_timings[2].end_sec - res.scene_timings[2].start_sec - 1.20, 2)
    assert pause_same == pytest.approx(0.10, abs=0.02)
    assert pause_switch == pytest.approx(0.20, abs=0.02)

    lab_out = tmp_path / "voice_lab"
    lab_report = run_voice_lab(
        bible=test_config.character_bible,
        languages=test_config.languages,
        out_dir=lab_out,
        use_mock=True,
    )
    assert lab_report["total_samples"] == 18
    assert Path(lab_report["html_index"]).exists()
    assert Path(lab_report["report_path"]).exists()

    rc = cli_main(["voice-lab", "--mock", "--out", str(tmp_path / "voice_lab_cli")])
    assert rc == 0


def test_music_styles_sfx_and_camera_sequences(test_config: ConfigBundle, tmp_path: Path) -> None:
    assert len(MUSIC_STYLE_ORDER) >= 6
    styles = [resolve_music_style("auto", batch_index=i) for i in range(6)]
    assert len(set(styles)) == 6

    b0 = generate_royalty_free_bgm(
        tmp_path / "m0.wav", duration_sec=1.5, style=styles[0], batch_index=0
    )
    b1 = generate_royalty_free_bgm(
        tmp_path / "m1.wav", duration_sec=1.5, style=styles[1], batch_index=1
    )
    assert b0.read_bytes() != b1.read_bytes()

    for kind in SFX_CATALOG:
        samples = synthesize_sfx_samples(kind)
        assert len(samples) > 100
        assert max(abs(s) for s in samples) > 2000

    fmt = test_config.formats.get_format("funny_moment")
    topic = TopicCandidate(
        topic_key="cam_seq", title="Crumbs", theme="Honesty", format_id="funny_moment"
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    seq0 = [s.motion_effect for s in assign_camera_sequence(draft, 0).scenes]
    seq1 = [s.motion_effect for s in assign_camera_sequence(draft, 1).scenes]
    seq2 = [s.motion_effect for s in assign_camera_sequence(draft, 2).scenes]
    assert seq0 != seq1 and seq1 != seq2 and seq0 != seq2
    assert len(set(seq0)) >= 3

    from app.providers.mock_tts import MockTTSProvider

    voice = MockTTSProvider().synthesize_script(
        draft, test_config.character_bible, tmp_path / "v_sfx"
    )
    cues = plan_sfx_cues(draft, voice)
    assert 2 <= len(cues) <= 4
    sfx_wav, applied = build_sfx_track(
        tmp_path / "sfx.wav", duration_sec=voice.duration_sec, cues=cues
    )
    assert sfx_wav.exists() and len(applied) == len(cues)


def test_word_by_word_safe_area_captions(test_config: ConfigBundle, tmp_path: Path) -> None:
    timings = [
        WordTiming(word="Watch", start_sec=0.15, end_sec=0.45, scene_number=0, speaker_id="pipo"),
        WordTiming(word="stars", start_sec=0.46, end_sec=0.80, scene_number=0, speaker_id="pipo"),
        WordTiming(word="glow", start_sec=0.81, end_sec=1.10, scene_number=0, speaker_id="pipo"),
        WordTiming(word="bright!", start_sec=1.12, end_sec=1.45, scene_number=0, speaker_id="pipo"),
    ]
    overlays = render_caption_overlays(
        word_timings=timings,
        bible=test_config.character_bible,
        output_dir=tmp_path,
        width=1080,
        height=1920,
        max_words_per_chunk=3,
    )
    assert len(overlays) == 4
    assert overlays[0].words == ("Watch", "stars", "glow")
    assert overlays[0].active_word_index == 0
    assert overlays[1].active_word_index == 1
    assert overlays[2].active_word_index == 2
    assert overlays[3].words == ("bright!",)
    assert overlays[3].active_word_index == 0

    sx1, sy1, sx2, sy2 = compute_caption_safe_rect(1080, 1920)
    assert sx2 <= int(1080 * 0.84)
    assert sy2 <= int(1920 * 0.80)
    for ov in overlays:
        bx1, by1, bx2, by2 = ov.bbox
        assert sx1 <= bx1 < bx2 <= sx2
        assert sy1 <= by1 < by2 <= sy2
        assert Path(ov.image_path).exists()


@pytest.mark.slow
def test_procedural_animation_and_variant_tags_end_to_end(
    tiny_test_config: ConfigBundle,
    test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
) -> None:
    # 1. Tiny batch of 2 -> verify distinct music, camera, hook_types & DB ContentAttribute tags
    out_dir = tmp_path / "quality_batch"
    summary = run_batch_pipeline(config=tiny_test_config, session=db_session, n=2, out_dir=out_dir)
    assert summary.total_completed == 2
    metas = [
        BatchVideoMetadata.model_validate_json(Path(it.metadata_path).read_text(encoding="utf-8"))
        for it in summary.items
    ]
    assert metas[0].hook_type != metas[1].hook_type
    assert metas[0].quality_tags["music_style"] != metas[1].quality_tags["music_style"]
    assert metas[0].quality_tags["camera_sequence"] != metas[1].quality_tags["camera_sequence"]
    for meta in metas:
        assert "duration" in meta.quality_tags
        assert meta.quality_tags["scene_count"] >= 8
        assert meta.quality_tags["voice_ids"]
        assert meta.quality_tags["voice_speeds"]
        assert meta.quality_tags["caption_style"] == "highlight_pill_safe"
        assert meta.quality_tags["motion_style"] == "bob_squash_sway"

    attrs = db_session.scalars(select(ContentAttribute)).all()
    assert len(attrs) == 2
    assert attrs[0].music_style != attrs[1].music_style

    # 2. Verify consecutive frames of rendered MP4 show real character animation
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    mp4 = Path(summary.items[0].video_path)
    fa = tmp_path / "fa.png"
    fb = tmp_path / "fb.png"
    subprocess.run(
        [ffmpeg_bin, "-y", "-ss", "0.5", "-i", str(mp4), "-frames:v", "1", str(fa)], check=True
    )
    subprocess.run(
        [ffmpeg_bin, "-y", "-ss", "0.8", "-i", str(mp4), "-frames:v", "1", str(fb)], check=True
    )
    with Image.open(fa) as im_a, Image.open(fb) as im_b:
        diff = (
            sum(
                ImageStat.Stat(ImageChops.difference(im_a.convert("RGB"), im_b.convert("RGB"))).mean
            )
            / 3.0
        )
    assert diff > 0.5


def test_verify_batch_catches_frozen_unsafe_caption_late_speech_and_dup_variety(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    fmt = test_config.formats.get_format("moral_mini_story")
    draft, _ = MockLLMProvider().generate_script(
        topic=TopicCandidate(
            topic_key="verify_neg",
            title="Verify Neg",
            theme="Sharing",
            format_id="moral_mini_story",
        ),
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )

    assets_dir = tmp_path / "assets"
    (assets_dir / "backgrounds").mkdir(parents=True)
    Image.new("RGB", (32, 32), (100, 200, 255)).save(assets_dir / "backgrounds" / "playroom.png")
    records = [
        AssetRecord(
            asset_id="bg__playroom",
            kind="background",
            name="playroom",
            relative_path="backgrounds/playroom.png",
            prompt="playroom",
            seed=1,
            model="flux2_klein",
            status="approved",
            created_at="2026-12-18T00:00:00Z",
            updated_at="2026-12-18T00:00:00Z",
        )
    ]
    for cid in draft.characters_used:
        (assets_dir / cid).mkdir(parents=True)
        for pose in ("happy", "sad", "surprised", "talking", "walking", "naughty_grin"):
            Image.new("RGBA", (32, 32), (255, 180, 0, 255)).save(assets_dir / cid / f"{pose}.png")
            records.append(
                AssetRecord(
                    asset_id=f"{cid}__{pose}",
                    kind="character",
                    character_id=cid,
                    pose=pose,
                    name=f"{cid} ({pose})",
                    relative_path=f"{cid}/{pose}.png",
                    prompt=cid,
                    seed=2,
                    model="flux2_klein",
                    status="approved",
                    created_at="2026-12-18T00:00:00Z",
                    updated_at="2026-12-18T00:00:00Z",
                )
            )
    (assets_dir / "manifest.json").write_text(
        AssetManifest(updated_at="2026-12-18T00:00:00Z", assets=records).model_dump_json(indent=2),
        encoding="utf-8",
    )
    cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(
            update={
                "storage": test_config.settings.storage.model_copy(
                    update={"assets_dir": str(assets_dir)}
                )
            }
        ),
    )

    batch_dir = tmp_path / "neg_batch"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    sr = 24000
    for idx in range(2):
        stem = f"video_{idx + 1:03d}_neg"
        dbg = batch_dir / "audio_debug" / stem
        dbg.mkdir(parents=True)
        mp4 = batch_dir / f"{stem}.mp4"
        thumb = batch_dir / f"{stem}_thumb.png"
        Image.new("RGB", (64, 64), (20, 40, 80)).save(thumb)
        # Solid frozen frame (no animation) + 46s (> 45s limit)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=1080x1920:r=2:d=31.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=330:sample_rate=24000:duration=31.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "24000",
                "-ac",
                "1",
                str(mp4),
            ],
            check=True,
            capture_output=True,
        )
        # Delayed speech (starts after 1.5s silence -> fails <=0.5s check)
        silent_prefix = [0] * int(1.5 * sr)
        voiced = [int(4500 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(int(29.5 * sr))]
        bgm_pcm = [int(350 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(31 * sr)]
        for p, pcm in ((dbg / "voice.wav", silent_prefix + voiced), (dbg / "bgm.wav", bgm_pcm)):
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))

        line_metrics = [
            {
                "scene_number": i,
                "speaker_id": "pipo",
                "voice_id": "am_puck",
                "word_count": 9,
                "duration_sec": 3.2,
                "peak": 0.25,
                "rms": 0.10,
                "peak_db": -12.0,
                "rms_db": -20.0,
                "sample_rate": sr,
            }
            for i in range(1 + len(draft.scenes))
        ]
        (dbg / "audio_report.json").write_text(
            json.dumps({"line_metrics": line_metrics}), encoding="utf-8"
        )
        meta = BatchVideoMetadata(
            batch_index=idx,
            run_id=f"neg_{idx}",
            topic_key=f"neg_{idx}",
            title=draft.title,
            description=draft.description,
            hashtags=draft.hashtags,
            format_id=draft.format_id,
            category="evergreen",
            language=draft.language,
            hook=draft.hook,
            hook_type=draft.hook_type,  # deliberately identical across both!
            lesson_or_fact=draft.lesson_or_fact,
            spoken_word_count=draft.spoken_word_count,
            duration_sec=31.0,
            width=1080,
            height=1920,
            fps=2,
            characters_used=draft.characters_used,
            scenes=draft.scenes,
            video_filename=mp4.name,
            thumbnail_filename=thumb.name,
            providers={
                "llm": "local_hf_4bit",
                "tts": "kokoro",
                "image": "flux2_klein",
                "render": "ffmpeg",
            },
            scene_timings=[
                {
                    "scene_number": i,
                    "speaker_id": "pipo",
                    "start_sec": i * 3.4,
                    "end_sec": (i + 1) * 3.4,
                }
                for i in range(1 + len(draft.scenes))
            ],
            caption_timings=[
                {
                    "text": "Unsafe edge",
                    "speaker_name": "Pipo",
                    "start_sec": 1.5,
                    "end_sec": 29.0,
                    "bbox": [50, 1700, 1060, 1900],  # violates bottom 20% AND right edge!
                }
            ],
            scene_composition=[
                {
                    "scene_number": s.scene_number,
                    "speaker_id": s.speaker_id,
                    "character_asset_id": f"{s.speaker_id}__{s.emotion}",
                    "background_asset_id": "bg__playroom",
                    "used_background": "playroom",
                }
                for s in draft.scenes
            ],
            quality_tags={"music_style": "playful_marimba", "camera_sequence": ["zoom_in"]},
            created_at="2026-12-18T00:00:00Z",
        )
        (batch_dir / f"{stem}.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    report = verify_batch_directory(batch_dir, cfg, reports_dir=tmp_path / "neg_reports")
    assert report.all_passed is False
    assert report.videos[0].checks["c_audio_loudness"].passed is False
    assert report.videos[0].checks["d_caption_timing"].passed is False
    assert report.videos[0].checks["g_animation"].passed is False
    assert report.batch_variety.passed is False


def test_grounding_props_contact_shadows_and_dynamic_shots(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    from PIL import ImageDraw

    from app.providers.kokoro_tts import shape_text_for_emotion, shift_pcm16_pitch
    from app.render.composer import SceneComposer
    from app.render.props import (
        apply_ground_stage_cushion,
        build_reaction_badge,
        draw_contact_shadow,
        infer_prop_for_scene,
        render_story_prop_sprite,
        trim_sprite_rgba,
    )
    from app.scripts.parser import map_emotion_to_pose

    # 1. Trim transparent padding under character shoes so feet meet the floor line cleanly
    padded = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
    ImageDraw.Draw(padded).rectangle([(20, 10), (80, 90)], fill=(255, 180, 0, 255))
    trimmed = trim_sprite_rgba(padded, pad=1)
    assert trimmed.height <= 85

    # 2. Ground cushion + contact shadow paint visible pixels under feet
    bg = Image.new("RGBA", (360, 640), (80, 60, 140, 255))
    grounded_bg = apply_ground_stage_cushion(bg, "night_sky", 0.70)
    assert grounded_bg.getpixel((180, int(640 * 0.70))) != (80, 60, 140, 255)

    stage = Image.new("RGB", (360, 640), (240, 240, 240))
    draw_contact_shadow(stage, cx=180, ground_y=440, sprite_width=120)
    assert stage.getpixel((180, 440))[0] < 200

    # 3. Props and comic badges render cleanly
    prop_id = infer_prop_for_scene("Grumpo hides the shiny block tower in playroom")
    assert prop_id == "block_tower"
    prop_img = render_story_prop_sprite(prop_id, size=180)
    assert prop_img.mode == "RGBA" and prop_img.getbbox() is not None
    badge_img = build_reaction_badge("surprise", 1080)
    assert badge_img.getbbox() is not None

    # 4. Dynamic 4-shot composition with grounded coordinates (>= 0.68) and reactive listeners
    assets_dir = tmp_path / "lib"
    (assets_dir / "backgrounds").mkdir(parents=True)
    for bg_name in ("playroom", "night_sky"):
        Image.new("RGB", (360, 640), (210, 235, 255)).save(
            assets_dir / "backgrounds" / f"{bg_name}.png"
        )
    recs = [
        AssetRecord(
            asset_id=f"bg__{bg_name}",
            kind="background",
            name=bg_name,
            relative_path=f"backgrounds/{bg_name}.png",
            prompt=bg_name,
            seed=1,
            model="mock",
            status="approved",
            created_at="2026-12-18T00:00:00Z",
            updated_at="2026-12-18T00:00:00Z",
        )
        for bg_name in ("playroom", "night_sky")
    ]
    for cid in ("pipo", "grumpo", "luna", "bobo", "trixy", "professor_hoot"):
        (assets_dir / cid).mkdir(parents=True)
        for pose in ("happy", "surprised", "naughty_grin", "sad", "talking"):
            rel = f"{cid}/{pose}.png"
            sp = Image.new("RGBA", (180, 220), (0, 0, 0, 0))
            ImageDraw.Draw(sp).ellipse([(20, 10), (160, 210)], fill=(255, 190, 60, 255))
            sp.save(assets_dir / rel)
            recs.append(
                AssetRecord(
                    asset_id=f"{cid}__{pose}",
                    kind="character",
                    name=pose,
                    character_id=cid,
                    pose=pose,
                    relative_path=rel,
                    prompt=pose,
                    seed=2,
                    model="mock",
                    status="approved",
                    created_at="2026-12-18T00:00:00Z",
                    updated_at="2026-12-18T00:00:00Z",
                )
            )
    manifest = AssetManifest(updated_at="2026-12-18T00:00:00Z", assets=recs)
    (assets_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    composer = SceneComposer(test_config, manifest, assets_dir)

    fmt = test_config.formats.get_format("moral_mini_story")
    topic = TopicCandidate(
        topic_key="shot_mix", title="Sharing Blocks", theme="Sharing", format_id="moral_mini_story"
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    shots_seen: set[str] = set()
    for sc in draft.scenes:
        va = composer.compose_scene(
            sc,
            script_title=draft.title,
            output_path=tmp_path / f"scene_{sc.scene_number:02d}.png",
            fallback_companions=("grumpo", "luna"),
        )
        layers = va.composition_details["layers"]
        assert layers["speaker"]["bottom_y_ratio"] >= 0.68
        shots_seen.add(str(layers["shot_type"]))
    assert len(shots_seen) >= 3

    # 5. Emotion prosody preserves exact clip duration + tone aliases + no verbatim Scene 1 hook
    pcm = [int(round(12000 * (1 if (i % 40 < 20) else -1))) for i in range(4800)]
    up_pcm = shift_pcm16_pitch(pcm, 1.5, sample_rate=24000, gain_scale=1.08)
    assert len(up_pcm) == len(pcm) and max(abs(x) for x in up_pcm) > 5000
    assert shape_text_for_emotion("Whoa.", "surprised") == "Whoa!"
    mapped_gruff = map_emotion_to_pose(
        "playfully gruff", allowed_emotions=("happy", "sad", "naughty_grin")
    )
    assert mapped_gruff == "naughty_grin"

    bad_dup = draft.model_copy(
        update={
            "scenes": [
                draft.scenes[0].model_copy(update={"line": draft.hook}),
                *draft.scenes[1:],
            ]
        }
    )
    res_dup = validate_script_draft(bad_dup, topic=topic, config=test_config)
    assert res_dup.passed is False
    assert any("verbatim" in e.lower() for e in res_dup.hard_errors)
