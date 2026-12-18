"""Unit tests for all Phase 1 mock providers (LLM, TTS, Image, YouTube)."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest
from PIL import Image

from app.core.config import ConfigBundle
from app.providers.factory import build_providers
from app.schemas.pipeline import TopicCandidate, UploadRequest


def test_mock_llm_generates_valid_scripts_across_all_formats(test_config: ConfigBundle) -> None:
    providers = build_providers(test_config)
    allowed_ids = test_config.character_bible.character_ids()
    config_min = test_config.settings.audience.min_spoken_words
    config_max = test_config.settings.audience.max_spoken_words

    for fmt in test_config.formats.formats:
        topic = TopicCandidate(
            topic_key=f"test_{fmt.id}",
            title=f"Sample {fmt.name}",
            theme="Kindness and curiosity for kids",
            format_id=fmt.id,
        )
        draft, prompt = providers.llm.generate_script(
            topic=topic,
            format_cfg=fmt,
            bible=test_config.character_bible,
            audience=test_config.settings.audience,
        )
        assert prompt
        assert config_min <= draft.spoken_word_count <= config_max, (
            f"{fmt.id} word count={draft.spoken_word_count} outside [{config_min}, {config_max}]"
        )
        assert (
            float(test_config.settings.render.min_duration_sec)
            <= draft.estimated_duration_sec
            <= float(test_config.settings.render.max_duration_sec)
        )
        for scene in draft.scenes:
            assert scene.speaker_id in allowed_ids


def test_mock_tts_synthesizes_wav_and_word_timings(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    providers = build_providers(test_config)
    fmt = test_config.formats.get_format("fun_fact")
    topic = TopicCandidate(
        topic_key="tts_test",
        title="Why Do Stars Twinkle?",
        theme="Air bends starlight",
        format_id="fun_fact",
    )
    draft, _ = providers.llm.generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    voice = providers.tts.synthesize_script(draft, test_config.character_bible, tmp_path)

    wav_path = Path(voice.combined_audio_path)
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 22050
        assert wf.getnframes() > 0

    assert voice.duration_sec >= 30.0
    assert len(voice.word_timings) == draft.spoken_word_count
    # Timings must be strictly non-decreasing
    for prev, curr in zip(voice.word_timings, voice.word_timings[1:], strict=False):
        assert curr.start_sec >= prev.start_sec


@pytest.mark.slow
def test_mock_image_renders_9_16_png_for_every_character(
    test_config: ConfigBundle, tmp_path: Path
) -> None:
    providers = build_providers(test_config)
    fmt = test_config.formats.get_format("moral_mini_story")
    topic = TopicCandidate(
        topic_key="img_test",
        title="Pipo Shares Blocks",
        theme="Sharing is fun",
        format_id="moral_mini_story",
    )
    draft, _ = providers.llm.generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )

    title_asset = providers.image.generate_title_card(
        title=draft.title,
        characters=test_config.character_bible.characters[:3],
        bible=test_config.character_bible,
        output_path=tmp_path / "title.png",
    )
    with Image.open(title_asset.image_path) as im:
        assert im.size == (1080, 1920)

    # Render each character explicitly
    for idx, char in enumerate(test_config.character_bible.characters, start=1):
        scene = draft.scenes[0].model_copy(
            update={"scene_number": idx, "speaker_id": char.id, "speaker_name": char.name}
        )
        asset = providers.image.generate_scene_image(
            scene=scene,
            bible=test_config.character_bible,
            output_path=tmp_path / f"char_{char.id}.png",
        )
        with Image.open(asset.image_path) as im:
            assert im.size == (1080, 1920)


def test_mock_youtube_skips_upload_in_phase_1(test_config: ConfigBundle) -> None:
    providers = build_providers(test_config)
    result = providers.youtube.upload_video(
        UploadRequest(
            video_path="/tmp/dummy.mp4",
            title="Test",
            description="Test description for safe kids short",
        )
    )
    assert result.status == "skipped_phase_1"
    assert result.privacy_status == "private"
    assert result.self_declared_made_for_kids is True
