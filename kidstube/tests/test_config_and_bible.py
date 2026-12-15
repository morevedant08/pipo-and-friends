"""Tests for YAML config loading, character bible rules, and publish safety defaults."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import ConfigBundle
from app.schemas.pipeline import UploadRequest


def test_character_bible_original_cast(test_config: ConfigBundle) -> None:
    bible = test_config.character_bible
    assert bible.channel_name == "Pipo & Friends"
    assert len(bible.characters) == 6
    assert bible.art_style.name == "flat 2D storybook vector"

    expected_ids = {"pipo", "luna", "bobo", "grumpo", "trixy", "professor_hoot"}
    assert bible.character_ids() == expected_ids

    assert "mango-yellow fox-cub" in bible.get_character("pipo").appearance
    assert "star mark" in bible.get_character("luna").appearance
    assert "grey-green hippo" in bible.get_character("bobo").appearance
    assert "teal hedgehog-monster" in bible.get_character("grumpo").appearance
    assert "striped tail" in bible.get_character("trixy").appearance
    assert "round glasses" in bible.get_character("professor_hoot").appearance


def test_formats_and_audience_settings(test_config: ConfigBundle) -> None:
    format_ids = {f.id for f in test_config.formats.formats}
    assert format_ids == {
        "moral_mini_story",
        "rhyme_song",
        "quiz_time",
        "fun_fact",
        "good_habits",
        "funny_moment",
        "festival_seasonal",
    }
    assert test_config.settings.audience.target_age_min == 4
    assert test_config.settings.audience.target_age_max == 7
    assert test_config.settings.audience.reading_level == "ages_4_7_simple"


def test_publish_safety_guardrails(test_config: ConfigBundle) -> None:
    assert test_config.settings.publish.default_privacy_status == "private"
    assert test_config.settings.publish.self_declared_made_for_kids is True

    req = UploadRequest(
        video_path="/tmp/video.mp4",
        title="Test Short",
        description="Safe kids test short description",
    )
    assert req.privacy_status == "private"
    assert req.self_declared_made_for_kids is True

    with pytest.raises(ValidationError):
        UploadRequest(
            video_path="/tmp/video.mp4",
            title="Unsafe Upload",
            description="Must reject made_for_kids=False",
            self_declared_made_for_kids=False,
        )
