"""Content attribute tagging for created Shorts."""

from __future__ import annotations

from typing import Any

from app.db.models import ContentAttribute
from app.schemas.pipeline import RenderResult, ScriptDraft, TopicCandidate


def _duration_bucket(duration_sec: float) -> str:
    if duration_sec < 36.0:
        return "short_30_36"
    if duration_sec <= 42.0:
        return "medium_36_42"
    return "long_42_45"


def build_content_attributes(
    video_id: int,
    topic: TopicCandidate,
    script: ScriptDraft,
    render: RenderResult,
    voice_provider_name: str,
    *,
    voice_ids_used: dict[str, str] | None = None,
    voice_speeds_used: dict[str, float] | None = None,
    music_level_db: float = -20.0,
) -> ContentAttribute:
    """Build an attributes ORM row tagging every creation-time tunable variable."""
    variant_tags: dict[str, Any] = {
        "duration": round(float(render.duration_sec), 3),
        "scene_count": len(script.scenes),
        "hook_type": script.hook_type,
        "voice_ids": dict(voice_ids_used or {}),
        "voice_speeds": dict(voice_speeds_used or {}),
        "caption_style": render.caption_style,
        "music_level": round(float(music_level_db), 2),
        "music_style": render.music_style,
        "motion_style": render.motion_style,
        "camera_sequence": list(render.camera_sequence),
        "hashtags": script.hashtags,
        "spoken_word_count": script.spoken_word_count,
        "source": topic.source,
    }
    return ContentAttribute(
        video_id=video_id,
        topic_category=topic.category,
        format_id=script.format_id,
        hook_type=script.hook_type,
        duration_sec=render.duration_sec,
        duration_bucket=_duration_bucket(render.duration_sec),
        language=script.language,
        voice_profile=voice_provider_name,
        music_style=render.music_style,
        characters_json=script.characters_used,
        posting_hour_utc=None,
        extra_tags_json=variant_tags,
    )
