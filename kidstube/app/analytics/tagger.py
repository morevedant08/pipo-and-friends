"""Content attribute tagging for created Shorts."""

from __future__ import annotations

from app.db.models import ContentAttribute
from app.schemas.pipeline import RenderResult, ScriptDraft, TopicCandidate


def _duration_bucket(duration_sec: float) -> str:
    if duration_sec < 38.0:
        return "short_30_38"
    if duration_sec <= 48.0:
        return "medium_38_48"
    return "long_48_60"


def build_content_attributes(
    video_id: int,
    topic: TopicCandidate,
    script: ScriptDraft,
    render: RenderResult,
    voice_provider_name: str,
) -> ContentAttribute:
    """Build an attributes ORM row tagging every creation-time variable."""
    return ContentAttribute(
        video_id=video_id,
        topic_category=topic.category,
        format_id=script.format_id,
        hook_type=script.hook_type,
        duration_sec=render.duration_sec,
        duration_bucket=_duration_bucket(render.duration_sec),
        language=script.language,
        voice_profile=voice_provider_name,
        music_style="playful_marimba",
        characters_json=script.characters_used,
        posting_hour_utc=None,
        extra_tags_json={
            "hashtags": script.hashtags,
            "spoken_word_count": script.spoken_word_count,
            "source": topic.source,
        },
    )
