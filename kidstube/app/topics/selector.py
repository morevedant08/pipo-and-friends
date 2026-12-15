"""Topic selection for Phase 1 mock runs (evergreen seeds from settings.yaml)."""

from __future__ import annotations

from datetime import UTC, datetime

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.schemas.pipeline import TopicCandidate

logger = get_logger(__name__)


def select_mock_topic(
    config: ConfigBundle,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
    unique_suffix: str | None = None,
) -> TopicCandidate:
    """Pick an evergreen seed topic from settings.yaml for a local mock run."""
    seeds = config.settings.topics.evergreen_seeds
    if not seeds:
        raise ValueError("settings.yaml must contain at least one evergreen_seeds entry.")

    chosen = seeds[0]
    if topic_seed_id is not None:
        matches = [s for s in seeds if s.id == topic_seed_id]
        if not matches:
            available = ", ".join(s.id for s in seeds)
            raise ValueError(f"Unknown topic_seed_id '{topic_seed_id}'. Available: {available}")
        chosen = matches[0]

    format_id = format_override or chosen.format
    # Validate that the chosen format exists in formats.yaml
    config.formats.get_format(format_id)

    suffix = unique_suffix or datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    topic_key = f"{chosen.id}_{suffix}"

    allowed_categories = {"evergreen", "trend_seasonal", "experiment"}
    cat = chosen.category if chosen.category in allowed_categories else "evergreen"

    candidate = TopicCandidate(
        topic_key=topic_key,
        title=chosen.title,
        theme=chosen.theme,
        format_id=format_id,
        category=cat,  # type: ignore[arg-type]
        source="evergreen_seed",
        score=1.0,
        language=config.settings.channel.default_language,
        metadata={"seed_id": chosen.id},
    )
    logger.info("Selected mock topic '%s' (format=%s)", candidate.title, candidate.format_id)
    return candidate
