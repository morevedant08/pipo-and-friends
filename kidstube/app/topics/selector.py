"""Topic selection for local & batch runs (evergreen seeds and diverse rotation)."""

from __future__ import annotations

from datetime import UTC, datetime

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.schemas.config import TopicSeedConfig
from app.schemas.pipeline import TopicCandidate

logger = get_logger(__name__)


def select_diverse_batch_seeds(
    seeds: list[TopicSeedConfig],
    n: int,
    *,
    offset: int = 0,
) -> list[TopicSeedConfig]:
    """Select `n` seeds round-robin across distinct formats before repeating formats."""
    if not seeds or n <= 0:
        return []
    by_format: dict[str, list[TopicSeedConfig]] = {}
    for seed in seeds:
        by_format.setdefault(seed.format, []).append(seed)

    fmt_keys = list(by_format.keys())
    if offset > 0 and fmt_keys:
        shift = offset % len(fmt_keys)
        fmt_keys = fmt_keys[shift:] + fmt_keys[:shift]

    round_robin: list[TopicSeedConfig] = []
    round_idx = 0
    while len(round_robin) < len(seeds):
        added = False
        for fk in fmt_keys:
            bucket = by_format[fk]
            if round_idx < len(bucket):
                round_robin.append(bucket[round_idx])
                added = True
        if not added:
            break
        round_idx += 1

    return [round_robin[i % len(round_robin)] for i in range(n)]


def select_mock_topic(
    config: ConfigBundle,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
    unique_suffix: str | None = None,
) -> TopicCandidate:
    """Pick an evergreen seed topic from settings.yaml for a pipeline run."""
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

    meta: dict[str, object] = {"seed_id": chosen.id}
    if chosen.hook_type_hint:
        meta["hook_type_hint"] = chosen.hook_type_hint

    candidate = TopicCandidate(
        topic_key=topic_key,
        title=chosen.title,
        theme=chosen.theme,
        format_id=format_id,
        category=cat,  # type: ignore[arg-type]
        source="evergreen_seed",
        score=1.0,
        language=config.settings.channel.default_language,
        metadata=meta,
    )
    logger.info("Selected topic '%s' (format=%s)", candidate.title, candidate.format_id)
    return candidate
