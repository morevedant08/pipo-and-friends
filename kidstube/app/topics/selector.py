"""Topic selection for local & batch runs (evergreen seeds, trends, and mix weights)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analytics.optimizer import get_optimizer_arm_scores
from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Script, Topic
from app.schemas.config import TopicSeedConfig
from app.schemas.pipeline import TopicCandidate, TopicPlanSummary, TrendCandidateRecord
from app.scripts.parser import ALLOWED_HOOK_TYPES
from app.topics.collectors import collect_festival_signals
from app.topics.trends import (
    build_original_title_and_theme,
    compute_topic_similarity,
    evaluate_signal_safety_and_relevance,
    infer_format_and_hook,
    load_recent_topic_refs,
    load_trend_pool,
    score_trend_candidate,
)

logger = get_logger(__name__)

_DEFAULT_CATEGORIES: tuple[str, ...] = ("evergreen", "trend_seasonal", "experiment")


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


def _allocate_category_slots(n: int, mix_weights: dict[str, float]) -> dict[str, int]:
    """Apportion `n` batch slots across evergreen/trend_seasonal/experiment using mix_weights."""
    if n <= 0:
        return dict.fromkeys(_DEFAULT_CATEGORIES, 0)
    raw_weights = {cat: max(0.0, float(mix_weights.get(cat, 0.0))) for cat in _DEFAULT_CATEGORIES}
    total_w = sum(raw_weights.values())
    if total_w <= 0.0:
        return {"evergreen": n, "trend_seasonal": 0, "experiment": 0}

    exact = {cat: (raw_weights[cat] / total_w) * n for cat in _DEFAULT_CATEGORIES}
    counts = {cat: int(exact[cat]) for cat in _DEFAULT_CATEGORIES}
    remaining = n - sum(counts.values())
    by_remainder = sorted(
        _DEFAULT_CATEGORIES,
        key=lambda c: (exact[c] - counts[c], raw_weights[c]),
        reverse=True,
    )
    for cat in by_remainder[:remaining]:
        counts[cat] += 1
    return counts


def _candidate_from_seed(
    seed: TopicSeedConfig,
    config: ConfigBundle,
    *,
    format_override: str | None = None,
    unique_suffix: str,
    category_override: Literal["evergreen", "trend_seasonal", "experiment"] | None = None,
    hook_type_override: str | None = None,
    source_override: str | None = None,
) -> TopicCandidate:
    format_id = format_override or seed.format
    config.formats.get_format(format_id)

    allowed_categories = {"evergreen", "trend_seasonal", "experiment"}
    raw_cat = category_override or seed.category
    cat: Literal["evergreen", "trend_seasonal", "experiment"] = (
        raw_cat if raw_cat in allowed_categories else "evergreen"  # type: ignore[assignment]
    )
    meta: dict[str, object] = {"seed_id": seed.id}
    hook_hint = hook_type_override or seed.hook_type_hint
    if hook_hint:
        meta["hook_type_hint"] = hook_hint

    return TopicCandidate(
        topic_key=f"{seed.id}_{unique_suffix}",
        title=seed.title,
        theme=seed.theme,
        format_id=format_id,
        category=cat,
        source=source_override or "evergreen_seed",
        score=1.0,
        language=config.settings.channel.default_language,
        metadata=meta,
    )


def _candidate_from_trend_record(
    rec: TrendCandidateRecord,
    config: ConfigBundle,
    *,
    format_override: str | None = None,
    unique_suffix: str,
    source_topic_id: int | None = None,
) -> TopicCandidate:
    format_id = format_override or rec.format_id
    config.formats.get_format(format_id)
    meta = dict(rec.metadata or {})
    if source_topic_id is not None:
        meta["source_topic_id"] = source_topic_id
    meta["source_topic_key"] = rec.topic_key

    return TopicCandidate(
        topic_key=f"{rec.topic_key}_{unique_suffix}",
        title=rec.title,
        theme=rec.theme,
        format_id=format_id,
        category=rec.category,
        source=rec.source,
        score=rec.score,
        language=rec.language or config.settings.channel.default_language,
        metadata=meta,
    )


def _pick_underexplored_hook_type(
    session: Session | None,
    format_id: str,
    used_hooks: set[str],
) -> str:
    counts: Counter[str] = Counter()
    if session is not None:
        hooks = session.scalars(select(Script.hook_type).where(Script.format_id == format_id)).all()
        for h in hooks:
            counts[str(h)] += 1
    candidates = sorted(ALLOWED_HOOK_TYPES)
    return min(candidates, key=lambda h: (1 if h in used_hooks else 0, counts.get(h, 0), h))


def _load_db_trend_candidates(
    session: Session | None,
    category: str = "trend_seasonal",
) -> list[tuple[TrendCandidateRecord, int]]:
    if session is None:
        return []
    rows = session.scalars(
        select(Topic)
        .where(Topic.status == "candidate")
        .where(Topic.category == category)
        .order_by(Topic.score.desc(), Topic.id.desc())
        .limit(40)
    ).all()
    results: list[tuple[TrendCandidateRecord, int]] = []
    for row in rows:
        rec = TrendCandidateRecord(
            topic_key=row.topic_key,
            title=row.title,
            theme=row.theme,
            format_id=row.format_id,
            category=row.category,  # type: ignore[arg-type]
            source=row.source,
            language=row.language,
            score=float(row.score),
            status=row.status,  # type: ignore[arg-type]
            metadata=dict(row.metadata_json or {}),
        )
        results.append((rec, row.id))
    return results


def _collect_festival_candidates(config: ConfigBundle) -> list[TrendCandidateRecord]:
    out: list[TrendCandidateRecord] = []
    for sig in collect_festival_signals(config):
        ok, _, _ = evaluate_signal_safety_and_relevance(sig, config)
        if not ok:
            continue
        fmt_id, hook_type = infer_format_and_hook(
            f"{sig.raw_title} {sig.raw_description}",
            config,
            suggested_format=sig.suggested_format,
        )
        title, theme = build_original_title_and_theme(sig, fmt_id, config)
        score = score_trend_candidate(sig, f"{title} {theme}", config)
        fest_id = str((sig.metadata or {}).get("festival_id", "festival"))
        out.append(
            TrendCandidateRecord(
                topic_key=f"fest_{fest_id}",
                title=title,
                theme=theme,
                format_id=fmt_id,
                category="trend_seasonal",
                source="festival_calendar",
                language=config.settings.channel.default_language,
                score=score,
                status="candidate",
                metadata={**(sig.metadata or {}), "hook_type_hint": hook_type},
            )
        )
    return out


def _pick_distinct_candidate(
    options: Sequence[TopicCandidate],
    *,
    recent_refs: Sequence[tuple[str, str]],
    selected_refs: Sequence[tuple[str, str]],
    used_formats: set[str],
    used_keys: set[str],
    config: ConfigBundle,
    bandit_format_scores: dict[str, float] | None = None,
    bandit_hook_scores: dict[str, float] | None = None,
) -> TopicCandidate | None:
    if not options:
        return None
    threshold = config.settings.topics.dedup_similarity_threshold
    all_refs = [*recent_refs, *selected_refs]
    explore_w = float(config.settings.analytics.bandit_explore_weight)
    fmt_scores = bandit_format_scores or {}
    hook_scores = bandit_hook_scores or {}

    def _rank_key(cand: TopicCandidate) -> tuple[int, int, int, int, float, float]:
        base_id = str((cand.metadata or {}).get("seed_id") or cand.title.lower())
        used_key_pen = 1 if base_id in used_keys else 0
        max_sim = max(
            (
                compute_topic_similarity(
                    cand.title,
                    cand.theme,
                    old_t,
                    old_th,
                    config.character_bible,
                )
                for old_t, old_th in all_refs
            ),
            default=0.0,
        )
        dup_pen = 1 if max_sim >= threshold else 0
        # Prefer manual-curated first, then vetted DB/pool/active-festival trends, then fallback
        if cand.source == "manual_curated":
            source_tier = 0
        elif cand.source == "seasonal_seed":
            source_tier = 2
        else:
            source_tier = 1
        fmt_pen = 1 if cand.format_id in used_formats else 0
        hook_key = str((cand.metadata or {}).get("hook_type_hint") or "")
        bandit_bonus = (
            fmt_scores.get(cand.format_id, 0.5) * 0.6
            + hook_scores.get(hook_key, 0.5) * 0.4
        )
        priority = float(cand.score) + explore_w * bandit_bonus
        return (used_key_pen, dup_pen, source_tier, fmt_pen, round(max_sim, 3), -round(priority, 4))

    return min(options, key=_rank_key)


def select_batch_topics(
    config: ConfigBundle,
    session: Session | None,
    n: int,
    *,
    format_override: str | None = None,
    include_live_festivals: bool = True,
    run_suffix: str | None = None,
) -> TopicPlanSummary:
    """Select `n` deduplicated, format-diverse topics obeying `topics.mix_weights`."""
    if n <= 0:
        return TopicPlanSummary(
            requested_n=n,
            mix_weights=dict(config.settings.topics.mix_weights),
        )

    suffix_base = run_suffix or datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    all_seeds = config.settings.topics.evergreen_seeds
    if not all_seeds:
        raise ValueError("settings.yaml must contain at least one evergreen_seeds entry.")

    slots = _allocate_category_slots(n, config.settings.topics.mix_weights)
    recent_refs = (
        load_recent_topic_refs(
            session,
            limit=config.settings.topics.recent_topic_window,
            include_candidates=False,
        )
        if session is not None
        else []
    )

    evergreen_seeds = [s for s in all_seeds if s.category == "evergreen"] or list(all_seeds)
    diverse_evergreen = select_diverse_batch_seeds(evergreen_seeds, len(evergreen_seeds))
    seasonal_seeds = [s for s in all_seeds if s.category == "trend_seasonal"]

    db_trends = _load_db_trend_candidates(session, category="trend_seasonal")
    pool_trends = [
        c
        for c in load_trend_pool(config)
        if c.status == "candidate" and c.category == "trend_seasonal"
    ]
    festival_trends = _collect_festival_candidates(config) if include_live_festivals else []

    bandit_fmt: dict[str, float] = {}
    bandit_hook: dict[str, float] = {}
    if session is not None and config.settings.analytics.use_optimizer_in_selection:
        bandit_fmt = get_optimizer_arm_scores(session, "format_id", sample=True)
        bandit_hook = get_optimizer_arm_scores(session, "hook_type", sample=True)

    selected: list[TopicCandidate] = []
    selected_refs: list[tuple[str, str]] = []
    used_formats: set[str] = set()
    used_keys: set[str] = set()
    used_hooks: set[str] = set()
    category_counts: dict[str, int] = {"evergreen": 0, "trend_seasonal": 0, "experiment": 0}

    plan_order: list[str] = []
    for cat in ("evergreen", "trend_seasonal", "experiment"):
        plan_order.extend([cat] * slots.get(cat, 0))

    for idx, cat in enumerate(plan_order):
        item_suffix = f"{suffix_base}_{idx:02d}"
        chosen: TopicCandidate | None = None

        if cat == "trend_seasonal":
            trend_options: list[TopicCandidate] = []
            for rec, topic_id in db_trends:
                trend_options.append(
                    _candidate_from_trend_record(
                        rec,
                        config,
                        format_override=format_override,
                        unique_suffix=item_suffix,
                        source_topic_id=topic_id,
                    )
                )
            for rec in [*pool_trends, *festival_trends]:
                trend_options.append(
                    _candidate_from_trend_record(
                        rec,
                        config,
                        format_override=format_override,
                        unique_suffix=item_suffix,
                    )
                )
            for seed in seasonal_seeds:
                trend_options.append(
                    _candidate_from_seed(
                        seed,
                        config,
                        format_override=format_override,
                        unique_suffix=item_suffix,
                        category_override="trend_seasonal",
                        source_override="seasonal_seed",
                    )
                )
            chosen = _pick_distinct_candidate(
                trend_options,
                recent_refs=recent_refs,
                selected_refs=selected_refs,
                used_formats=used_formats,
                used_keys=used_keys,
                config=config,
                bandit_format_scores=bandit_fmt,
                bandit_hook_scores=bandit_hook,
            )

        if chosen is None and cat == "experiment":
            exp_options = [
                _candidate_from_seed(
                    seed,
                    config,
                    format_override=format_override,
                    unique_suffix=item_suffix,
                    category_override="experiment",
                    hook_type_override=_pick_underexplored_hook_type(
                        session,
                        format_override or seed.format,
                        used_hooks,
                    ),
                    source_override="experiment",
                )
                for seed in diverse_evergreen
            ]
            chosen = _pick_distinct_candidate(
                exp_options,
                recent_refs=recent_refs,
                selected_refs=selected_refs,
                used_formats=used_formats,
                used_keys=used_keys,
                config=config,
            )

        if chosen is None:
            ev_options = [
                _candidate_from_seed(
                    seed,
                    config,
                    format_override=format_override,
                    unique_suffix=item_suffix,
                    category_override="evergreen",
                )
                for seed in diverse_evergreen
            ]
            chosen = _pick_distinct_candidate(
                ev_options,
                recent_refs=recent_refs,
                selected_refs=selected_refs,
                used_formats=used_formats,
                used_keys=used_keys,
                config=config,
                bandit_format_scores=bandit_fmt,
                bandit_hook_scores=bandit_hook,
            )

        assert chosen is not None
        selected.append(chosen)
        selected_refs.append((chosen.title, chosen.theme))
        used_formats.add(chosen.format_id)
        base_id = str((chosen.metadata or {}).get("seed_id") or chosen.title.lower())
        used_keys.add(base_id)
        hook_val = (chosen.metadata or {}).get("hook_type_hint")
        if isinstance(hook_val, str) and hook_val:
            used_hooks.add(hook_val)
        category_counts[chosen.category] = category_counts.get(chosen.category, 0) + 1

    return TopicPlanSummary(
        requested_n=n,
        mix_weights=dict(config.settings.topics.mix_weights),
        category_counts=category_counts,
        selected=selected,
    )


def select_mock_topic(
    config: ConfigBundle,
    topic_seed_id: str | None = None,
    format_override: str | None = None,
    unique_suffix: str | None = None,
) -> TopicCandidate:
    """Pick an evergreen seed topic from settings.yaml for a single pipeline run."""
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

    suffix = unique_suffix or datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
    candidate = _candidate_from_seed(
        chosen,
        config,
        format_override=format_override,
        unique_suffix=suffix,
    )
    logger.info("Selected topic '%s' (format=%s)", candidate.title, candidate.format_id)
    return candidate
