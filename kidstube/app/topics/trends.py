"""Phase 5 Trend Engine: safety filtering, theme conversion, scoring, dedup, and pool sync."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.db.models import Script, Topic
from app.providers.base import LLMProvider
from app.schemas.config import CharacterBible
from app.schemas.pipeline import TrendCandidateRecord, TrendRefreshSummary, TrendSignal
from app.scripts.validator import find_blocklist_matches, find_regex_matches
from app.scripts.variety import strip_cast_names_and_catchphrases
from app.topics.collectors import HttpFetcher, collect_all_trend_signals

logger = get_logger(__name__)

_TOPIC_TOKEN_RE = re.compile(r"[a-z0-9']+")
_TOPIC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "and",
        "of",
        "for",
        "in",
        "with",
        "on",
        "at",
        "is",
        "are",
        "how",
        "why",
        "what",
        "when",
        "do",
        "does",
        "kids",
        "children",
        "toddlers",
        "learn",
        "learns",
        "about",
        "story",
        "fact",
        "fun",
        "original",
        "playful",
        "lesson",
        "inspired",
        "by",
    }
)

_FORMAT_DEFAULT_HOOKS: dict[str, str] = {
    "moral_mini_story": "conflict_hook",
    "rhyme_song": "singalong_hook",
    "quiz_time": "riddle_quiz",
    "fun_fact": "curiosity_question",
    "good_habits": "action_challenge",
    "funny_moment": "mystery_giggle",
    "festival_seasonal": "festive_wonder",
}


def _normalize_topic_tokens(text: str, bible: CharacterBible) -> list[str]:
    stripped = strip_cast_names_and_catchphrases(text, bible)
    tokens: list[str] = []
    for raw in _TOPIC_TOKEN_RE.findall(stripped):
        if raw in _TOPIC_STOP_WORDS:
            continue
        stem = raw[:-1] if len(raw) > 4 and raw.endswith("s") and not raw.endswith("ss") else raw
        tokens.append(stem)
    return tokens


def _token_jaccard(toks_a: list[str], toks_b: list[str]) -> float:
    if not toks_a or not toks_b:
        return 0.0
    set_a = set(toks_a)
    set_b = set(toks_b)
    unigram = len(set_a & set_b) / len(set_a | set_b)
    bigrams_a = {(toks_a[i], toks_a[i + 1]) for i in range(len(toks_a) - 1)}
    bigrams_b = {(toks_b[i], toks_b[i + 1]) for i in range(len(toks_b) - 1)}
    if bigrams_a and bigrams_b:
        bigram = len(bigrams_a & bigrams_b) / len(bigrams_a | bigrams_b)
        return round(0.65 * unigram + 0.35 * bigram, 4)
    return round(unigram, 4)


def compute_topic_similarity(
    title_a: str,
    theme_a: str,
    title_b: str,
    theme_b: str,
    bible: CharacterBible,
) -> float:
    """Compute max normalized overlap over titles alone and combined title+theme text."""
    title_sim = _token_jaccard(
        _normalize_topic_tokens(title_a, bible),
        _normalize_topic_tokens(title_b, bible),
    )
    combined_sim = _token_jaccard(
        _normalize_topic_tokens(f"{title_a} {theme_a}", bible),
        _normalize_topic_tokens(f"{title_b} {theme_b}", bible),
    )
    return max(title_sim, combined_sim)


def _check_text_blocklists(text: str, config: ConfigBundle) -> list[str]:
    hits: list[str] = []
    rule_groups: list[tuple[str, Sequence[str]]] = [
        ("violence", config.blocklist.violence),
        ("fear", config.blocklist.fear),
        ("insults", config.blocklist.insults),
        ("adult_themes", config.blocklist.adult_themes),
        ("unsafe_acts", config.blocklist.unsafe_acts),
        ("copyrighted_ip", config.blocklist.copyrighted_ip),
        ("brands", config.blocklist.brands),
    ]
    for label, terms in rule_groups:
        matched = find_blocklist_matches(text, terms)
        if matched:
            hits.append(f"{label}:{','.join(matched)}")

    pii_hits = find_regex_matches(text, config.blocklist.pii_patterns)
    if pii_hits:
        hits.append(f"pii:{','.join(pii_hits[:2])}")
    return hits


def evaluate_signal_safety_and_relevance(
    signal: TrendSignal,
    config: ConfigBundle,
) -> tuple[bool, str | None, str | None]:
    """Filter raw trend signals for kids' safety, zero existing IP, and educational relevance.

    Returns:
        `(accepted, rejection_kind, reason)` where `rejection_kind` is `'safety'` or `'offtopic'`.
    """
    combined = f"{signal.raw_title}\n{signal.raw_description}".strip()
    if not combined:
        return False, "offtopic", "Empty trend signal"

    block_hits = _check_text_blocklists(combined, config)
    if block_hits:
        return False, "safety", f"Blocked content ({'; '.join(block_hits)})"

    news_hits = find_blocklist_matches(combined, config.trends.excluded_news_keywords)
    if news_hits:
        return False, "offtopic", f"Non-kid news/adult keyword: {', '.join(news_hits)}"

    if signal.source == "google_trends_rss":
        pos_hits = find_blocklist_matches(combined, config.trends.kids_positive_keywords)
        if not pos_hits:
            return False, "offtopic", "RSS trend lacks kids/educational relevance keyword"

    return True, None, None


def infer_format_and_hook(
    text: str,
    config: ConfigBundle,
    *,
    suggested_format: str | None = None,
) -> tuple[str, str]:
    """Map signal text or explicit hint onto an approved formats.yaml id and hook_type."""
    valid_formats = {fmt.id for fmt in config.formats.formats}
    if suggested_format and suggested_format in valid_formats:
        return suggested_format, _FORMAT_DEFAULT_HOOKS.get(suggested_format, "curiosity_question")

    for fmt_id, keywords in config.trends.format_keywords.items():
        if fmt_id in valid_formats and find_blocklist_matches(text, keywords):
            return fmt_id, _FORMAT_DEFAULT_HOOKS.get(fmt_id, "curiosity_question")

    lowered = text.lower()
    if "?" in text or lowered.startswith(("why ", "how ")):
        return "fun_fact", _FORMAT_DEFAULT_HOOKS["fun_fact"]
    return "moral_mini_story", _FORMAT_DEFAULT_HOOKS["moral_mini_story"]


def _clean_short_title(raw_title: str) -> str:
    cleaned = " ".join(raw_title.strip().split())
    cleaned = re.sub(r"\s+for\s+(?:kids|children|toddlers)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" -:|") or "Curious Storybook Discovery"
    words = cleaned.split()
    titled = " ".join(
        w if w.isupper() and len(w) <= 4 else w.capitalize() for w in words
    )
    if len(titled) > 72:
        titled = titled[:72].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return titled


def build_original_title_and_theme(
    signal: TrendSignal,
    format_id: str,
    config: ConfigBundle,
    llm_provider: LLMProvider | None = None,
) -> tuple[str, str]:
    """Convert a vetted trend signal into an original Pipo & Friends title and lesson theme."""
    if signal.source == "festival_calendar":
        title = _clean_short_title(signal.raw_title)
        theme = signal.raw_description.strip() or (
            f"Original {title} story celebrating kindness and togetherness."
        )
        return title, theme

    title = _clean_short_title(signal.raw_title)
    if llm_provider is not None and llm_provider.provider_name != "mock_llm":
        raw_input = f"{signal.raw_title}. {signal.raw_description}".strip()
        try:
            extracted = llm_provider.extract_theme(raw_input)
            cleaned_theme = " ".join(extracted.split())[:180]
            if cleaned_theme and not _check_text_blocklists(cleaned_theme, config):
                return title, cleaned_theme
        except Exception as exc:
            logger.warning("LLM extract_theme fallback used for '%s': %s", signal.raw_title, exc)

    if format_id == "quiz_time":
        theme = (
            f"Original playful kid quiz with Professor Hoot and Pipo exploring '{title}'."
        )
    elif format_id == "fun_fact":
        theme = f"Simple, joyful age 4-7 science explanation about '{title}' with Pipo and Luna."
    elif format_id == "good_habits":
        theme = f"Gentle everyday healthy habit adventure built around '{title}'."
    elif format_id == "rhyme_song":
        theme = f"Bouncy sing-along mini rhyme teaching '{title}' for young kids."
    elif format_id == "funny_moment":
        theme = f"Silly mix-up and gentle lesson with Bobo and Trixy around '{title}'."
    else:
        theme = f"Original kindness and curiosity story inspired by '{title}'."
    return title, theme


def score_trend_candidate(signal: TrendSignal, text: str, config: ConfigBundle) -> float:
    """Compute bounded [0.0, 1.0] topic priority combining source strength and kids-fit."""
    base = float(signal.signal_score)
    pos_hits = find_blocklist_matches(text, config.trends.kids_positive_keywords)
    fit_bonus = min(0.18, len(pos_hits) * 0.05)
    source_bonus = {
        "festival_calendar": 0.10,
        "youtube_suggest": 0.06,
        "google_trends_rss": 0.03,
    }.get(signal.source, 0.0)
    return round(min(1.0, max(0.1, base * 0.78 + fit_bonus + source_bonus)), 4)


def load_recent_topic_refs(
    session: Session,
    limit: int = 30,
    *,
    include_candidates: bool = True,
) -> list[tuple[str, str]]:
    """Load recent topic and script titles/themes for anti-repetition dedup."""
    refs: list[tuple[str, str]] = []
    if limit <= 0:
        return refs

    stmt = select(Topic)
    if include_candidates:
        stmt = stmt.where(Topic.status != "rejected")
    else:
        stmt = stmt.where(Topic.status == "selected")
    topics = session.scalars(stmt.order_by(Topic.id.desc()).limit(limit)).all()
    for t in topics:
        refs.append((t.title, t.theme))

    scripts = session.scalars(
        select(Script)
        .where(Script.status != "rejected")
        .order_by(Script.id.desc())
        .limit(limit)
    ).all()
    for s in scripts:
        refs.append((s.title, s.lesson_or_fact))
    return refs


def resolve_trend_pool_path(config: ConfigBundle) -> Path:
    """Return absolute path to `config/trend_pool.yaml` (or configured pool_file)."""
    raw = Path(config.settings.topics.pool_file)
    return raw if raw.is_absolute() else (config.root_dir / raw)


def load_trend_pool(config: ConfigBundle) -> list[TrendCandidateRecord]:
    """Load tracked TrendCandidateRecord list from `config/trend_pool.yaml`."""
    pool_path = resolve_trend_pool_path(config)
    if not pool_path.exists():
        return []
    data = yaml.safe_load(pool_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    raw_items = data.get("candidates") or []
    records: list[TrendCandidateRecord] = []
    for item in raw_items:
        if isinstance(item, dict):
            records.append(TrendCandidateRecord.model_validate(item))
    return records


def save_trend_pool(config: ConfigBundle, candidates: Sequence[TrendCandidateRecord]) -> Path:
    """Persist vetted trend candidates cleanly to `config/trend_pool.yaml` for Kaggle sync."""
    pool_path = resolve_trend_pool_path(config)
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(UTC).isoformat(),
        "candidates": [c.model_dump() for c in candidates],
    }
    pool_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return pool_path


def _stable_topic_key(prefix: str, title: str, format_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "topic"
    digest = hashlib.sha256(f"{prefix}:{title}:{format_id}".encode()).hexdigest()[:8]
    return f"trend_{slug}_{digest}"


def refresh_trend_candidates(
    config: ConfigBundle,
    session: Session,
    *,
    offline: bool = False,
    countries: Sequence[str] | None = None,
    fetcher: HttpFetcher | None = None,
    llm_provider: LLMProvider | None = None,
    save_pool: bool = False,
) -> TrendRefreshSummary:
    """Collect, safety-filter, convert, deduplicate, score, and persist trend candidates."""
    signals, warnings = collect_all_trend_signals(
        config,
        offline=offline,
        countries=countries,
        fetcher=fetcher,
    )

    recent_refs = load_recent_topic_refs(
        session,
        limit=config.settings.topics.recent_topic_window,
    )
    threshold = config.settings.topics.dedup_similarity_threshold
    accepted: list[TrendCandidateRecord] = []
    accepted_refs: list[tuple[str, str]] = []
    rejected_safety = 0
    rejected_offtopic = 0
    deduplicated = 0

    for sig in signals:
        ok, kind, reason = evaluate_signal_safety_and_relevance(sig, config)
        if not ok:
            if kind == "safety":
                rejected_safety += 1
            else:
                rejected_offtopic += 1
            logger.debug("Filtered trend signal '%s' (%s): %s", sig.raw_title, kind, reason)
            continue

        combined = f"{sig.raw_title} {sig.raw_description}"
        format_id, hook_type = infer_format_and_hook(
            combined,
            config,
            suggested_format=sig.suggested_format,
        )
        title, theme = build_original_title_and_theme(
            sig,
            format_id,
            config,
            llm_provider=llm_provider,
        )
        post_hits = _check_text_blocklists(f"{title} {theme}", config)
        if post_hits:
            rejected_safety += 1
            continue

        is_dup = any(
            compute_topic_similarity(title, theme, old_t, old_th, config.character_bible)
            >= threshold
            for old_t, old_th in [*recent_refs, *accepted_refs]
        )
        if is_dup:
            deduplicated += 1
            continue

        score = score_trend_candidate(sig, f"{title} {theme}", config)
        topic_key = _stable_topic_key(sig.source, title, format_id)
        rec = TrendCandidateRecord(
            topic_key=topic_key,
            title=title,
            theme=theme,
            format_id=format_id,
            category=sig.category,
            source=sig.source,
            language=config.settings.channel.default_language,
            score=score,
            status="candidate",
            metadata={
                **(sig.metadata or {}),
                "hook_type_hint": hook_type,
                "country": sig.country,
                "raw_signal": sig.raw_title[:160],
            },
        )
        accepted.append(rec)
        accepted_refs.append((title, theme))

    accepted.sort(key=lambda r: r.score, reverse=True)
    saved_to_db = 0
    for rec in accepted:
        existing = session.scalar(select(Topic).where(Topic.topic_key == rec.topic_key))
        if existing is not None:
            existing.score = rec.score
            existing.theme = rec.theme
            existing.metadata_json = rec.metadata
            if existing.status == "rejected":
                continue
        else:
            session.add(
                Topic(
                    topic_key=rec.topic_key,
                    title=rec.title,
                    theme=rec.theme,
                    format_id=rec.format_id,
                    category=rec.category,
                    source=rec.source,
                    language=rec.language,
                    score=rec.score,
                    status="candidate",
                    metadata_json=rec.metadata,
                )
            )
            saved_to_db += 1
    session.commit()

    pool_path_str: str | None = None
    if save_pool:
        pool_path = save_trend_pool(config, accepted)
        pool_path_str = str(pool_path)

    return TrendRefreshSummary(
        fetched_signals=len(signals),
        accepted_candidates=len(accepted),
        rejected_safety=rejected_safety,
        rejected_offtopic=rejected_offtopic,
        deduplicated=deduplicated,
        saved_to_db=saved_to_db,
        pool_file=pool_path_str,
        warnings=warnings,
        candidates=accepted,
    )


def list_topic_records(
    session: Session,
    *,
    status_filter: str | None = None,
    category_filter: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return Topic DB rows sorted newest/highest-score first for CLI and API inspection."""
    stmt = select(Topic).order_by(Topic.score.desc(), Topic.id.desc())
    if status_filter:
        stmt = stmt.where(Topic.status == status_filter)
    if category_filter:
        stmt = stmt.where(Topic.category == category_filter)
    rows = session.scalars(stmt.limit(max(1, limit))).all()
    return [
        {
            "id": row.id,
            "topic_key": row.topic_key,
            "title": row.title,
            "theme": row.theme,
            "format_id": row.format_id,
            "category": row.category,
            "source": row.source,
            "language": row.language,
            "score": round(float(row.score), 4),
            "status": row.status,
            "metadata": row.metadata_json or {},
            "created_at": row.created_at.isoformat(),
        }
        for row in rows
    ]


def set_topic_status(session: Session, topic_id: int, status: str) -> dict[str, Any]:
    """Update a stored Topic status (`candidate` or `rejected`)."""
    if status not in {"candidate", "selected", "skipped", "rejected"}:
        raise ValueError(f"Unsupported topic status '{status}'.")
    row = session.get(Topic, topic_id)
    if row is None:
        raise ValueError(f"Topic id {topic_id} not found.")
    row.status = status
    session.commit()
    return {
        "id": row.id,
        "topic_key": row.topic_key,
        "title": row.title,
        "status": row.status,
    }


def add_manual_topic(
    config: ConfigBundle,
    session: Session,
    *,
    title: str,
    theme: str,
    format_id: str,
    category: str = "trend_seasonal",
    hook_type_hint: str | None = None,
) -> dict[str, Any]:
    """Validate against blocklists/formats and store a manual curated candidate topic."""
    config.formats.get_format(format_id)
    clean_title = " ".join(title.strip().split())
    clean_theme = " ".join(theme.strip().split())
    if not clean_title or not clean_theme:
        raise ValueError("Manual topic requires both non-empty title and theme.")
    hits = _check_text_blocklists(f"{clean_title}\n{clean_theme}", config)
    if hits:
        raise ValueError(f"Topic rejected by safety/IP blocklist: {'; '.join(hits)}")
    allowed_cat = (
        category if category in {"evergreen", "trend_seasonal", "experiment"} else "evergreen"
    )
    key = _stable_topic_key("manual", clean_title, format_id)
    row = session.scalar(select(Topic).where(Topic.topic_key == key))
    meta: dict[str, Any] = {"manual": True}
    if hook_type_hint:
        meta["hook_type_hint"] = hook_type_hint
    if row is None:
        row = Topic(
            topic_key=key,
            title=clean_title,
            theme=clean_theme,
            format_id=format_id,
            category=allowed_cat,
            source="manual_curated",
            language=config.settings.channel.default_language,
            score=0.95,
            status="candidate",
            metadata_json=meta,
        )
        session.add(row)
    else:
        row.theme = clean_theme
        row.category = allowed_cat
        row.status = "candidate"
        row.score = 0.95
        row.metadata_json = meta
    session.commit()
    session.refresh(row)
    return {
        "id": row.id,
        "topic_key": row.topic_key,
        "title": row.title,
        "format_id": row.format_id,
        "category": row.category,
        "status": row.status,
    }
