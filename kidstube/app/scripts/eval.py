"""Batch script evaluation runner (`kidstube eval-scripts --n 20`)."""

from __future__ import annotations

from collections import Counter

from app.core.config import ConfigBundle
from app.providers.base import LLMProvider
from app.providers.factory import build_providers
from app.safety.checker import extract_reason_category
from app.schemas.pipeline import (
    ScriptEvalItemResult,
    ScriptEvalReport,
    TopicCandidate,
)
from app.scripts.generator import ScriptRejectedError, generate_validated_script
from app.scripts.variety import StoredScriptRef, draft_to_ref, summarize_variety_stats

MOCK_EVAL_DISCLAIMER = (
    "NOTICE: Mock provider results test the pipeline (validation, retries, variety guard, "
    "and safety checks), NOT real LLM model quality."
)


def _build_eval_topics(
    config: ConfigBundle,
    n: int,
    format_override: str | None = None,
) -> list[TopicCandidate]:
    formats = config.formats.formats
    seeds = config.settings.topics.evergreen_seeds
    if format_override is not None:
        config.formats.get_format(format_override)

    topics: list[TopicCandidate] = []
    for idx in range(n):
        if format_override is not None:
            fmt = config.formats.get_format(format_override)
            variant_num = idx
        else:
            fmt = formats[idx % len(formats)]
            variant_num = idx // len(formats)

        matching_seeds = [s for s in seeds if s.format == fmt.id]
        if matching_seeds and variant_num == 0:
            seed = matching_seeds[0]
            title = seed.title
            theme = seed.theme
            seed_id = seed.id
        else:
            title = f"{fmt.name} Eval Topic #{idx + 1}"
            theme = f"Kid-friendly {fmt.name.lower()} lesson variation {variant_num + 1}"
            seed_id = f"eval_{fmt.id}_{idx + 1}"

        topics.append(
            TopicCandidate(
                topic_key=f"eval_{idx + 1:02d}_{fmt.id}_v{variant_num}",
                title=title,
                theme=theme,
                format_id=fmt.id,
                category="evergreen",
                source="eval_scripts",
                language=config.settings.channel.default_language,
                metadata={"seed_id": seed_id, "mock_variant": variant_num},
            )
        )
    return topics


def run_script_evaluation(
    config: ConfigBundle,
    n: int = 20,
    llm_provider: LLMProvider | None = None,
    format_override: str | None = None,
) -> ScriptEvalReport:
    """Evaluate N generated scripts across validation, safety, retries, and variety."""
    if n < 1:
        raise ValueError("--n must be >= 1.")

    active_llm = llm_provider or build_providers(config).llm
    is_mock = active_llm.provider_name == "mock_llm"
    notice = (
        MOCK_EVAL_DISCLAIMER
        if is_mock
        else f"Evaluation executed against LLM provider '{active_llm.provider_name}'."
    )

    topics = _build_eval_topics(config=config, n=n, format_override=format_override)
    accepted_refs: list[StoredScriptRef] = []
    max_similarities: list[float] = []
    rejection_counter: Counter[str] = Counter()
    items: list[ScriptEvalItemResult] = []
    passed_count = 0
    skipped_count = 0
    flagged_count = 0
    too_short_expanded_count = 0
    total_attempts = 0

    for idx, topic in enumerate(topics, start=1):
        try:
            outcome = generate_validated_script(
                topic=topic,
                config=config,
                llm_provider=active_llm,
                recent_scripts=accepted_refs,
                run_safety=True,
            )
            passed_count += 1
            total_attempts += outcome.attempt_number
            too_short_expanded_count += outcome.too_short_expanded_count
            if outcome.safety.flagged_for_review:
                flagged_count += 1
            for err in outcome.attempt_errors:
                rejection_counter[extract_reason_category(err)] += 1

            accepted_refs.append(draft_to_ref(outcome.draft))
            max_similarities.append(outcome.validation.max_similarity)
            items.append(
                ScriptEvalItemResult(
                    index=idx,
                    topic_key=topic.topic_key,
                    format_id=topic.format_id,
                    passed=True,
                    skipped=False,
                    attempts=outcome.attempt_number,
                    too_short_expanded=outcome.too_short_expanded_count > 0,
                    hook_type=outcome.draft.hook_type,
                    max_similarity=outcome.validation.max_similarity,
                    flagged_for_review=outcome.safety.flagged_for_review,
                    rejection_reasons=list(outcome.attempt_errors),
                    review_flags=list(outcome.safety.reasons),
                )
            )
        except ScriptRejectedError as exc:
            skipped_count += 1
            total_attempts += exc.attempts
            for err in exc.reasons:
                rejection_counter[extract_reason_category(err)] += 1
            items.append(
                ScriptEvalItemResult(
                    index=idx,
                    topic_key=topic.topic_key,
                    format_id=topic.format_id,
                    passed=False,
                    skipped=True,
                    attempts=exc.attempts,
                    rejection_reasons=list(exc.reasons),
                )
            )

    variety_stats = summarize_variety_stats(accepted_refs, max_similarities)
    variety_stats["too_short_expanded"] = too_short_expanded_count
    return ScriptEvalReport(
        provider_name=active_llm.provider_name,
        is_mock=is_mock,
        notice=notice,
        requested_n=n,
        passed_count=passed_count,
        skipped_count=skipped_count,
        pass_rate=round(passed_count / n, 4),
        avg_attempts=round(total_attempts / n, 2),
        flagged_count=flagged_count,
        too_short_expanded=too_short_expanded_count,
        rejection_reasons=dict(rejection_counter),
        variety_stats=variety_stats,
        items=items,
    )


def format_eval_report(report: ScriptEvalReport) -> str:
    """Format a human-readable summary report for `kidstube eval-scripts`."""
    lines = [
        f"=== kidstube eval-scripts (n={report.requested_n}, provider={report.provider_name}) ===",
        report.notice,
        "Pass rate:      "
        f"{report.passed_count}/{report.requested_n} ({report.pass_rate * 100:.1f}%)",
        f"Skipped topics: {report.skipped_count}",
        f"Avg attempts:   {report.avg_attempts:.2f}",
        f"Review flagged: {report.flagged_count}",
        f"Expanded short: {report.too_short_expanded} (too_short_expanded)",
        f"Rejections:     {report.rejection_reasons or {'none': 0}}",
        "Variety stats:",
        f"  - unique hook types: {report.variety_stats.get('unique_hook_types', 0)} "
        f"{report.variety_stats.get('hook_type_counts', {})}",
        f"  - unique formats:    {report.variety_stats.get('unique_formats', 0)} "
        f"{report.variety_stats.get('format_counts', {})}",
        "  - similarity:        "
        f"avg={report.variety_stats.get('avg_max_similarity', 0.0):.4f}, "
        f"peak={report.variety_stats.get('peak_similarity', 0.0):.4f}",
        f"  - characters:        {report.variety_stats.get('character_appearances', {})}",
    ]
    return "\n".join(lines)
