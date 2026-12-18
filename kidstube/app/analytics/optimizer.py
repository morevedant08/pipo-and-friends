"""Phase 6 Thompson-sampling bandit optimizer, reward scorer, and experiment evaluator."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.db.models import ContentAttribute, Experiment, Metric, OptimizerState, Upload, Video
from app.publish.youtube_auth import token_has_analytics_scope
from app.schemas.pipeline import (
    AnalyticsReportSummary,
    ExperimentRecord,
    OptimizerArmSummary,
)

_BANDIT_DIMENSIONS: tuple[str, ...] = (
    "format_id",
    "hook_type",
    "duration_bucket",
    "music_style",
    "topic_category",
)


def compute_video_reward(
    metric_rows: Sequence[Metric],
    config: ConfigBundle,
) -> tuple[float, int] | None:
    """Compute bounded `[0.0, 1.0]` Shorts performance reward or None below view floor."""
    if not metric_rows:
        return None

    total_views = sum(max(0, int(r.views)) for r in metric_rows)
    analytics_cfg = config.settings.analytics
    if total_views < analytics_cfg.min_views_for_update:
        return None

    pct_num = sum(float(r.pct_viewed) * max(1, r.views) for r in metric_rows if r.pct_viewed > 0)
    pct_den = sum(max(1, r.views) for r in metric_rows if r.pct_viewed > 0)
    avg_pct_viewed = (pct_num / pct_den) if pct_den > 0 else 0.0

    sw_num = sum(
        float(r.pct_swiped_away) * max(1, r.views)
        for r in metric_rows
        if r.pct_swiped_away > 0
    )
    sw_den = sum(max(1, r.views) for r in metric_rows if r.pct_swiped_away > 0)
    avg_swiped = (sw_num / sw_den) if sw_den > 0 else None

    total_shares = sum(max(0, int(r.shares)) for r in metric_rows)
    subs_rows = [float(r.subs_gained_per_1k) for r in metric_rows if r.subs_gained_per_1k > 0]
    avg_subs_per_1k = sum(subs_rows) / len(subs_rows) if subs_rows else 0.0

    pct_score = min(1.0, avg_pct_viewed / max(1.0, analytics_cfg.target_pct_viewed))
    if avg_swiped is not None:
        hold_score = max(0.0, min(1.0, 1.0 - (avg_swiped / 100.0)))
    else:
        hold_score = pct_score * 0.85

    shares_per_1k = (total_shares / total_views) * 1000.0 if total_views > 0 else 0.0
    eng_score = min(1.0, (avg_subs_per_1k / 10.0) * 0.6 + (shares_per_1k / 20.0) * 0.4)
    views_score = min(
        1.0,
        math.log1p(total_views) / math.log1p(max(10, analytics_cfg.views_baseline_scale)),
    )

    weights = analytics_cfg.reward_weights
    w_sum = weights.pct_viewed + weights.hook_hold + weights.engagement + weights.views_bonus
    if w_sum <= 0.0:
        return round(pct_score, 4), total_views

    reward = (
        weights.pct_viewed * pct_score
        + weights.hook_hold * hold_score
        + weights.engagement * eng_score
        + weights.views_bonus * views_score
    ) / w_sum
    return round(max(0.0, min(1.0, reward)), 4), total_views


def _collect_video_rewards(
    session: Session,
    config: ConfigBundle,
) -> list[tuple[Video, ContentAttribute, float, int]]:
    """Gather `(Video, ContentAttribute, reward, views)` for qualifying measured videos."""
    attrs = session.scalars(select(ContentAttribute)).all()
    out: list[tuple[Video, ContentAttribute, float, int]] = []
    for attr in attrs:
        video = session.get(Video, attr.video_id)
        if video is None:
            continue
        metrics = session.scalars(select(Metric).where(Metric.video_id == video.id)).all()
        computed = compute_video_reward(metrics, config)
        if computed is None:
            continue
        reward, views = computed
        out.append((video, attr, reward, views))
    return out


def sync_optimizer_state(
    session: Session,
    config: ConfigBundle,
) -> list[OptimizerArmSummary]:
    """Recompute Beta-Bernoulli `optimizer_state` posteriors idempotently from metrics."""
    reward_rows = _collect_video_rewards(session, config)

    # Aggregate reward sums and pull counts per (attribute_type, variant)
    accum: dict[str, dict[str, Any]] = {}
    for _video, attr, reward, _views in reward_rows:
        attr_values = {
            "format_id": attr.format_id,
            "hook_type": attr.hook_type,
            "duration_bucket": attr.duration_bucket,
            "music_style": attr.music_style,
            "topic_category": attr.topic_category,
        }
        for attr_type, variant in attr_values.items():
            clean_var = str(variant or "").strip()
            if not clean_var:
                continue
            arm_key = f"{attr_type}:{clean_var}"
            bucket = accum.setdefault(
                arm_key,
                {
                    "attribute_type": attr_type,
                    "pulls": 0,
                    "reward_sum": 0.0,
                },
            )
            bucket["pulls"] += 1
            bucket["reward_sum"] += reward

    now = datetime.now(UTC)
    existing_arms = {arm.arm_key: arm for arm in session.scalars(select(OptimizerState)).all()}

    for arm_key, existing in existing_arms.items():
        if arm_key not in accum:
            existing.alpha = 1.0
            existing.beta = 1.0
            existing.pulls = 0
            existing.reward_sum = 0.0
            existing.updated_at = now

    for arm_key, stats in accum.items():
        pulls = int(stats["pulls"])
        reward_sum = float(stats["reward_sum"])
        alpha = round(1.0 + reward_sum, 4)
        beta = round(1.0 + max(0.0, float(pulls) - reward_sum), 4)
        arm = existing_arms.get(arm_key)
        if arm is None:
            arm = OptimizerState(
                arm_key=arm_key,
                attribute_type=str(stats["attribute_type"]),
                alpha=alpha,
                beta=beta,
                pulls=pulls,
                reward_sum=round(reward_sum, 4),
                last_pulled_at=now,
                updated_at=now,
            )
            session.add(arm)
        else:
            arm.alpha = alpha
            arm.beta = beta
            arm.pulls = pulls
            arm.reward_sum = round(reward_sum, 4)
            arm.last_pulled_at = now
            arm.updated_at = now

    session.commit()
    return list_optimizer_arms(session)


def list_optimizer_arms(session: Session) -> list[OptimizerArmSummary]:
    """Return all learned OptimizerState arms ordered by posterior mean descending."""
    arms = session.scalars(select(OptimizerState)).all()
    summaries: list[OptimizerArmSummary] = []
    for arm in arms:
        variant = arm.arm_key.split(":", 1)[1] if ":" in arm.arm_key else arm.arm_key
        denom = max(1e-6, float(arm.alpha) + float(arm.beta))
        summaries.append(
            OptimizerArmSummary(
                arm_key=arm.arm_key,
                attribute_type=arm.attribute_type,
                variant=variant,
                alpha=round(float(arm.alpha), 4),
                beta=round(float(arm.beta), 4),
                pulls=int(arm.pulls),
                reward_sum=round(float(arm.reward_sum), 4),
                mean_reward=round(float(arm.alpha) / denom, 4),
            )
        )
    summaries.sort(key=lambda a: (a.pulls == 0, -a.mean_reward, -a.pulls, a.arm_key))
    return summaries


def get_optimizer_arm_scores(
    session: Session,
    attribute_type: str,
    *,
    sample: bool = True,
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Return Thompson-sampled Beta draws (or posterior means) per variant of `attribute_type`."""
    arms = session.scalars(
        select(OptimizerState)
        .where(OptimizerState.attribute_type == attribute_type)
        .where(OptimizerState.pulls > 0)
    ).all()
    if not arms:
        return {}
    generator = rng or random.Random()
    scores: dict[str, float] = {}
    for arm in arms:
        variant = arm.arm_key.split(":", 1)[1] if ":" in arm.arm_key else arm.arm_key
        alpha = max(0.01, float(arm.alpha))
        beta = max(0.01, float(arm.beta))
        val = generator.betavariate(alpha, beta) if sample else (alpha / (alpha + beta))
        scores[variant] = round(val, 4)
    return scores


def create_experiment(
    session: Session,
    *,
    name: str,
    hypothesis: str,
    attribute_key: str,
    variant_a: str,
    variant_b: str,
) -> ExperimentRecord:
    """Register a new A/B experiment comparing two variants of an attribute key."""
    if attribute_key not in _BANDIT_DIMENSIONS:
        raise ValueError(
            f"Unsupported attribute_key '{attribute_key}'. Allowed: {', '.join(_BANDIT_DIMENSIONS)}"
        )
    clean_name = " ".join(name.strip().split())
    if not clean_name or variant_a.strip() == variant_b.strip():
        raise ValueError("Experiment requires a non-empty name and two distinct variants.")
    existing = session.scalar(select(Experiment).where(Experiment.name == clean_name))
    if existing is not None:
        raise ValueError(f"Experiment '{clean_name}' already exists.")
    exp = Experiment(
        name=clean_name,
        hypothesis=hypothesis.strip() or f"Compare {variant_a} vs {variant_b}",
        attribute_key=attribute_key,
        variant_a=variant_a.strip(),
        variant_b=variant_b.strip(),
        status="active",
        winner=None,
    )
    session.add(exp)
    session.commit()
    session.refresh(exp)
    return ExperimentRecord(
        id=exp.id,
        name=exp.name,
        hypothesis=exp.hypothesis,
        attribute_key=exp.attribute_key,
        variant_a=exp.variant_a,
        variant_b=exp.variant_b,
        status=exp.status,
        winner=exp.winner,
    )


def evaluate_experiments(session: Session, config: ConfigBundle) -> list[ExperimentRecord]:
    """Compute per-variant reward statistics on experiments and declare winners when ready."""
    reward_rows = _collect_video_rewards(session, config)
    experiments = session.scalars(select(Experiment).order_by(Experiment.id.desc())).all()
    min_samples = config.settings.analytics.experiment_min_samples
    min_uplift = config.settings.analytics.experiment_min_uplift
    records: list[ExperimentRecord] = []

    for exp in experiments:
        rewards_a: list[float] = []
        rewards_b: list[float] = []
        for _video, attr, reward, _views in reward_rows:
            val = str(getattr(attr, exp.attribute_key, "") or "")
            if val == exp.variant_a:
                rewards_a.append(reward)
            elif val == exp.variant_b:
                rewards_b.append(reward)

        mean_a = round(sum(rewards_a) / len(rewards_a), 4) if rewards_a else 0.0
        mean_b = round(sum(rewards_b) / len(rewards_b), 4) if rewards_b else 0.0
        if (
            exp.status == "active"
            and len(rewards_a) >= min_samples
            and len(rewards_b) >= min_samples
            and abs(mean_a - mean_b) >= min_uplift
        ):
            exp.winner = exp.variant_a if mean_a > mean_b else exp.variant_b
            exp.status = "completed"
            exp.completed_at = datetime.now(UTC)

        records.append(
            ExperimentRecord(
                id=exp.id,
                name=exp.name,
                hypothesis=exp.hypothesis,
                attribute_key=exp.attribute_key,
                variant_a=exp.variant_a,
                variant_b=exp.variant_b,
                status=exp.status,
                winner=exp.winner,
                variant_a_pulls=len(rewards_a),
                variant_a_mean=mean_a,
                variant_b_pulls=len(rewards_b),
                variant_b_mean=mean_b,
            )
        )
    session.commit()
    return records


def build_analytics_report(session: Session, config: ConfigBundle) -> AnalyticsReportSummary:
    """Assemble full performance report, optimizer posteriors, and experiment standings."""
    uploads = session.scalars(select(Upload)).all()
    uploaded_rows = [u for u in uploads if (u.youtube_video_id or u.external_video_id)]
    metric_rows = session.scalars(select(Metric)).all()

    total_views = sum(max(0, int(r.views)) for r in metric_rows)
    pct_rows = [r for r in metric_rows if r.pct_viewed > 0]
    sw_rows = [r for r in metric_rows if r.pct_swiped_away > 0]
    avg_pct = (
        round(
            sum(r.pct_viewed * max(1, r.views) for r in pct_rows)
            / sum(max(1, r.views) for r in pct_rows),
            2,
        )
        if pct_rows
        else 0.0
    )
    avg_swiped = (
        round(
            sum(r.pct_swiped_away * max(1, r.views) for r in sw_rows)
            / sum(max(1, r.views) for r in sw_rows),
            2,
        )
        if sw_rows
        else 0.0
    )

    video_stats: list[dict[str, Any]] = []
    seen_vids: set[int] = set()
    for up in uploaded_rows:
        if up.video_id in seen_vids:
            continue
        seen_vids.add(up.video_id)
        vid = session.get(Video, up.video_id)
        if vid is None:
            continue
        attr = session.scalar(select(ContentAttribute).where(ContentAttribute.video_id == vid.id))
        v_metrics = [m for m in metric_rows if m.video_id == vid.id]
        v_views = sum(max(0, int(m.views)) for m in v_metrics)
        v_pct = (
            round(
                sum(m.pct_viewed * max(1, m.views) for m in v_metrics if m.pct_viewed > 0)
                / max(1, sum(max(1, m.views) for m in v_metrics if m.pct_viewed > 0)),
                2,
            )
            if any(m.pct_viewed > 0 for m in v_metrics)
            else 0.0
        )
        v_sw = (
            round(
                sum(m.pct_swiped_away * max(1, m.views) for m in v_metrics if m.pct_swiped_away > 0)
                / max(1, sum(max(1, m.views) for m in v_metrics if m.pct_swiped_away > 0)),
                2,
            )
            if any(m.pct_swiped_away > 0 for m in v_metrics)
            else 0.0
        )
        computed = compute_video_reward(v_metrics, config)
        video_stats.append(
            {
                "video_id": vid.id,
                "youtube_video_id": up.youtube_video_id or up.external_video_id,
                "url": up.url,
                "title": vid.title,
                "format_id": vid.format_id,
                "hook_type": attr.hook_type if attr else "",
                "music_style": attr.music_style if attr else "",
                "privacy_status": up.privacy_status,
                "views": v_views,
                "pct_viewed": v_pct,
                "pct_swiped_away": v_sw,
                "reward": computed[0] if computed is not None else None,
            }
        )
    video_stats.sort(key=lambda item: (-int(item["views"]), -int(item["video_id"])))

    return AnalyticsReportSummary(
        total_uploaded_videos=len(seen_vids),
        total_metric_rows=len(metric_rows),
        total_views=total_views,
        avg_pct_viewed=avg_pct,
        avg_pct_swiped_away=avg_swiped,
        analytics_scope_granted=token_has_analytics_scope(config),
        top_videos=video_stats,
        arms=list_optimizer_arms(session),
        experiments=evaluate_experiments(session, config),
    )
