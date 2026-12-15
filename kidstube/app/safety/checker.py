"""Phase 2 safety module: rule-based + LLM script checks and frame safety interface."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageStat

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.providers.base import LLMProvider
from app.schemas.pipeline import SafetyCheckResult, ScriptDraft, VisualAsset
from app.scripts.prompts import build_safety_judge_prompt
from app.scripts.validator import find_blocklist_matches, find_regex_matches

logger = get_logger(__name__)

_CATEGORY_PREFIX_RE = re.compile(r"^\[([a-z0-9_]+)\]\s*")


def extract_reason_category(reason: str) -> str:
    """Extract normalized category tag from a formatted reason string."""
    match = _CATEGORY_PREFIX_RE.match(reason.strip())
    if match:
        return match.group(1)
    return "other"


def _collect_script_text(script: ScriptDraft) -> str:
    parts = [
        script.title,
        script.hook,
        script.lesson_or_fact,
        script.description,
        " ".join(script.hashtags),
    ]
    for scene in script.scenes:
        parts.extend([scene.line, scene.on_screen_caption, scene.visual_prompt, scene.action_hint])
    return "\n".join(parts)


def _dedupe_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def run_phase1_script_safety_stub(script: ScriptDraft) -> SafetyCheckResult:
    """Baseline sanity check kept for backward compatibility."""
    if not script.title.strip() or not script.scenes:
        return SafetyCheckResult(
            stage="script",
            passed=False,
            flagged_for_review=True,
            reasons=["[missing_field] Script missing title or scenes."],
        )
    return SafetyCheckResult(
        stage="script",
        passed=True,
        flagged_for_review=False,
        reasons=[],
    )


def check_script_safety(
    script: ScriptDraft,
    config: ConfigBundle,
    llm_provider: LLMProvider | None = None,
    extra_review_flags: Sequence[str] = (),
) -> SafetyCheckResult:
    """Run rule-based blocklist checks and optional LLM safety judge on a script."""
    if not script.title.strip() or not script.scenes:
        return SafetyCheckResult(
            stage="script",
            passed=False,
            flagged_for_review=True,
            reasons=["[missing_field] Script missing title or scenes."],
        )

    full_text = _collect_script_text(script)
    hard_reasons: list[str] = []
    flag_reasons: list[str] = []

    rule_categories: list[tuple[str, Sequence[str]]] = [
        ("safety_violence", config.blocklist.violence),
        ("safety_fear", config.blocklist.fear),
        ("safety_insults", config.blocklist.insults),
        ("safety_adult_themes", config.blocklist.adult_themes),
        ("safety_unsafe_acts", config.blocklist.unsafe_acts),
    ]
    if config.settings.safety.block_copyrighted_terms:
        rule_categories.extend(
            [
                ("blocked_ip", config.blocklist.copyrighted_ip),
                ("blocked_brand", config.blocklist.brands),
            ]
        )

    for category, terms in rule_categories:
        hits = find_blocklist_matches(full_text, terms)
        if hits:
            hard_reasons.append(f"[{category}] Blocked terms matched: {', '.join(hits)}")

    pii_hits = find_regex_matches(full_text, config.blocklist.pii_patterns)
    if pii_hits:
        hard_reasons.append(
            f"[safety_pii] Personal data or URL pattern detected: {', '.join(pii_hits[:3])}"
        )

    for flag in extra_review_flags:
        cleaned = flag.strip()
        if cleaned:
            prefix = "" if cleaned.startswith("[") else "[factual_review] "
            flag_reasons.append(f"{prefix}{cleaned}")

    if llm_provider is not None and config.settings.safety.enable_llm_safety_judge:
        judge_prompt = build_safety_judge_prompt(
            script=script,
            bible=config.character_bible,
            audience=config.settings.audience,
            config_dir=config.config_dir,
        )
        try:
            verdict = llm_provider.judge_script_safety(
                script=script,
                bible=config.character_bible,
                audience=config.settings.audience,
                judge_prompt=judge_prompt,
            )
            if verdict.verdict == "fail":
                reasons_text = "; ".join(verdict.reasons) or "LLM judge marked script unsafe."
                hard_reasons.append(f"[safety_llm_judge] {reasons_text}")
            elif verdict.verdict == "flag":
                for reason in verdict.reasons:
                    flag_reasons.append(f"[safety_llm_flag] {reason}")
                if not verdict.reasons:
                    flag_reasons.append("[safety_llm_flag] Flagged by LLM safety judge.")
            for claim in verdict.uncertain_factual_claims:
                flag_reasons.append(f"[factual_review] Uncertain claim: {claim}")
        except ValueError as exc:
            flag_reasons.append(f"[safety_judge_parse] LLM safety judge output invalid: {exc}")

    passed = not hard_reasons
    combined_reasons = _dedupe_preserve([*hard_reasons, *flag_reasons])
    flagged = bool(combined_reasons)
    if not passed:
        logger.warning("Script '%s' failed safety check: %s", script.title, combined_reasons)
    elif flagged:
        logger.info("Script '%s' flagged for human review: %s", script.title, combined_reasons)

    return SafetyCheckResult(
        stage="script",
        passed=passed,
        flagged_for_review=flagged,
        reasons=combined_reasons,
    )


class FrameSafetyChecker(ABC):
    """Abstract interface for pre-render visual frame safety checking."""

    @abstractmethod
    def check_frames(
        self,
        title_asset: VisualAsset,
        scene_assets: Sequence[VisualAsset],
        script: ScriptDraft,
        config: ConfigBundle,
    ) -> SafetyCheckResult:
        """Inspect generated visual assets before FFmpeg rendering."""


class BasicFrameSafetyChecker(FrameSafetyChecker):
    """Rule-based frame safety checker (placeholder for a visual classifier later)."""

    def check_frames(
        self,
        title_asset: VisualAsset,
        scene_assets: Sequence[VisualAsset],
        script: ScriptDraft,
        config: ConfigBundle,
    ) -> SafetyCheckResult:
        expected_w = config.settings.render.width
        expected_h = config.settings.render.height
        reasons: list[str] = []

        safety_terms: list[tuple[str, Sequence[str]]] = [
            ("frame_safety_violence", config.blocklist.violence),
            ("frame_safety_fear", config.blocklist.fear),
            ("frame_safety_adult_themes", config.blocklist.adult_themes),
            ("frame_safety_unsafe_acts", config.blocklist.unsafe_acts),
        ]
        if config.settings.safety.block_copyrighted_terms:
            safety_terms.extend(
                [
                    ("frame_blocked_ip", config.blocklist.copyrighted_ip),
                    ("frame_blocked_brand", config.blocklist.brands),
                ]
            )

        assets = [title_asset, *scene_assets]
        for asset in assets:
            path = Path(asset.image_path)
            if not path.exists() or path.stat().st_size == 0:
                reasons.append(
                    f"[frame_missing] Scene {asset.scene_number} image missing or empty: {path}"
                )
                continue

            try:
                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                    if rgb.size != (expected_w, expected_h):
                        reasons.append(
                            f"[frame_dimensions] Scene {asset.scene_number} expected "
                            f"{expected_w}x{expected_h}, got {rgb.size[0]}x{rgb.size[1]}."
                        )
                    stat = ImageStat.Stat(rgb)
                    avg_mean = sum(stat.mean) / 3.0
                    max_stddev = max(stat.stddev)
                    if avg_mean < 10.0 or max_stddev < 2.0:
                        reasons.append(
                            f"[frame_blank_or_dark] Scene {asset.scene_number} image looks "
                            f"blank or too dark (mean={avg_mean:.1f}, stddev={max_stddev:.1f})."
                        )
            except Exception as exc:
                reasons.append(
                    f"[frame_corrupt] Failed to open scene {asset.scene_number} image: {exc}"
                )

            for cat, terms in safety_terms:
                hits = find_blocklist_matches(asset.prompt_used, terms)
                if hits:
                    reasons.append(
                        f"[{cat}] Scene {asset.scene_number} prompt matched blocked terms: "
                        + ", ".join(hits)
                    )

        passed = not reasons
        return SafetyCheckResult(
            stage="frames",
            passed=passed,
            flagged_for_review=not passed,
            reasons=_dedupe_preserve(reasons),
        )
