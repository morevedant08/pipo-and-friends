"""Phase 1 safety check stub (full validation + frame checks added in Phase 2)."""

from __future__ import annotations

from app.schemas.pipeline import SafetyCheckResult, ScriptDraft


def run_phase1_script_safety_stub(script: ScriptDraft) -> SafetyCheckResult:
    """Perform a baseline sanity check on the script in Phase 1."""
    if not script.title.strip() or not script.scenes:
        return SafetyCheckResult(
            stage="script",
            passed=False,
            flagged_for_review=True,
            reasons=["Script missing title or scenes."],
        )
    return SafetyCheckResult(
        stage="script",
        passed=True,
        flagged_for_review=False,
        reasons=[],
    )
