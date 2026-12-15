"""Script variety, n-gram similarity guard, and hook-type diversity tracking."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Script
from app.schemas.config import CharacterBible
from app.schemas.pipeline import ScriptDraft

_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class StoredScriptRef:
    """Lightweight representation of a previously generated or stored script."""

    title: str
    format_id: str
    hook_type: str
    spoken_text: str
    characters_used: tuple[str, ...] = ()


def script_row_to_ref(row: Script) -> StoredScriptRef:
    """Convert an ORM Script row into a StoredScriptRef for variety comparisons."""
    lines = [row.hook]
    chars: list[str] = []
    for scene in row.scenes_json or []:
        if isinstance(scene, dict):
            line = str(scene.get("line", "")).strip()
            if line:
                lines.append(line)
            sid = str(scene.get("speaker_id", "")).strip()
            if sid and sid not in chars:
                chars.append(sid)
    return StoredScriptRef(
        title=row.title,
        format_id=row.format_id,
        hook_type=row.hook_type,
        spoken_text=" ".join(lines),
        characters_used=tuple(chars),
    )


def draft_to_ref(draft: ScriptDraft) -> StoredScriptRef:
    """Convert an accepted ScriptDraft into a StoredScriptRef."""
    return StoredScriptRef(
        title=draft.title,
        format_id=draft.format_id,
        hook_type=draft.hook_type,
        spoken_text=draft.all_spoken_text,
        characters_used=tuple(draft.characters_used),
    )


def load_recent_script_refs(session: Session, limit: int = 25) -> list[StoredScriptRef]:
    """Load up to `limit` recent non-rejected scripts in chronological order."""
    if limit <= 0:
        return []
    rows = session.scalars(
        select(Script)
        .where(Script.status != "rejected")
        .order_by(Script.id.desc())
        .limit(limit)
    ).all()
    return [script_row_to_ref(r) for r in reversed(rows)]


def _build_exclusion_phrases(bible: CharacterBible) -> list[str]:
    """Collect character names, IDs, and catchphrases to exclude from similarity checks."""
    phrases: set[str] = set()
    for char in bible.characters:
        phrases.add(char.name.lower())
        phrases.add(char.id.lower().replace("_", " "))
        for part in char.name.lower().split():
            if len(part) >= 4 and part != "professor":
                phrases.add(part)
        full_cp = " ".join(re.sub(r"[.!?,;:]+", " ", char.catchphrase.lower()).split())
        if full_cp:
            phrases.add(full_cp)
        for seg in re.split(r"[.!?]+", char.catchphrase.lower()):
            cleaned_seg = " ".join(re.sub(r"[,;:]+", " ", seg).split())
            if cleaned_seg:
                phrases.add(cleaned_seg)
    return sorted(phrases, key=len, reverse=True)


def strip_cast_names_and_catchphrases(text: str, bible: CharacterBible) -> str:
    """Normalize text and remove character names and catchphrases before n-gram scoring."""
    normalized = re.sub(r"[.!?,;:]+", " ", text.lower())
    normalized = " ".join(normalized.split())
    for phrase in _build_exclusion_phrases(bible):
        escaped = re.escape(phrase)
        normalized = re.sub(rf"\b{escaped}\b", " ", normalized)
    return " ".join(normalized.split())


def extract_word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """Build a set of word n-grams (falling back to shorter n-grams on very short text)."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def compute_ngram_similarity(
    text_a: str,
    text_b: str,
    bible: CharacterBible,
    n: int = 3,
) -> float:
    """Compute n-gram Jaccard similarity excluding character names and catchphrases."""
    clean_a = strip_cast_names_and_catchphrases(text_a, bible)
    clean_b = strip_cast_names_and_catchphrases(text_b, bible)
    grams_a = extract_word_ngrams(clean_a, n=n)
    grams_b = extract_word_ngrams(clean_b, n=n)
    if not grams_a or not grams_b:
        return 0.0
    union = grams_a | grams_b
    if not union:
        return 0.0
    return len(grams_a & grams_b) / len(union)


def evaluate_variety(
    draft: ScriptDraft,
    bible: CharacterBible,
    recent_scripts: Sequence[StoredScriptRef],
    similarity_threshold: float = 0.45,
    similarity_window: int = 25,
    hook_diversity_max_count: int = 3,
    hook_diversity_window: int = 10,
) -> tuple[list[tuple[str, str]], float, str | None, int]:
    """Check n-gram similarity and soft hook_type diversity against recent scripts.

    Returns:
        (tagged_errors, max_similarity, most_similar_title, hook_type_count_in_window)
        where tagged_errors is a list of `(reason_category, message)`.
    """
    errors: list[tuple[str, str]] = []
    sim_candidates = recent_scripts[-similarity_window:] if similarity_window > 0 else []

    max_sim = 0.0
    most_similar_title: str | None = None
    for ref in sim_candidates:
        sim = compute_ngram_similarity(draft.all_spoken_text, ref.spoken_text, bible, n=3)
        if sim > max_sim:
            max_sim = sim
            most_similar_title = ref.title

    if sim_candidates and max_sim >= similarity_threshold:
        errors.append(
            (
                "similarity_too_high",
                f"Script 3-gram similarity {max_sim:.2f} >= threshold {similarity_threshold:.2f} "
                f"(closest to '{most_similar_title}'). Write a distinct plot and fresh wording.",
            )
        )

    # Soft hook_type diversity rule: reject only if same hook_type appears > N times in last M
    hook_tail_len = max(hook_diversity_window - 1, 0)
    hook_window = recent_scripts[-hook_tail_len:] if hook_tail_len > 0 else []
    count_with_candidate = sum(1 for r in hook_window if r.hook_type == draft.hook_type) + 1
    if recent_scripts and count_with_candidate > hook_diversity_max_count:
        errors.append(
            (
                "hook_diversity",
                f"Hook type '{draft.hook_type}' would appear {count_with_candidate} times "
                f"in the last {hook_diversity_window} scripts (max {hook_diversity_max_count}). "
                "Use a different hook_type.",
            )
        )

    return errors, round(max_sim, 4), most_similar_title, count_with_candidate


def build_variety_notes(
    recent_scripts: Sequence[StoredScriptRef],
    hook_diversity_max_count: int = 3,
    hook_diversity_window: int = 10,
) -> list[str]:
    """Generate prompt hints encouraging fresh plots and underrepresented hook types."""
    if not recent_scripts:
        return []
    notes: list[str] = []
    recent_titles = [r.title for r in recent_scripts[-5:]]
    if recent_titles:
        notes.append(
            "Avoid repeating scenarios or wording from recent Shorts: "
            + "; ".join(f"'{t}'" for t in recent_titles)
            + "."
        )
    window = recent_scripts[-max(hook_diversity_window - 1, 1) :]
    counts = Counter(r.hook_type for r in window)
    overused = [ht for ht, cnt in counts.items() if cnt >= hook_diversity_max_count]
    if overused:
        notes.append(
            "Do NOT reuse overrepresented hook_type(s): " + ", ".join(sorted(overused)) + "."
        )
    return notes


def summarize_variety_stats(
    accepted: Sequence[StoredScriptRef],
    max_similarities: Sequence[float],
) -> dict[str, Any]:
    """Compute variety metrics for `kidstube eval-scripts` reporting."""
    hook_counts = Counter(r.hook_type for r in accepted)
    format_counts = Counter(r.format_id for r in accepted)
    char_counts: Counter[str] = Counter()
    for r in accepted:
        for cid in r.characters_used:
            char_counts[cid] += 1

    avg_max_sim = (
        round(sum(max_similarities) / len(max_similarities), 4)
        if max_similarities
        else 0.0
    )
    peak_sim = round(max(max_similarities), 4) if max_similarities else 0.0
    return {
        "accepted_scripts": len(accepted),
        "unique_hook_types": len(hook_counts),
        "hook_type_counts": dict(hook_counts),
        "unique_formats": len(format_counts),
        "format_counts": dict(format_counts),
        "character_appearances": dict(char_counts),
        "avg_max_similarity": avg_max_sim,
        "peak_similarity": peak_sim,
    }
