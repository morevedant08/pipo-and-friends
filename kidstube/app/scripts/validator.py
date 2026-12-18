"""Comprehensive Phase 2 script validation rules for ages 4-7 Shorts."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.core.config import ConfigBundle
from app.core.logging import get_logger
from app.schemas.config import AssetsConfig, CharacterBible
from app.schemas.pipeline import ScriptDraft, ScriptValidationResult, TopicCandidate
from app.scripts.parser import (
    ALLOWED_HOOK_TYPES,
    _resolve_approved_manifest_index,
    get_allowed_emotions,
    get_allowed_locations,
    map_emotion_to_pose,
    map_location_to_background,
)
from app.scripts.variety import StoredScriptRef, evaluate_variety

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_WORD_ALPHA_RE = re.compile(r"[a-zA-Z']+")
_GREETING_OPENING_RE = re.compile(
    r"^\s*(?:"
    r"hello\b"
    r"|hi(?:\s+(?:friends?|everyone|everybody|kids|there|pals?)\b|[!,.\s])"
    r"|hey(?:\s+(?:friends?|everyone|everybody|kids|there|guys|pals?)\b)"
    r"|good\s+(?:morning|afternoon|evening)\b"
    r"|welcome(?:\s+(?:back|to|friends?)\b)?"
    r"|greetings\b"
    r")",
    re.IGNORECASE,
)
_ACTION_POSE_EMOTIONS: frozenset[str] = frozenset({"surprised", "naughty_grin", "walking", "happy"})
logger = get_logger(__name__)
PROMPT_EXAMPLE_LINES: tuple[str, ...] = (
    "SAMPLE_ONLY: Wait! Polka-dot teapots hopped twice!",
    "SAMPLE_ONLY: Look, friend! Paper butterflies danced beside our cardboard rocketship!",
    "SAMPLE_ONLY: The polka-dot teapot hopped over a cardboard moon!",
    "SAMPLE_ONLY: Blue paper butterflies danced beside our cardboard rocketship!",
    "Look, Luna! My tall block tower just wobbled!",
)


def _check_no_copied_example(draft: ScriptDraft) -> list[tuple[str, str]]:
    """Reject scripts that copy format-example placeholder text verbatim."""
    norm_examples = [" ".join(phrase.lower().split()) for phrase in PROMPT_EXAMPLE_LINES]
    fields_to_check: list[tuple[str, str]] = [
        ("title", draft.title),
        ("hook", draft.hook),
        ("lesson_or_fact", draft.lesson_or_fact),
        ("description", draft.description),
    ]
    for scene in draft.scenes:
        fields_to_check.append((f"scenes[{scene.scene_number - 1}].line", scene.line))
        fields_to_check.append(
            (f"scenes[{scene.scene_number - 1}].caption", scene.on_screen_caption)
        )

    errors: list[tuple[str, str]] = []
    for field_name, text in fields_to_check:
        norm_val = " ".join(text.lower().split())
        if not norm_val:
            continue
        for example_norm, raw_phrase in zip(norm_examples, PROMPT_EXAMPLE_LINES, strict=True):
            if example_norm in norm_val:
                errors.append(
                    (
                        "copied_example",
                        f"{field_name} copied the prompt format example verbatim "
                        f"({raw_phrase!r}). Write original topic content instead.",
                    )
                )
                break
    return errors


def find_blocklist_matches(text: str, terms: Sequence[str]) -> list[str]:
    """Return blocklist terms present in `text` using case-insensitive word boundaries."""
    lowered = text.lower()
    hits: list[str] = []
    for term in terms:
        cleaned = term.strip().lower()
        if not cleaned:
            continue
        pattern = rf"(?<!\w){re.escape(cleaned)}(?!\w)"
        if re.search(pattern, lowered):
            hits.append(term)
    return hits


def find_regex_matches(text: str, patterns: Sequence[str]) -> list[str]:
    """Return regex matches found in `text` for PII or uncertain-fact checks."""
    found: list[str] = []
    for raw_pattern in patterns:
        try:
            compiled = re.compile(raw_pattern)
        except re.error:
            continue
        for match in compiled.finditer(text):
            snippet = match.group(0).strip()
            if snippet and snippet not in found:
                found.append(snippet)
    return found


def _collect_all_script_text(draft: ScriptDraft) -> str:
    parts = [
        draft.title,
        draft.hook,
        draft.lesson_or_fact,
        draft.description,
        " ".join(draft.hashtags),
    ]
    for scene in draft.scenes:
        parts.extend([scene.line, scene.on_screen_caption, scene.visual_prompt])
    return "\n".join(parts)


def _check_reading_level(
    draft: ScriptDraft,
    max_words_per_sentence: int,
    bible: CharacterBible,
) -> list[tuple[str, str]]:
    """Enforce simple, age 4-7 sentence lengths and accessible vocabulary."""
    errors: list[tuple[str, str]] = []
    sentences = [
        s.strip() for s in _SENTENCE_SPLIT_RE.split(draft.all_spoken_text) if s.strip()
    ]
    if not sentences:
        errors.append(("reading_level", "Script contains no readable sentences."))
        return errors

    sent_lengths = [len(s.split()) for s in sentences]
    avg_len = sum(sent_lengths) / len(sent_lengths)
    max_len = max(sent_lengths)

    # Keep single sentences reasonably bounded while averaging <= configured target
    hard_sentence_cap = max_words_per_sentence + 4
    if avg_len > max_words_per_sentence + 0.5:
        errors.append(
            (
                "reading_level",
                f"Average sentence length {avg_len:.1f} words exceeds ages 4-7 target "
                f"({max_words_per_sentence} words/sentence). Use shorter, simpler sentences.",
            )
        )
    if max_len > hard_sentence_cap:
        errors.append(
            (
                "reading_level",
                f"Longest sentence has {max_len} words (max {hard_sentence_cap}). "
                "Split long sentences for ages 4-7.",
            )
        )

    cast_words = {
        part.lower() for char in bible.characters for part in char.name.split()
    }
    words = [
        w.lower()
        for w in _WORD_ALPHA_RE.findall(draft.all_spoken_text)
        if w.lower() not in cast_words
    ]
    if words:
        avg_word_len = sum(len(w) for w in words) / len(words)
        long_words = [w for w in words if len(w) >= 13]
        if avg_word_len > 6.2 or len(long_words) >= 3:
            errors.append(
                (
                    "reading_level",
                    "Vocabulary appears too complex for ages 4-7 "
                    f"(avg word length {avg_word_len:.1f}, complex words={long_words[:3]}).",
                )
            )
    return errors


def _partial_catchphrase_markers(bible: CharacterBible) -> list[tuple[str, str, str]]:
    """Collect partial multi-word sub-clauses (warnings only) inside catchphrases."""
    markers: list[tuple[str, str, str]] = []
    for char in bible.characters:
        full = char.catchphrase.strip()
        full_norm = full.lower()
        for seg in re.split(r"[.!?]+", full):
            cleaned = seg.strip()
            if not cleaned or cleaned.lower() == full_norm:
                continue
            if len(re.findall(r"[a-zA-Z']+", cleaned)) >= 2:
                markers.append((char.id, char.name, cleaned))
    return markers


def _phrase_matches_text(phrase: str, text_lower: str) -> bool:
    phrase_lower = phrase.strip().lower()
    if not phrase_lower:
        return False
    if _is_multi_word_catchphrase(phrase_lower):
        core = phrase_lower.rstrip(".!?")
        return bool(re.search(rf"(?<!\w){re.escape(core)}(?!\w)", text_lower))
    if phrase_lower.endswith("!"):
        return bool(re.search(rf"(?<!\w){re.escape(phrase_lower)}", text_lower))
    return bool(re.search(rf"(?<!\w){re.escape(phrase_lower)}(?!\w)", text_lower))


def _is_multi_word_catchphrase(phrase: str) -> bool:
    return len(_WORD_ALPHA_RE.findall(phrase)) >= 2


def _check_cast_and_catchphrases(
    draft: ScriptDraft,
    bible: CharacterBible,
    assets: AssetsConfig | None = None,
    *,
    approved_poses_by_char: dict[str, tuple[str, ...]] | None = None,
    approved_backgrounds: tuple[str, ...] = (),
) -> tuple[list[tuple[str, str]], list[str]]:
    errors: list[tuple[str, str]] = []
    warnings: list[str] = []
    allowed_ids = bible.character_ids()
    allowed_emotions = get_allowed_emotions(assets)
    allowed_locations = get_allowed_locations(assets)
    partial_markers = _partial_catchphrase_markers(bible)
    manifest_poses = approved_poses_by_char or {}
    full_catchphrases: list[tuple[str, str, str]] = [
        (c.id, c.name, c.catchphrase.strip())
        for c in bible.characters
        if c.catchphrase.strip()
    ]

    for scene in draft.scenes:
        if scene.speaker_id not in allowed_ids:
            errors.append(
                (
                    "unknown_character",
                    f"scenes[{scene.scene_number - 1}].speaker_id: got '{scene.speaker_id}', "
                    f"expected one of: {', '.join(sorted(allowed_ids))}.",
                )
            )
            continue

        profile = bible.get_character(scene.speaker_id)
        speaker_name_clean = scene.speaker_name.strip().lower()
        if speaker_name_clean and speaker_name_clean != profile.name.lower():
            errors.append(
                (
                    "character_style",
                    f"scenes[{scene.scene_number - 1}].speaker_name: got '{scene.speaker_name}', "
                    f"expected '{profile.name}' for speaker '{scene.speaker_id}'.",
                )
            )

        char_approved = manifest_poses.get(scene.speaker_id, ())
        mapped_emo = map_emotion_to_pose(
            scene.emotion,
            allowed_emotions=allowed_emotions,
            approved_poses=char_approved,
            character_id=scene.speaker_id,
            scene_number=scene.scene_number,
        )
        if mapped_emo is None:
            expected_emo = char_approved or allowed_emotions
            errors.append(
                (
                    "invalid_emotion",
                    f"scenes[{scene.scene_number - 1}].emotion: got '{scene.emotion}', "
                    f"expected one of: {', '.join(expected_emo)}.",
                )
            )

        mapped_loc = map_location_to_background(
            scene.location,
            allowed_locations=allowed_locations,
            assets=assets,
            approved_backgrounds=approved_backgrounds,
            scene_number=scene.scene_number,
        )
        if mapped_loc is None:
            expected_loc = approved_backgrounds or allowed_locations
            errors.append(
                (
                    "invalid_location",
                    f"scenes[{scene.scene_number - 1}].location: got '{scene.location}', "
                    f"expected one of: {', '.join(expected_loc)}.",
                )
            )

        line_lower = scene.line.lower()
        wrong_full_owners: set[str] = set()
        for owner_id, owner_name, full_phrase in full_catchphrases:
            if owner_id == scene.speaker_id or owner_id in wrong_full_owners:
                continue
            if _phrase_matches_text(full_phrase, line_lower):
                wrong_full_owners.add(owner_id)
                if _is_multi_word_catchphrase(full_phrase):
                    errors.append(
                        (
                            "catchphrase_mismatch",
                            f"Scene {scene.scene_number} gives {owner_name}'s full catchphrase "
                            f"('{full_phrase}') to {profile.name}. "
                            "Keep catchphrases true to each character.",
                        )
                    )
                else:
                    warnings.append(
                        f"Catchphrase note: Scene {scene.scene_number} ({profile.name}) uses "
                        f"{owner_name}'s short word ('{full_phrase}')."
                    )

        for owner_id, owner_name, part_phrase in partial_markers:
            if owner_id == scene.speaker_id or owner_id in wrong_full_owners:
                continue
            if _phrase_matches_text(part_phrase, line_lower):
                warnings.append(
                    f"Partial catchphrase warning: Scene {scene.scene_number} ({profile.name}) "
                    f"echoes '{part_phrase}' ({owner_name})."
                )

    # Check FULL wrong-character catchphrases in opening hook against opening speaker
    if draft.scenes and draft.scenes[0].speaker_id in allowed_ids:
        opener_id = draft.scenes[0].speaker_id
        opener_name = bible.get_character(opener_id).name
        hook_lower = draft.hook.lower()
        hook_wrong_owners: set[str] = set()
        for owner_id, owner_name, full_phrase in full_catchphrases:
            if owner_id == opener_id or owner_id in hook_wrong_owners:
                continue
            if _phrase_matches_text(full_phrase, hook_lower):
                hook_wrong_owners.add(owner_id)
                if _is_multi_word_catchphrase(full_phrase):
                    errors.append(
                        (
                            "catchphrase_mismatch",
                            f"Opening hook uses {owner_name}'s full catchphrase ('{full_phrase}') "
                            f"while opening speaker is {opener_name}.",
                        )
                    )
                else:
                    warnings.append(
                        f"Catchphrase note: Opening hook ({opener_name}) uses "
                        f"{owner_name}'s short word ('{full_phrase}')."
                    )

    # A character may say their own catchphrase once; repeated short words ("Mine!") are warnings
    spoken_segments = [draft.hook.lower(), *[sc.line.lower() for sc in draft.scenes]]
    for _char_id, char_name, phrase in full_catchphrases:
        segment_hits = sum(1 for seg in spoken_segments if _phrase_matches_text(phrase, seg))
        if segment_hits > 1:
            if _is_multi_word_catchphrase(phrase):
                errors.append(
                    (
                        "catchphrase_repeat",
                        f"{char_name}'s catchphrase ('{phrase}') appears in {segment_hits} parts; "
                        "a character may say their catchphrase at most once per script.",
                    )
                )
            else:
                warnings.append(
                    f"Short catchphrase '{phrase}' ({char_name}) repeated {segment_hits} times."
                )

    return errors, warnings


def validate_script_draft(
    draft: ScriptDraft,
    topic: TopicCandidate,
    config: ConfigBundle,
    recent_scripts: Sequence[StoredScriptRef] = (),
) -> ScriptValidationResult:
    """Validate a ScriptDraft against Phase 2 structural, cast, IP, reading, and variety rules."""
    tagged_errors: list[tuple[str, str]] = []
    review_flags: list[str] = []

    # 1. Required metadata: title, hook in first 2s / scene 1, lesson, hashtags
    if not draft.title.strip():
        tagged_errors.append(("missing_field", "Title must not be empty."))
    if not draft.lesson_or_fact.strip():
        tagged_errors.append(("missing_field", "lesson_or_fact must be present and non-empty."))
    valid_tags = [h for h in draft.hashtags if h.strip().startswith("#") and len(h.strip()) >= 2]
    if len(valid_tags) < 2:
        tagged_errors.append(
            ("missing_field", "At least 2 valid hashtags starting with '#' are required.")
        )

    max_hook_words = config.settings.audience.max_hook_words
    max_first_scene_words = config.settings.audience.max_first_scene_words
    hook_words = draft.hook.split()
    if len(hook_words) < 2 or len(hook_words) > max_hook_words:
        tagged_errors.append(
            (
                "hook_timing",
                f"Opening hook has {len(hook_words)} words; keep between 2 and {max_hook_words} "
                "words (never a slow intro).",
            )
        )
    if _GREETING_OPENING_RE.search(draft.hook):
        tagged_errors.append(
            (
                "hook_timing",
                "Opening hook must start with a funny, surprising, or curious action line—"
                "never a greeting like 'Hello' or 'Hi friends'.",
            )
        )

    min_scenes = config.settings.audience.min_scenes
    if not draft.scenes or draft.scenes[0].scene_number != 1:
        tagged_errors.append(
            ("structure", "Scenes must start at scene_number=1 with an opening scene.")
        )
    else:
        expected_nums = list(range(1, len(draft.scenes) + 1))
        actual_nums = [s.scene_number for s in draft.scenes]
        if actual_nums != expected_nums:
            tagged_errors.append(
                (
                    "structure",
                    f"Scene numbers must be sequential 1..{len(draft.scenes)}, got {actual_nums}.",
                )
            )
        first_scene = draft.scenes[0]
        first_words = first_scene.line.split()
        if len(first_words) > max_first_scene_words:
            tagged_errors.append(
                (
                    "hook_timing",
                    f"First scene has {len(first_words)} words "
                    f"(max {max_first_scene_words} words); "
                    "keep scene 1 short, punchy, and action-packed.",
                )
            )
        if _GREETING_OPENING_RE.search(first_scene.line):
            tagged_errors.append(
                (
                    "hook_timing",
                    "First scene line must not be a greeting—start with immediate funny or "
                    "curious action.",
                )
            )
        if " ".join(first_scene.line.lower().split()) == " ".join(draft.hook.lower().split()):
            tagged_errors.append(
                (
                    "hook_timing",
                    "First scene line must NOT repeat the opening hook verbatim—advance the "
                    "story reaction right away!",
                )
            )
        if len(draft.scenes) < min_scenes:
            tagged_errors.append(
                (
                    "structure",
                    f"Script has {len(draft.scenes)} scenes; write {min_scenes}-"
                    f"{config.settings.audience.max_scenes} scenes "
                    "(Scene 1: 5-8 words; Scenes 2-10: 8-10 spoken words each).",
                )
            )

    if draft.format_id != topic.format_id:
        tagged_errors.append(
            (
                "structure",
                f"format_id: got '{draft.format_id}', expected '{topic.format_id}'.",
            )
        )
    if draft.hook_type not in ALLOWED_HOOK_TYPES:
        tagged_errors.append(
            (
                "invalid_hook_type",
                f"hook_type: got '{draft.hook_type}', expected one of: "
                f"{', '.join(ALLOWED_HOOK_TYPES)}.",
            )
        )

    # 2. Word count & duration bounds
    min_words = config.settings.audience.min_spoken_words
    max_words = config.settings.audience.max_spoken_words
    word_count = draft.spoken_word_count
    if word_count < min_words:
        shortfall = max(78, min_words + 6) - word_count
        if len(draft.scenes) >= min_scenes:
            tagged_errors.append(
                (
                    "word_count",
                    f"Spoken word count is {word_count} words "
                    f"(target range: {min_words}-{max_words} words, ideal 72-94 words). "
                    "Keep 8-10 scenes and lengthen short Scenes 2+ "
                    f"dialogue lines to 8-10 words each (need ~{shortfall}+ more words).",
                )
            )
        else:
            extra_scenes = max(1, min(6, (shortfall + 6) // 7))
            tagged_errors.append(
                (
                    "word_count",
                    f"Spoken word count is {word_count} words "
                    f"(target range: {min_words}-{max_words} words, ideal 72-94 words). "
                    f"Add {extra_scenes} scenes and write 8-10 spoken "
                    f"words per Scenes 2+ line (~{shortfall}+ more words) before the lesson.",
                )
            )
    elif word_count > max_words:
        excess = max(5, word_count - max(88, (min_words + max_words) // 2))
        tagged_errors.append(
            (
                "word_count",
                f"Spoken word count is {word_count} words (target range: {min_words}-{max_words} "
                f"words, ideal 70-95 words). Trim scenes to cut about {excess} words.",
            )
        )

    min_dur = float(config.settings.render.min_duration_sec)
    max_dur = float(config.settings.render.max_duration_sec)
    if not (min_dur <= draft.estimated_duration_sec <= max_dur):
        tagged_errors.append(
            (
                "duration",
                f"Estimated duration {draft.estimated_duration_sec}s "
                f"outside [{min_dur}, {max_dur}]s.",
            )
        )

    # 3. Reading level (ages 4-7)
    tagged_errors.extend(
        _check_reading_level(
            draft,
            max_words_per_sentence=config.settings.audience.max_words_per_sentence,
            bible=config.character_bible,
        )
    )

    # 4. Cast, story enums & catchphrases
    approved_poses_by_char, approved_backgrounds = _resolve_approved_manifest_index(
        config_dir=config.config_dir,
        assets_dir=config.assets_dir,
    )
    cast_errors, cast_warnings = _check_cast_and_catchphrases(
        draft,
        config.character_bible,
        assets=config.assets,
        approved_poses_by_char=approved_poses_by_char,
        approved_backgrounds=approved_backgrounds,
    )
    tagged_errors.extend(cast_errors)
    if draft.scenes and draft.scenes[0].emotion not in _ACTION_POSE_EMOTIONS:
        cast_warnings.append(
            f"Hook pose note: Scene 1 uses '{draft.scenes[0].emotion}'; prefer immediate action "
            "pose (surprised, naughty_grin, walking, happy)."
        )
    for warning_msg in cast_warnings:
        logger.warning("%s", warning_msg)

    raw_avoid_hooks = topic.metadata.get("avoid_hook_types") if topic.metadata else None
    if isinstance(raw_avoid_hooks, (list, tuple, set)):
        avoid_set = {str(h) for h in raw_avoid_hooks if h}
        if draft.hook_type in avoid_set:
            unused = [h for h in ALLOWED_HOOK_TYPES if h not in avoid_set]
            tagged_errors.append(
                (
                    "hook_diversity",
                    f"hook_type '{draft.hook_type}' was already used in this batch. "
                    f"Pick one of: {', '.join(unused or ALLOWED_HOOK_TYPES)}.",
                )
            )

    # 5. Copyrighted IP & brands blocklist
    if config.settings.safety.block_copyrighted_terms:
        full_text = _collect_all_script_text(draft)
        ip_hits = find_blocklist_matches(full_text, config.blocklist.copyrighted_ip)
        brand_hits = find_blocklist_matches(full_text, config.blocklist.brands)
        if ip_hits:
            tagged_errors.append(
                (
                    "blocked_ip",
                    "Copyrighted third-party IP/catchphrase detected: "
                    + ", ".join(ip_hits),
                )
            )
        if brand_hits:
            tagged_errors.append(
                (
                    "blocked_brand",
                    "Commercial brand reference detected: " + ", ".join(brand_hits),
                )
            )

    # 5b. Reject verbatim prompt example lines
    tagged_errors.extend(_check_no_copied_example(draft))

    # 6. Variety guard (excluding character names & catchphrases; soft hook_type rule)
    variety_errors, max_sim, sim_title, hook_count = evaluate_variety(
        draft=draft,
        bible=config.character_bible,
        recent_scripts=recent_scripts,
        similarity_threshold=config.settings.safety.similarity_threshold,
        similarity_window=config.settings.safety.similarity_window,
        hook_diversity_max_count=config.settings.safety.hook_diversity_max_count,
        hook_diversity_window=config.settings.safety.hook_diversity_window,
    )
    tagged_errors.extend(variety_errors)

    # 7. Flag uncertain factual claims for human review on fun_fact and quiz_time
    if draft.format_id in {"fun_fact", "quiz_time"}:
        fact_text = "\n".join(
            [draft.hook, draft.lesson_or_fact] + [s.line for s in draft.scenes]
        )
        uncertain_hits = find_regex_matches(
            fact_text, config.blocklist.uncertain_fact_patterns
        )
        if uncertain_hits:
            review_flags.append(
                f"Factual claim check ({draft.format_id}): verify assertions matching "
                + ", ".join(repr(h) for h in uncertain_hits[:4])
            )

    hard_errors = [f"[{cat}] {msg}" for cat, msg in tagged_errors]
    return ScriptValidationResult(
        passed=not hard_errors,
        hard_errors=hard_errors,
        review_flags=review_flags,
        warnings=cast_warnings,
        max_similarity=max_sim,
        similar_script_title=sim_title,
        hook_type_count_in_window=hook_count,
    )
