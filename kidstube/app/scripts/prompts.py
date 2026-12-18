"""Externalized prompt template loader and renderer (`config/prompts/*.md`)."""

from __future__ import annotations

import json
from pathlib import Path

from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import ScriptDraft, TopicCandidate
from app.scripts.parser import (
    ALLOWED_HOOK_TYPES,
    _load_default_bible_and_assets,
    get_allowed_emotions,
    get_allowed_locations,
)

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "config" / "prompts"


def _resolve_prompts_dir(config_dir: Path | None = None) -> Path:
    if config_dir is not None:
        candidate = config_dir / "prompts"
        if candidate.is_dir():
            return candidate
    return DEFAULT_PROMPTS_DIR


def load_prompt_template(name: str, config_dir: Path | None = None) -> str:
    """Load a Markdown prompt template by stem name from `config/prompts/`."""
    prompts_dir = _resolve_prompts_dir(config_dir)
    path = prompts_dir / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


_STD_SCENE_TARGET = (
    "9 to 10 scenes (Scene 1: 5-8 words; Scenes 2-10: 8-10 spoken words each, 72-94 total)"
)

FORMAT_SCENE_TARGETS: dict[str, str] = {
    "moral_mini_story": _STD_SCENE_TARGET,
    "rhyme_song": (
        "9 to 10 bouncy rhyming scenes "
        "(Scene 1: 5-8 words; Scenes 2-10: 8-10 spoken words each, 72-94 total)"
    ),
    "quiz_time": _STD_SCENE_TARGET,
    "fun_fact": _STD_SCENE_TARGET,
    "good_habits": _STD_SCENE_TARGET,
    "funny_moment": _STD_SCENE_TARGET,
    "festival_seasonal": _STD_SCENE_TARGET,
}


def build_script_prompt(
    topic: TopicCandidate,
    format_cfg: FormatConfig,
    bible: CharacterBible,
    audience: AudienceSettings,
    language: str = "en",
    feedback: str | None = None,
    variety_notes: list[str] | None = None,
    config_dir: Path | None = None,
) -> str:
    """Render the trimmed generation prompt from `system_base.md` and `{format_id}.md`."""
    base_tpl = load_prompt_template("system_base", config_dir=config_dir)
    format_tpl = load_prompt_template(format_cfg.id, config_dir=config_dir)

    cast_lines = [
        (
            f"  - `{c.id}` (**{c.name}**): {c.role}. Personality: {c.personality} "
            f'Tone: {c.voice_style.tone}. Catchphrase: "{c.catchphrase}"'
        )
        for c in bible.characters
    ]
    structure_lines = [f"  {idx}. {beat}" for idx, beat in enumerate(format_cfg.structure, start=1)]

    format_instructions = format_tpl.format(
        topic_title=topic.title,
        topic_theme=topic.theme,
        format_id=format_cfg.id,
        format_name=format_cfg.name,
        language=language,
    )

    notes = list(variety_notes or [])
    raw_meta_notes = topic.metadata.get("variety_notes") if topic.metadata else None
    if isinstance(raw_meta_notes, list):
        notes.extend(str(item) for item in raw_meta_notes if item)
    elif isinstance(raw_meta_notes, str) and raw_meta_notes.strip():
        notes.append(raw_meta_notes.strip())

    hook_hint = topic.metadata.get("hook_type_hint") if topic.metadata else None
    avoid_hooks = topic.metadata.get("avoid_hook_types") if topic.metadata else None
    avoid_set = (
        {str(h) for h in avoid_hooks if h}
        if isinstance(avoid_hooks, (list, tuple, set))
        else set()
    )
    recommended_hook_type = "curiosity_question"
    if isinstance(hook_hint, str) and hook_hint.strip() in ALLOWED_HOOK_TYPES:
        recommended_hook_type = hook_hint.strip()
    elif avoid_set:
        for cand in ALLOWED_HOOK_TYPES:
            if cand not in avoid_set:
                recommended_hook_type = cand
                break

    if recommended_hook_type != "curiosity_question" or (
        isinstance(hook_hint, str) and hook_hint.strip() == "curiosity_question"
    ):
        notes.append(f'MUST set "hook_type" to "{recommended_hook_type}" for batch variety.')

    if avoid_set:
        blocked_str = ", ".join(sorted(avoid_set))
        notes.append(f"Do NOT reuse hook_type values already used in this batch: {blocked_str}.")

    variety_block = ""
    if notes:
        bullet_notes = "\n".join(f"- {note}" for note in notes)
        variety_block = f"### Variety & Freshness Guidance\n{bullet_notes}\n"

    retry_feedback_block = ""
    if feedback and feedback.strip():
        retry_feedback_block = (
            "### Validation / Safety Feedback from Previous Attempt (MUST FIX)\n"
            f"{feedback.strip()}\n"
        )

    min_words = max(audience.min_spoken_words, format_cfg.word_count_range[0])
    max_words = min(audience.max_spoken_words, format_cfg.word_count_range[1])
    if min_words > max_words:
        min_words, max_words = audience.min_spoken_words, audience.max_spoken_words

    _def_bible, active_assets = _load_default_bible_and_assets(
        str(_resolve_prompts_dir(config_dir).parent)
    )
    allowed_speakers = ", ".join(sorted(bible.character_ids()))
    allowed_emotions = ", ".join(get_allowed_emotions(active_assets))
    allowed_locations = ", ".join(get_allowed_locations(active_assets))
    allowed_hook_types = ", ".join(ALLOWED_HOOK_TYPES)

    format_scene_target = FORMAT_SCENE_TARGETS.get(
        format_cfg.id, "9 to 12 scenes (minimum 9 scenes)"
    )

    return base_tpl.format(
        channel_name=bible.channel_name,
        language=language,
        target_age_min=audience.target_age_min,
        target_age_max=audience.target_age_max,
        reading_level=audience.reading_level,
        max_words_per_sentence=audience.max_words_per_sentence,
        min_spoken_words=min_words,
        max_spoken_words=max_words,
        min_scenes=audience.min_scenes,
        max_scenes=audience.max_scenes,
        max_hook_words=audience.max_hook_words,
        max_first_scene_words=audience.max_first_scene_words,
        min_duration_sec=format_cfg.target_duration_sec[0],
        max_duration_sec=format_cfg.target_duration_sec[1],
        format_scene_target=format_scene_target,
        cast_block="\n".join(cast_lines),
        allowed_speakers=allowed_speakers,
        allowed_emotions=allowed_emotions,
        allowed_locations=allowed_locations,
        allowed_hook_types=allowed_hook_types,
        recommended_hook_type=recommended_hook_type,
        format_id=format_cfg.id,
        format_name=format_cfg.name,
        format_description=format_cfg.description,
        format_structure="\n".join(structure_lines),
        preferred_characters=", ".join(format_cfg.preferred_characters),
        format_instructions=format_instructions.strip(),
        variety_block=variety_block,
        retry_feedback_block=retry_feedback_block,
    )


def build_safety_judge_prompt(
    script: ScriptDraft,
    bible: CharacterBible,
    audience: AudienceSettings,
    config_dir: Path | None = None,
) -> str:
    """Render the LLM safety and factuality judge prompt from `safety_judge.md`."""
    tpl = load_prompt_template("safety_judge", config_dir=config_dir)
    return tpl.format(
        channel_name=bible.channel_name,
        target_age_min=audience.target_age_min,
        target_age_max=audience.target_age_max,
        allowed_characters=", ".join(sorted(bible.character_ids())),
        script_json=json.dumps(script.model_dump(), indent=2),
    )
