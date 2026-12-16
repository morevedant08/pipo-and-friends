"""Tolerant LLM JSON parsing, normalization, and deterministic render-field assignment."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.schemas.config import AssetsConfig, CharacterBible
from app.schemas.pipeline import SafetyJudgeVerdict, SceneLine, ScriptDraft

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_SECRET_REDACT_RE = re.compile(
    r"(KGAT_[A-Za-z0-9._-]+|hf_[A-Za-z0-9]+|gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|"
    r"AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9\-_]{16,})"
)

ALLOWED_HOOK_TYPES: tuple[str, ...] = (
    "curiosity_question",
    "conflict_hook",
    "riddle_quiz",
    "mystery_giggle",
    "action_challenge",
    "singalong_hook",
    "festive_wonder",
)

ALLOWED_EMOTIONS: tuple[str, ...] = (
    "happy",
    "sad",
    "surprised",
    "talking",
    "walking",
    "naughty_grin",
)

ALLOWED_LOCATIONS: tuple[str, ...] = (
    "garden",
    "kitchen",
    "playground",
    "classroom",
    "night_sky",
    "playroom",
    "festive_courtyard",
)

MOTION_EFFECT_CYCLE: tuple[str, ...] = ("zoom_in", "pan_left", "pan_right", "bounce")

_RENDER_ONLY_SCENE_KEYS = {
    "motion_effect",
    "scale",
    "position",
    "flip",
    "flip_horizontal",
    "transition",
    "camera",
    "zoom",
    "rotation",
}

_MOTION_SYNONYMS = {
    "zoom": "zoom_in",
    "zoom_in": "zoom_in",
    "zoomin": "zoom_in",
    "zoom_out": "zoom_in",
    "push_in": "zoom_in",
    "pan_left": "pan_left",
    "panleft": "pan_left",
    "left": "pan_left",
    "slide_left": "pan_left",
    "pan_right": "pan_right",
    "panright": "pan_right",
    "right": "pan_right",
    "slide_right": "pan_right",
    "bounce": "bounce",
    "hop": "bounce",
    "bob": "bounce",
    "shake": "bounce",
    "none": "zoom_in",
    "static": "zoom_in",
    "null": "zoom_in",
    "": "zoom_in",
}

_HOOK_SYNONYMS = {
    "curiosity_question": "curiosity_question",
    "curiosity": "curiosity_question",
    "question": "curiosity_question",
    "why_question": "curiosity_question",
    "conflict_hook": "conflict_hook",
    "conflict": "conflict_hook",
    "problem": "conflict_hook",
    "riddle_quiz": "riddle_quiz",
    "riddle": "riddle_quiz",
    "quiz": "riddle_quiz",
    "quiz_hook": "riddle_quiz",
    "mystery_giggle": "mystery_giggle",
    "mystery": "mystery_giggle",
    "giggle": "mystery_giggle",
    "funny": "mystery_giggle",
    "funny_moment": "mystery_giggle",
    "humor": "mystery_giggle",
    "action_challenge": "action_challenge",
    "action": "action_challenge",
    "challenge": "action_challenge",
    "singalong_hook": "singalong_hook",
    "singalong": "singalong_hook",
    "sing_along": "singalong_hook",
    "song": "singalong_hook",
    "rhyme": "singalong_hook",
    "festive_wonder": "festive_wonder",
    "festive": "festive_wonder",
    "wonder": "festive_wonder",
    "celebration": "festive_wonder",
}

_EMOTION_SYNONYMS = {
    "happy": "happy",
    "cheerful": "happy",
    "joyful": "happy",
    "joy": "happy",
    "excited": "happy",
    "smile": "happy",
    "smiling": "happy",
    "laughing": "happy",
    "playful": "happy",
    "proud": "happy",
    "friendly": "happy",
    "warm": "happy",
    "gentle": "happy",
    "sad": "sad",
    "worried": "sad",
    "sorry": "sad",
    "apologetic": "sad",
    "upset": "sad",
    "shy": "sad",
    "droopy": "sad",
    "disappointed": "sad",
    "surprised": "surprised",
    "amazed": "surprised",
    "shocked": "surprised",
    "curious": "surprised",
    "curiosity": "surprised",
    "wonder": "surprised",
    "wow": "surprised",
    "gasping": "surprised",
    "wide_eyed": "surprised",
    "talking": "talking",
    "speaking": "talking",
    "explaining": "talking",
    "asking": "talking",
    "thinking": "talking",
    "teaching": "talking",
    "wise": "talking",
    "neutral": "talking",
    "calm": "talking",
    "singing": "talking",
    "walking": "walking",
    "running": "walking",
    "hopping": "walking",
    "tiptoeing": "walking",
    "stepping": "walking",
    "skipping": "walking",
    "dancing": "walking",
    "moving": "walking",
    "naughty_grin": "naughty_grin",
    "naughty": "naughty_grin",
    "mischievous": "naughty_grin",
    "mischief": "naughty_grin",
    "cheeky": "naughty_grin",
    "sneaky": "naughty_grin",
    "grumpy": "naughty_grin",
    "frowning": "naughty_grin",
    "smirking": "naughty_grin",
}

_LOCATION_SYNONYMS = {
    "garden": "garden",
    "meadow": "garden",
    "yard": "garden",
    "backyard": "garden",
    "park": "garden",
    "forest": "garden",
    "outdoors": "garden",
    "outside": "garden",
    "trees": "garden",
    "kitchen": "kitchen",
    "bakery": "kitchen",
    "dining_room": "kitchen",
    "table": "kitchen",
    "playground": "playground",
    "schoolyard": "playground",
    "swings": "playground",
    "slide": "playground",
    "field": "playground",
    "classroom": "classroom",
    "school": "classroom",
    "treehouse": "classroom",
    "study": "classroom",
    "library": "classroom",
    "night_sky": "night_sky",
    "night": "night_sky",
    "nightsky": "night_sky",
    "stars": "night_sky",
    "starry_sky": "night_sky",
    "sky": "night_sky",
    "moonlight": "night_sky",
    "twilight": "night_sky",
    "evening": "night_sky",
    "playroom": "playroom",
    "play_room": "playroom",
    "bedroom": "playroom",
    "living_room": "playroom",
    "room": "playroom",
    "toy_room": "playroom",
    "indoors": "playroom",
    "inside": "playroom",
    "festive_courtyard": "festive_courtyard",
    "courtyard": "festive_courtyard",
    "festival": "festive_courtyard",
    "celebration": "festive_courtyard",
    "party": "festive_courtyard",
    "lanterns": "festive_courtyard",
}


class ScriptParseError(ValueError):
    """Raised when raw LLM script output cannot be parsed or normalized."""

    def __init__(self, message: str, raw_text: str = "", errors: list[str] | None = None) -> None:
        self.raw_text = raw_text
        self.errors = list(errors or [message])
        super().__init__(message)


def redact_secrets(text: str) -> str:
    """Scrub API/Git tokens from raw outputs before saving failure debug files or logs."""
    cleaned = _SECRET_REDACT_RE.sub("***REDACTED***", text)
    for env_key in (
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "KAGGLE_API_TOKEN",
        "KAGGLE_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ELEVENLABS_API_KEY",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            cleaned = cleaned.replace(val, "***REDACTED***")
    return cleaned


def _slug_norm(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def strip_code_fences(raw_text: str) -> str:
    """Strip markdown code fences if present, keeping the fenced body."""
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def strip_trailing_commas(json_text: str) -> str:
    """Remove trailing commas before `}` or `]` outside quoted JSON strings."""
    out: list[str] = []
    in_string = False
    escaped = False
    length = len(json_text)
    idx = 0
    while idx < length:
        ch = json_text[idx]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            idx += 1
            continue

        if ch == ",":
            lookahead = idx + 1
            while lookahead < length and json_text[lookahead].isspace():
                lookahead += 1
            if lookahead < length and json_text[lookahead] in {"}", "]"}:
                idx += 1
                continue

        out.append(ch)
        idx += 1
    return "".join(out)


def extract_json_object(raw_text: str) -> str:
    """Extract the outermost JSON object from raw LLM output."""
    cleaned = strip_code_fences(raw_text)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    if start == -1:
        raise ScriptParseError(
            "LLM output did not contain a JSON object ('{...}').",
            raw_text=raw_text,
        )

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1]

    raise ScriptParseError(
        "LLM output contained an unclosed JSON object ('{...').",
        raw_text=raw_text,
    )


@lru_cache(maxsize=4)
def _load_default_bible_and_assets(
    config_dir_str: str | None,
) -> tuple[CharacterBible, AssetsConfig]:
    pkg_config = Path(__file__).resolve().parents[2] / "config"
    cfg_dir = Path(config_dir_str) if config_dir_str else pkg_config
    bible_path = cfg_dir / "character_bible.yaml"
    if not bible_path.exists():
        bible_path = pkg_config / "character_bible.yaml"
    assets_path = cfg_dir / "assets.yaml"
    if not assets_path.exists():
        assets_path = pkg_config / "assets.yaml"

    bible = CharacterBible.model_validate(yaml.safe_load(bible_path.read_text(encoding="utf-8")))
    assets = (
        AssetsConfig.model_validate(yaml.safe_load(assets_path.read_text(encoding="utf-8")))
        if assets_path.exists()
        else AssetsConfig()
    )
    return bible, assets


def get_allowed_emotions(assets: AssetsConfig | None = None) -> tuple[str, ...]:
    if assets is not None and assets.character_poses:
        return tuple(p.id for p in assets.character_poses)
    return ALLOWED_EMOTIONS


def get_allowed_locations(assets: AssetsConfig | None = None) -> tuple[str, ...]:
    if assets is not None and assets.backgrounds:
        return tuple(b.id for b in assets.backgrounds)
    return ALLOWED_LOCATIONS


def normalize_motion_effect(raw_value: Any, scene_index: int = 0) -> str:
    """Normalize any LLM-emitted motion_effect string into an allowed render default."""
    if raw_value is None:
        return MOTION_EFFECT_CYCLE[scene_index % len(MOTION_EFFECT_CYCLE)]
    norm = _slug_norm(raw_value)
    return _MOTION_SYNONYMS.get(norm, MOTION_EFFECT_CYCLE[scene_index % len(MOTION_EFFECT_CYCLE)])


def assign_render_defaults(draft: ScriptDraft) -> ScriptDraft:
    """Assign deterministic render/layout fields (motion_effect) by code after validation."""
    updated_scenes: list[SceneLine] = []
    for idx, scene in enumerate(draft.scenes):
        if scene.emotion in {"surprised", "naughty_grin"} and idx % 2 == 1:
            motion = "bounce"
        else:
            motion = MOTION_EFFECT_CYCLE[idx % len(MOTION_EFFECT_CYCLE)]
        updated_scenes.append(
            scene.model_copy(
                update={
                    "motion_effect": motion,
                }
            )
        )
    return draft.model_copy(update={"scenes": updated_scenes})


def _resolve_speaker(
    raw_speaker: Any,
    bible: CharacterBible,
) -> tuple[str, str] | None:
    norm = _slug_norm(raw_speaker)
    if not norm:
        return None
    alias_map: dict[str, tuple[str, str]] = {}
    for ch in bible.characters:
        alias_map[_slug_norm(ch.id)] = (ch.id, ch.name)
        alias_map[_slug_norm(ch.name)] = (ch.id, ch.name)
        for token in ch.name.split():
            tok_norm = _slug_norm(token)
            if tok_norm and tok_norm not in {"professor"}:
                alias_map.setdefault(tok_norm, (ch.id, ch.name))
    alias_map["prof_hoot"] = alias_map.get("professor_hoot", ("professor_hoot", "Professor Hoot"))
    return alias_map.get(norm)


def _normalize_emotion(raw_emotion: Any, allowed_emotions: tuple[str, ...]) -> str | None:
    norm = _slug_norm(raw_emotion)
    if not norm:
        return None
    if norm in allowed_emotions:
        return norm
    mapped = _EMOTION_SYNONYMS.get(norm)
    if mapped and mapped in allowed_emotions:
        return mapped
    return None


def _normalize_location(raw_location: Any, allowed_locations: tuple[str, ...]) -> str | None:
    norm = _slug_norm(raw_location)
    if not norm:
        return None
    if norm in allowed_locations:
        return norm
    mapped = _LOCATION_SYNONYMS.get(norm)
    if mapped and mapped in allowed_locations:
        return mapped
    return None


def _normalize_hook_type(raw_hook_type: Any) -> str | None:
    norm = _slug_norm(raw_hook_type)
    if not norm:
        return "curiosity_question"
    if norm in ALLOWED_HOOK_TYPES:
        return norm
    return _HOOK_SYNONYMS.get(norm)


def parse_script_draft_json(
    raw_text: str,
    *,
    bible: CharacterBible | None = None,
    assets: AssetsConfig | None = None,
    expected_format_id: str | None = None,
    config_dir: Path | None = None,
) -> ScriptDraft:
    """Extract, strip fences/trailing commas, normalize story fields, and parse ScriptDraft."""
    default_bible, default_assets = _load_default_bible_and_assets(
        str(config_dir) if config_dir else None
    )
    active_bible = bible or default_bible
    active_assets = assets or default_assets
    allowed_emotions = get_allowed_emotions(active_assets)
    allowed_locations = get_allowed_locations(active_assets)
    allowed_speakers = sorted(active_bible.character_ids())

    json_str = extract_json_object(raw_text)
    cleaned_json = strip_trailing_commas(json_str)
    try:
        payload = json.loads(cleaned_json)
    except json.JSONDecodeError as exc:
        raise ScriptParseError(
            f"Invalid JSON from LLM: {exc.msg} at line {exc.lineno}, col {exc.colno}.",
            raw_text=raw_text,
        ) from exc

    if not isinstance(payload, dict):
        raise ScriptParseError("LLM JSON root must be a JSON object.", raw_text=raw_text)

    data = dict(payload)
    # Normalize top-level story aliases and strip render extras
    if "lesson_or_fact" not in data and "lesson" in data:
        data["lesson_or_fact"] = data.pop("lesson")
    if "format_id" not in data and "format" in data:
        data["format_id"] = data.pop("format")
    if (not data.get("format_id")) and expected_format_id:
        data["format_id"] = expected_format_id
    if not data.get("language"):
        data["language"] = "en"

    raw_tags = data.get("hashtags")
    if isinstance(raw_tags, str):
        parts = [p.strip() for p in re.split(r"[,\s]+", raw_tags) if p.strip()]
        data["hashtags"] = [p if p.startswith("#") else f"#{p}" for p in parts]
    elif isinstance(raw_tags, list):
        data["hashtags"] = [
            (str(t).strip() if str(t).strip().startswith("#") else f"#{str(t).strip()}")
            for t in raw_tags
            if str(t).strip()
        ]

    field_errors: list[str] = []

    norm_hook_type = _normalize_hook_type(data.get("hook_type"))
    if norm_hook_type is None:
        field_errors.append(
            f"hook_type: got {data.get('hook_type')!r}, expected one of: "
            + ", ".join(ALLOWED_HOOK_TYPES)
        )
    else:
        data["hook_type"] = norm_hook_type

    raw_scenes = data.get("scenes")
    normalized_scenes: list[dict[str, Any]] = []
    if isinstance(raw_scenes, list):
        for idx, raw_scene in enumerate(raw_scenes):
            if not isinstance(raw_scene, dict):
                field_errors.append(
                    f"scenes[{idx}]: got {type(raw_scene).__name__}, expected scene object"
                )
                continue

            sc = {k: v for k, v in raw_scene.items() if k not in _RENDER_ONLY_SCENE_KEYS}
            sc["scene_number"] = sc.get("scene_number") or (idx + 1)

            # Tolerantly normalize any lingering motion_effect before deterministic assignment later
            sc["motion_effect"] = normalize_motion_effect(
                raw_scene.get("motion_effect"), scene_index=idx
            )

            raw_speaker = sc.pop("speaker", None) or sc.get("speaker_id") or sc.get("speaker_name")
            resolved_char = _resolve_speaker(raw_speaker, active_bible)
            if resolved_char is None:
                field_errors.append(
                    f"scenes[{idx}].speaker: got {raw_speaker!r}, expected one of: "
                    + ", ".join(allowed_speakers)
                )
            else:
                char_id, char_name = resolved_char
                sc["speaker_id"] = char_id
                if not str(sc.get("speaker_name") or "").strip():
                    sc["speaker_name"] = char_name

            if "on_screen_caption" not in sc and "caption" in sc:
                sc["on_screen_caption"] = sc.pop("caption")

            raw_emotion = sc.get("emotion")
            if raw_emotion is None and "pose" in sc:
                raw_emotion = sc.pop("pose")
            elif raw_emotion is None and "expression" in sc:
                raw_emotion = sc.pop("expression")

            if raw_emotion is not None and str(raw_emotion).strip():
                norm_emo = _normalize_emotion(raw_emotion, allowed_emotions)
                if norm_emo is None:
                    field_errors.append(
                        f"scenes[{idx}].emotion: got {raw_emotion!r}, expected one of: "
                        + ", ".join(allowed_emotions)
                    )
                else:
                    sc["emotion"] = norm_emo
                    sc.setdefault("action_hint", norm_emo)
            else:
                # Try inferring from action_hint if provided (backwards compatibility), else default
                hint_emo = _normalize_emotion(sc.get("action_hint"), allowed_emotions)
                sc["emotion"] = hint_emo or "happy"
                sc.setdefault("action_hint", sc["emotion"])

            raw_location = sc.get("location")
            if raw_location is None and "background" in sc:
                raw_location = sc.pop("background")
            elif raw_location is None and "setting" in sc:
                raw_location = sc.pop("setting")

            if raw_location is not None and str(raw_location).strip():
                norm_loc = _normalize_location(raw_location, allowed_locations)
                if norm_loc is None:
                    field_errors.append(
                        f"scenes[{idx}].location: got {raw_location!r}, expected one of: "
                        + ", ".join(allowed_locations)
                    )
                else:
                    sc["location"] = norm_loc
            else:
                sc["location"] = "garden"

            # Synthesize visual_prompt cleanly when omitted by concise story schema
            if not str(sc.get("visual_prompt") or "").strip() and resolved_char is not None:
                profile = active_bible.get_character(sc["speaker_id"])
                sc["visual_prompt"] = (
                    f"{profile.fixed_image_prompt}, {sc['emotion']} in {sc['location']}, "
                    f"{active_bible.art_style.prompt_suffix}"
                )

            normalized_scenes.append(sc)
        data["scenes"] = normalized_scenes

    # Auto-estimate duration if omitted or invalid when estimating from spoken words
    raw_est = data.get("estimated_duration_sec")
    if raw_est is None or raw_est == "":
        hook_text = str(data.get("hook") or "")
        scene_text = " ".join(str(s.get("line") or "") for s in normalized_scenes)
        words = len(f"{hook_text} {scene_text}".split())
        data["estimated_duration_sec"] = round(max(30.0, min(60.0, words / 2.2)), 1)

    if field_errors:
        raise ScriptParseError(
            "Script JSON had invalid field value(s): " + "; ".join(field_errors),
            raw_text=raw_text,
            errors=field_errors,
        )

    try:
        draft = ScriptDraft.model_validate(data)
    except ValidationError as exc:
        issues: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"])
            got_val = err.get("input", "<missing>")
            got_repr = repr(got_val)
            if len(got_repr) > 80:
                got_repr = got_repr[:77] + "..."
            issues.append(f"{loc}: got {got_repr} ({err['msg']})")
        raise ScriptParseError(
            "Script JSON failed schema validation: " + "; ".join(issues),
            raw_text=raw_text,
            errors=issues,
        ) from exc

    return assign_render_defaults(draft)


def parse_safety_verdict_json(raw_text: str) -> SafetyJudgeVerdict:
    """Parse and Pydantic-validate a SafetyJudgeVerdict from raw LLM JSON text."""
    json_str = strip_trailing_commas(extract_json_object(raw_text))
    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid safety verdict JSON: {exc.msg}.") from exc

    try:
        return SafetyJudgeVerdict.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Safety verdict failed schema validation: {exc}") from exc
