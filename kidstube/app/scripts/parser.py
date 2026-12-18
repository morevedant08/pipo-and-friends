"""Tolerant LLM JSON parsing, normalization, and deterministic render-field assignment."""

from __future__ import annotations

import difflib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.core.logging import get_logger
from app.schemas.config import AssetsConfig, CharacterBible
from app.schemas.pipeline import AssetManifest, SafetyJudgeVerdict, SceneLine, ScriptDraft

logger = get_logger(__name__)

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

CAMERA_SEQUENCES: tuple[tuple[str, ...], ...] = (
    ("zoom_in", "pan_left", "bounce", "pan_right", "zoom_out"),
    ("pan_right", "bounce", "zoom_in", "pan_left", "zoom_out"),
    ("bounce", "pan_right", "zoom_out", "pan_left", "zoom_in"),
    ("zoom_out", "pan_left", "bounce", "zoom_in", "pan_right"),
    ("pan_left", "zoom_in", "pan_right", "bounce", "zoom_out"),
    ("zoom_in", "bounce", "pan_right", "zoom_out", "pan_left"),
    ("bounce", "zoom_in", "pan_left", "zoom_out", "pan_right"),
)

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
    "zoom_out": "zoom_out",
    "zoomout": "zoom_out",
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
    "confident": "happy",
    "joyful": "happy",
    "joy": "happy",
    "joyous": "happy",
    "excited": "happy",
    "enthusiastic": "happy",
    "agreeable": "happy",
    "cooperative": "happy",
    "eager": "happy",
    "hopeful": "happy",
    "content": "happy",
    "peaceful": "happy",
    "satisfied": "happy",
    "amused": "happy",
    "delighted": "happy",
    "glad": "happy",
    "smile": "happy",
    "smiling": "happy",
    "laughing": "happy",
    "playful": "happy",
    "playfully": "happy",
    "proud": "happy",
    "proudly": "happy",
    "friendly": "happy",
    "warm": "happy",
    "warmly": "happy",
    "comforting": "happy",
    "nodding": "happy",
    "waving": "happy",
    "kindly": "happy",
    "reassured": "happy",
    "gentle": "happy",
    "kind": "happy",
    "caring": "happy",
    "helpful": "happy",
    "supportive": "happy",
    "encouraged": "happy",
    "encouraging": "happy",
    "relieved": "happy",
    "grateful": "happy",
    "thankful": "happy",
    "inspired": "happy",
    "impressed": "happy",
    "triumphant": "happy",
    "celebrating": "happy",
    "cheering": "happy",
    "clapping": "happy",
    "welcoming": "happy",
    "sad": "sad",
    "worried": "sad",
    "worriedly": "sad",
    "concerned": "sad",
    "nervous": "sad",
    "sorry": "sad",
    "apologetic": "sad",
    "upset": "sad",
    "shy": "sad",
    "timid": "sad",
    "sympathetic": "sad",
    "empathetic": "sad",
    "compassionate": "sad",
    "pitying": "sad",
    "worrying": "sad",
    "droopy": "sad",
    "disappointed": "sad",
    "sleepy": "sad",
    "tired": "sad",
    "lonely": "sad",
    "hesitant": "sad",
    "uncertain": "sad",
    "unsure": "sad",
    "doubtful": "sad",
    "embarrassed": "sad",
    "guilty": "sad",
    "remorseful": "sad",
    "humble": "sad",
    "flustered": "sad",
    "reluctant": "sad",
    "frustrated": "sad",
    "annoyed": "sad",
    "surprised": "surprised",
    "amazed": "surprised",
    "awed": "surprised",
    "wonderstruck": "surprised",
    "astonished": "surprised",
    "shocked": "surprised",
    "startled": "surprised",
    "wow": "surprised",
    "gasping": "surprised",
    "wide_eyed": "surprised",
    "confused": "surprised",
    "puzzled": "surprised",
    "mystified": "surprised",
    "bewildered": "surprised",
    "talking": "talking",
    "speaking": "talking",
    "explaining": "talking",
    "thoughtful": "talking",
    "pondering": "talking",
    "reflective": "talking",
    "understanding": "talking",
    "knowledgeable": "talking",
    "knowingly": "talking",
    "whispering": "talking",
    "informative": "talking",
    "educational": "talking",
    "studious": "talking",
    "clever": "talking",
    "focused": "talking",
    "serious": "talking",
    "patient": "talking",
    "determined": "talking",
    "reassuring": "talking",
    "curious": "talking",
    "curiously": "talking",
    "curiosity": "talking",
    "interested": "talking",
    "intrigued": "talking",
    "fascinated": "talking",
    "attentive": "talking",
    "observant": "talking",
    "thinking": "talking",
    "wondering": "talking",
    "wonder": "talking",
    "asking": "talking",
    "teaching": "talking",
    "wise": "talking",
    "neutral": "talking",
    "calm": "talking",
    "calmly": "talking",
    "listening": "talking",
    "singing": "talking",
    "chatting": "talking",
    "walking": "walking",
    "running": "walking",
    "hopping": "walking",
    "tiptoeing": "walking",
    "stepping": "walking",
    "skipping": "walking",
    "dancing": "walking",
    "moving": "walking",
    "jumping": "walking",
    "marching": "walking",
    "bouncing": "walking",
    "naughty_grin": "naughty_grin",
    "naughty": "naughty_grin",
    "giggling": "naughty_grin",
    "sneaky": "naughty_grin",
    "mischievous": "naughty_grin",
    "mischief": "naughty_grin",
    "cheeky": "naughty_grin",
    "cheekily": "naughty_grin",
    "defensive": "naughty_grin",
    "protective": "naughty_grin",
    "resisting": "naughty_grin",
    "grumpy": "naughty_grin",
    "grumbling": "naughty_grin",
    "frowning": "naughty_grin",
    "pouty": "naughty_grin",
    "pouting": "naughty_grin",
    "playfully_gruff": "naughty_grin",
    "gruff": "naughty_grin",
    "dramatic": "naughty_grin",
    "comical": "naughty_grin",
    "dramatic_cartoon_grumble": "naughty_grin",
    "sneaking": "naughty_grin",
    "smirking": "naughty_grin",
    "teasing": "naughty_grin",
    "teasingly": "naughty_grin",
    "stubborn": "naughty_grin",
    "suspicious": "naughty_grin",
    "skeptical": "naughty_grin",
    "impatient": "naughty_grin",
    "bossy": "naughty_grin",
    "smug": "naughty_grin",
    "boastful": "naughty_grin",
    "greedy": "naughty_grin",
    "silly": "naughty_grin",
}

CLOSEST_POSE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "talking": ("talking", "happy", "surprised", "walking", "sad", "naughty_grin"),
    "happy": ("happy", "talking", "surprised", "walking", "naughty_grin", "sad"),
    "sad": ("sad", "talking", "surprised", "happy", "walking", "naughty_grin"),
    "surprised": ("surprised", "happy", "talking", "naughty_grin", "walking", "sad"),
    "walking": ("walking", "happy", "talking", "surprised", "naughty_grin", "sad"),
    "naughty_grin": ("naughty_grin", "happy", "surprised", "talking", "walking", "sad"),
}

_LOCATION_SYNONYMS = {
    "garden": "garden",
    "meadow": "garden",
    "yard": "garden",
    "backyard": "garden",
    "back_yard": "garden",
    "forest": "garden",
    "woods": "garden",
    "nature": "garden",
    "outdoors": "garden",
    "outside": "garden",
    "trees": "garden",
    "grass": "garden",
    "kitchen": "kitchen",
    "bakery": "kitchen",
    "dining_room": "kitchen",
    "table": "kitchen",
    "playground": "playground",
    "park": "playground",
    "park_playground": "playground",
    "schoolyard": "playground",
    "swings": "playground",
    "slide": "playground",
    "field": "playground",
    "classroom": "classroom",
    "school": "classroom",
    "school_room": "classroom",
    "treehouse": "classroom",
    "study": "classroom",
    "library": "classroom",
    "reading_nook": "classroom",
    "night_sky": "night_sky",
    "night": "night_sky",
    "nightsky": "night_sky",
    "nighttime": "night_sky",
    "dark_sky": "night_sky",
    "stars": "night_sky",
    "starry_sky": "night_sky",
    "starry_night": "night_sky",
    "starry_night_sky": "night_sky",
    "sky": "night_sky",
    "moonlight": "night_sky",
    "moonlit_sky": "night_sky",
    "twilight": "night_sky",
    "evening": "night_sky",
    "outer_space": "night_sky",
    "playroom": "playroom",
    "play_room": "playroom",
    "art_room": "playroom",
    "toy_corner": "playroom",
    "block_corner": "playroom",
    "bedroom": "playroom",
    "living_room": "playroom",
    "livingroom": "playroom",
    "kids_room": "playroom",
    "room": "playroom",
    "toy_room": "playroom",
    "house": "playroom",
    "home": "playroom",
    "indoors": "playroom",
    "inside": "playroom",
    "festive_courtyard": "festive_courtyard",
    "courtyard": "festive_courtyard",
    "festival": "festive_courtyard",
    "celebration": "festive_courtyard",
    "party": "festive_courtyard",
    "lanterns": "festive_courtyard",
}

CLOSEST_LOCATION_FALLBACKS: dict[str, tuple[str, ...]] = {
    "garden": ("garden", "playground", "festive_courtyard", "playroom", "classroom"),
    "kitchen": ("kitchen", "playroom", "classroom", "garden", "festive_courtyard"),
    "playground": ("playground", "garden", "festive_courtyard", "playroom", "classroom"),
    "classroom": ("classroom", "playroom", "kitchen", "garden", "playground"),
    "night_sky": ("night_sky", "festive_courtyard", "garden", "playground", "playroom"),
    "playroom": ("playroom", "classroom", "kitchen", "playground", "garden"),
    "festive_courtyard": ("festive_courtyard", "garden", "playground", "night_sky", "playroom"),
}

_PROMPT_END_MARKERS = (
    "Keep style notes child-friendly.",
    "Keep style notes aligned with",
    "<<<END_FORMAT_TEMPLATE>>>",
)
_PREFILL_KEY_RE = re.compile(r'^\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:')
_REQUIRED_SCRIPT_FIELDS = ("title", "hook", "scenes", "description", "hashtags")


class ScriptParseError(ValueError):
    """Raised when raw LLM script output cannot be parsed or normalized."""

    def __init__(
        self,
        message: str,
        raw_text: str = "",
        errors: list[str] | None = None,
        *,
        truncated: bool = False,
    ) -> None:
        self.raw_text = raw_text
        self.errors = list(errors or [message])
        self.truncated = truncated
        super().__init__(message)


class ScriptTruncatedError(ScriptParseError):
    """Raised when generation hit `max_new_tokens` and produced incomplete output."""

    def __init__(
        self,
        message: str,
        raw_text: str = "",
        errors: list[str] | None = None,
    ) -> None:
        super().__init__(message, raw_text=raw_text, errors=errors, truncated=True)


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
    """Discard markdown code fence markers while preserving all blocks inside and outside."""
    cleaned = re.sub(r"```[A-Za-z0-9_-]*[ \t]*\r?\n?", "", raw_text)
    return cleaned.replace("```", "").strip()


def strip_echoed_prompt(raw_text: str) -> tuple[str, bool]:
    """Return `(completion_only, prompt_was_detected)` without ever returning prompt text."""
    for marker in ("<|im_start|>assistant", "<|assistant|>", "[/INST]"):
        pos = raw_text.rfind(marker)
        if pos != -1:
            after = raw_text[pos + len(marker) :].lstrip("\r\n")
            return after, True

    turn_match: re.Match[str] | None = None
    for match in re.finditer(r"(?m)^assistant[ \t]*\r?$", raw_text):
        turn_match = match
    if turn_match is not None:
        after = raw_text[turn_match.end() :].lstrip("\r\n")
        return after, True

    stripped_leading = raw_text.lstrip()
    looks_like_prompt = stripped_leading.startswith(
        (
            "system\nYou are ",
            "system\r\nYou are ",
            "You are writing an original ",
        )
    ) or "### Hard Creative & Safety Rules" in raw_text

    if looks_like_prompt:
        best_end = max(raw_text.rfind(marker) for marker in _PROMPT_END_MARKERS)
        if best_end != -1:
            nl_pos = raw_text.find("\n", best_end)
            if nl_pos == -1:
                return "", True
            return raw_text[nl_pos + 1 :].lstrip("\r\n"), True
        return "", True

    return raw_text, False


def _scan_balanced_json_objects(text: str) -> tuple[list[str], bool, bool]:
    """Scan `text` for all top-level balanced `{...}` spans plus unclosed/unmatched brace flags."""
    objects: list[str] = []
    depth = 0
    in_string = False
    escaped = False
    start_idx = -1
    unmatched_close = False

    for idx, ch in enumerate(text):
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
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth == 0:
                unmatched_close = True
            else:
                depth -= 1
                if depth == 0 and start_idx != -1:
                    objects.append(text[start_idx : idx + 1])
                    start_idx = -1

    has_unclosed = depth > 0
    return objects, has_unclosed, unmatched_close


def extract_all_json_objects(raw_text: str) -> tuple[list[str], bool]:
    """Find all balanced JSON objects in completion text, handling missing leading `{`."""
    cleaned = strip_code_fences(raw_text)
    if not cleaned:
        return [], False

    candidates: list[str] = []
    # If completion begins directly inside an object ("key": ...) because prefill "{" was consumed,
    # try prepending "{" so the root object balances as one candidate rather than only inner scenes.
    has_unclosed = False
    if _PREFILL_KEY_RE.match(cleaned) and not cleaned.lstrip().startswith("{"):
        pref_objs, pref_unclosed, _ = _scan_balanced_json_objects("{" + cleaned)
        candidates.extend(pref_objs)
        has_unclosed = has_unclosed or pref_unclosed

    objs, raw_unclosed, _ = _scan_balanced_json_objects(cleaned)
    for obj in objs:
        if obj not in candidates:
            candidates.append(obj)
    has_unclosed = has_unclosed or raw_unclosed
    return candidates, has_unclosed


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


def repair_missing_commas(json_text: str) -> str:
    """Insert missing commas between complete JSON tokens across lines or object boundaries."""
    out: list[str] = []
    in_string = False
    escaped = False
    last_token_char = ""
    pending_ws: list[str] = []

    def _is_value_end(token_ch: str) -> bool:
        return token_ch in {'"', "}", "]", "e", "l"} or token_ch.isdigit()

    for ch in json_text:
        if in_string:
            if pending_ws:
                out.extend(pending_ws)
                pending_ws.clear()
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
                last_token_char = '"'
            continue

        if ch.isspace():
            pending_ws.append(ch)
            continue

        ws_str = "".join(pending_ws)
        pending_ws.clear()

        if _is_value_end(last_token_char):
            # Missing comma between adjacent array objects (`}\n  {` or `}{`)
            if last_token_char == "}" and ch == "{":
                out.append(",")
            # Missing comma after a value/element before `"key"` / `{` / `[`
            elif "\n" in ws_str and ch in {'"', "{", "["}:
                out.append(",")

        out.append(ws_str)
        out.append(ch)
        last_token_char = ch
        if ch == '"':
            in_string = True

    if pending_ws:
        out.extend(pending_ws)
    return "".join(out)


def extract_json_object(raw_text: str) -> str:
    """Extract the outermost balanced JSON object (taking the last if several exist)."""
    completion, prompt_detected = strip_echoed_prompt(raw_text)
    if prompt_detected and not completion.strip():
        raise ScriptParseError(
            "LLM output contained only echoed prompt text (no model completion found).",
            raw_text=raw_text,
        )
    objects, has_unclosed = extract_all_json_objects(completion)
    if objects:
        return objects[-1]
    if has_unclosed:
        raise ScriptParseError(
            "LLM output contained an unclosed JSON object ('{...').",
            raw_text=raw_text,
        )
    raise ScriptParseError(
        "LLM output did not contain a JSON object ('{...}').",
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


def assign_camera_sequence(draft: ScriptDraft, preset_index: int = 0) -> ScriptDraft:
    """Assign varied, non-repeating camera moves across scenes using a preset rotation."""
    seq = CAMERA_SEQUENCES[preset_index % len(CAMERA_SEQUENCES)]
    updated_scenes: list[SceneLine] = []
    prev_motion: str | None = None
    for idx, scene in enumerate(draft.scenes):
        motion = seq[idx % len(seq)]
        if prev_motion == motion:
            motion = seq[(idx + 1) % len(seq)]
        prev_motion = motion
        updated_scenes.append(scene.model_copy(update={"motion_effect": motion}))
    return draft.model_copy(update={"scenes": updated_scenes})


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
    if norm in alias_map:
        return alias_map[norm]

    # Map chorus/group cues ("all", "everyone") cleanly to lead character instead of crashing JSON
    if norm in {"all", "everyone", "everybody", "friends", "kids", "both", "narrator"}:
        lead = alias_map.get("pipo") or (bible.characters[0].id, bible.characters[0].name)
        logger.warning("Mapped collective/narrator speaker %r -> '%s'.", raw_speaker, lead[0])
        return lead

    # Repair small 1-2 character typos ("boboo" -> "bobo") without accepting unrelated unknown names
    canonical_ids = [ch.id for ch in bible.characters]
    close_ids = difflib.get_close_matches(norm, canonical_ids, n=1, cutoff=0.80)
    if close_ids and close_ids[0] in alias_map:
        target = alias_map[close_ids[0]]
        logger.warning("Mapped fuzzy speaker typo %r -> '%s'.", raw_speaker, target[0])
        return target
    return None


def _resolve_approved_manifest_index(
    config_dir: Path | None,
    assets_dir: Path | None = None,
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Load approved character poses and backgrounds from `assets/manifest.json` if available."""
    pkg_root = Path(__file__).resolve().parents[2]
    resolved_cfg_dir = config_dir or (pkg_root / "config")
    target_assets_dir = assets_dir
    if target_assets_dir is None:
        settings_path = resolved_cfg_dir / "settings.yaml"
        raw_assets = "assets"
        if settings_path.exists():
            try:
                loaded_settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
                raw_assets = str(loaded_settings.get("storage", {}).get("assets_dir") or "assets")
            except Exception:
                raw_assets = "assets"
        cand = Path(raw_assets)
        base_root = resolved_cfg_dir.parent if resolved_cfg_dir.name == "config" else pkg_root
        target_assets_dir = cand if cand.is_absolute() else (base_root / cand)

    manifest_path = target_assets_dir / "manifest.json"
    if not manifest_path.exists():
        return {}, ()
    try:
        manifest = AssetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, ()

    char_poses: dict[str, list[str]] = {}
    backgrounds: list[str] = []
    for rec in manifest.assets:
        if rec.status != "approved":
            continue
        if rec.kind == "character" and rec.character_id and rec.pose:
            char_poses.setdefault(rec.character_id, []).append(rec.pose)
        elif rec.kind == "background" and rec.name:
            backgrounds.append(rec.name)

    return {k: tuple(dict.fromkeys(v)) for k, v in char_poses.items()}, tuple(
        dict.fromkeys(backgrounds)
    )


def map_emotion_to_pose(
    raw_emotion: Any,
    *,
    allowed_emotions: tuple[str, ...],
    approved_poses: tuple[str, ...] = (),
    character_id: str | None = None,
    scene_number: int | None = None,
) -> str | None:
    """Map an LLM emotion onto the closest available pose for the speaker, logging fallbacks."""
    norm = _slug_norm(raw_emotion)
    if not norm:
        return None
    target_pool = approved_poses if approved_poses else allowed_emotions

    if norm in target_pool:
        return norm

    canonical: str | None = (
        norm if norm in allowed_emotions else _EMOTION_SYNONYMS.get(norm)
    )
    if canonical is None:
        pool = [*allowed_emotions, *_EMOTION_SYNONYMS]
        close = difflib.get_close_matches(norm, pool, n=1, cutoff=0.80)
        if close:
            match = close[0]
            canonical = match if match in allowed_emotions else _EMOTION_SYNONYMS.get(match)
    if canonical is None:
        return None

    if canonical in target_pool:
        logger.warning(
            "Mapped scene%s emotion %r -> pose %r (speaker=%s).",
            f" {scene_number}" if scene_number is not None else "",
            raw_emotion,
            canonical,
            character_id or "unknown",
        )
        return canonical

    for candidate in CLOSEST_POSE_FALLBACKS.get(canonical, target_pool):
        if candidate in target_pool:
            logger.warning(
                "Mapped scene%s emotion %r (%r) -> closest approved pose %r (speaker=%s).",
                f" {scene_number}" if scene_number is not None else "",
                raw_emotion,
                canonical,
                candidate,
                character_id or "unknown",
            )
            return candidate
    return target_pool[0] if target_pool else None


def map_location_to_background(
    raw_location: Any,
    *,
    allowed_locations: tuple[str, ...],
    assets: AssetsConfig | None = None,
    approved_backgrounds: tuple[str, ...] = (),
    scene_number: int | None = None,
) -> str | None:
    """Map an LLM location onto the closest approved/allowed background, logging fallbacks."""
    norm = _slug_norm(raw_location)
    if not norm:
        return None
    target_pool = approved_backgrounds if approved_backgrounds else allowed_locations

    if norm in target_pool:
        return norm

    canonical: str | None = (
        norm if norm in allowed_locations else _LOCATION_SYNONYMS.get(norm)
    )
    if canonical is None and assets is not None and assets.backgrounds:
        raw_lower = str(raw_location).strip().lower()
        best_id: str | None = None
        best_score = 0
        for bg in assets.backgrounds:
            score = sum(1 for kw in bg.keywords if kw.lower() in raw_lower)
            if bg.id.replace("_", " ") in raw_lower:
                score += 2
            if score > best_score:
                best_score = score
                best_id = bg.id
        if best_id is not None:
            canonical = best_id

    if canonical is None:
        return None

    if canonical in target_pool:
        logger.warning(
            "Mapped scene%s location %r -> background %r.",
            f" {scene_number}" if scene_number is not None else "",
            raw_location,
            canonical,
        )
        return canonical

    for candidate in CLOSEST_LOCATION_FALLBACKS.get(canonical, target_pool):
        if candidate in target_pool:
            logger.warning(
                "Mapped scene%s location %r (%r) -> closest approved background %r.",
                f" {scene_number}" if scene_number is not None else "",
                raw_location,
                canonical,
                candidate,
            )
            return candidate
    return target_pool[0] if target_pool else None


def _normalize_emotion(raw_emotion: Any, allowed_emotions: tuple[str, ...]) -> str | None:
    return map_emotion_to_pose(raw_emotion, allowed_emotions=allowed_emotions)


def _normalize_location(raw_location: Any, allowed_locations: tuple[str, ...]) -> str | None:
    return map_location_to_background(raw_location, allowed_locations=allowed_locations)


def _normalize_hook_type(raw_hook_type: Any) -> str | None:
    norm = _slug_norm(raw_hook_type)
    if not norm:
        return "curiosity_question"
    if norm in ALLOWED_HOOK_TYPES:
        return norm
    return _HOOK_SYNONYMS.get(norm)


def _validate_script_payload_candidate(
    payload: dict[str, Any],
    *,
    raw_text: str,
    active_bible: CharacterBible,
    active_assets: AssetsConfig,
    expected_format_id: str | None,
    approved_poses_by_char: dict[str, tuple[str, ...]] | None = None,
    approved_backgrounds: tuple[str, ...] = (),
) -> tuple[ScriptDraft | None, list[str], bool]:
    """Normalize and Pydantic-validate one decoded JSON object as a full ScriptDraft."""
    allowed_emotions = get_allowed_emotions(active_assets)
    allowed_locations = get_allowed_locations(active_assets)
    allowed_speakers = sorted(active_bible.character_ids())
    char_manifest_poses = approved_poses_by_char or {}

    data = dict(payload)
    looks_like_full_script = "scenes" in data or ("title" in data and "hook" in data)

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
            if not str(sc.get("on_screen_caption") or "").strip():
                line_words = str(sc.get("line") or "").split()
                if line_words:
                    sc["on_screen_caption"] = " ".join(line_words[:4])

            raw_emotion = sc.get("emotion")
            if raw_emotion is None and "pose" in sc:
                raw_emotion = sc.pop("pose")
            elif raw_emotion is None and "expression" in sc:
                raw_emotion = sc.pop("expression")

            speaker_key = sc.get("speaker_id")
            speaker_approved = (
                char_manifest_poses.get(str(speaker_key), ()) if speaker_key else ()
            )
            if raw_emotion is not None and str(raw_emotion).strip():
                norm_emo = map_emotion_to_pose(
                    raw_emotion,
                    allowed_emotions=allowed_emotions,
                    approved_poses=speaker_approved,
                    character_id=str(speaker_key) if speaker_key else None,
                    scene_number=idx + 1,
                )
                if norm_emo is None:
                    expected_emo = speaker_approved or allowed_emotions
                    field_errors.append(
                        f"scenes[{idx}].emotion: got {raw_emotion!r}, expected one of: "
                        + ", ".join(expected_emo)
                    )
                else:
                    sc["emotion"] = norm_emo
                    sc.setdefault("action_hint", norm_emo)
            else:
                hint_emo = map_emotion_to_pose(
                    sc.get("action_hint"),
                    allowed_emotions=allowed_emotions,
                    approved_poses=speaker_approved,
                    character_id=str(speaker_key) if speaker_key else None,
                    scene_number=idx + 1,
                )
                default_pose = (
                    speaker_approved[0]
                    if speaker_approved and "happy" not in speaker_approved
                    else "happy"
                )
                sc["emotion"] = hint_emo or default_pose
                sc.setdefault("action_hint", sc["emotion"])

            raw_location = sc.get("location")
            if raw_location is None and "background" in sc:
                raw_location = sc.pop("background")
            elif raw_location is None and "setting" in sc:
                raw_location = sc.pop("setting")

            if raw_location is not None and str(raw_location).strip():
                norm_loc = map_location_to_background(
                    raw_location,
                    allowed_locations=allowed_locations,
                    assets=active_assets,
                    approved_backgrounds=approved_backgrounds,
                    scene_number=idx + 1,
                )
                if norm_loc is None:
                    expected_loc = approved_backgrounds or allowed_locations
                    field_errors.append(
                        f"scenes[{idx}].location: got {raw_location!r}, expected one of: "
                        + ", ".join(expected_loc)
                    )
                else:
                    sc["location"] = norm_loc
            else:
                default_loc = (
                    approved_backgrounds[0]
                    if approved_backgrounds and "garden" not in approved_backgrounds
                    else "garden"
                )
                sc["location"] = default_loc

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
        return None, field_errors, looks_like_full_script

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
        return None, issues, looks_like_full_script

    # Reject objects that do not include every required top-level full-script field
    for req_field in _REQUIRED_SCRIPT_FIELDS:
        if not getattr(draft, req_field, None):
            return None, [f"{req_field}: missing required full-script field."], True
    if not draft.lesson_or_fact.strip():
        return None, ["lesson_or_fact: missing required full-script field."], True

    return assign_render_defaults(draft), [], True


def parse_script_draft_json(
    raw_text: str,
    *,
    bible: CharacterBible | None = None,
    assets: AssetsConfig | None = None,
    expected_format_id: str | None = None,
    config_dir: Path | None = None,
    assets_dir: Path | None = None,
) -> ScriptDraft:
    """Strip echoed prompt/fences, scan all balanced JSON objects, and validate last full script."""
    default_bible, default_assets = _load_default_bible_and_assets(
        str(config_dir) if config_dir else None
    )
    active_bible = bible or default_bible
    active_assets = assets or default_assets
    approved_poses_by_char, approved_backgrounds = _resolve_approved_manifest_index(
        config_dir=config_dir,
        assets_dir=assets_dir,
    )

    completion_text, prompt_detected = strip_echoed_prompt(raw_text)
    if prompt_detected and not completion_text.strip():
        raise ScriptParseError(
            "LLM output contained only echoed prompt text (no model completion found).",
            raw_text=raw_text,
        )

    candidates, has_unclosed = extract_all_json_objects(completion_text)
    if not candidates:
        if has_unclosed:
            raise ScriptParseError(
                "LLM output contained an unclosed/truncated JSON object ('{...').",
                raw_text=raw_text,
            )
        raise ScriptParseError(
            "LLM output did not contain a JSON object ('{...}').",
            raw_text=raw_text,
        )

    valid_drafts: list[ScriptDraft] = []
    fullish_failures: list[list[str]] = []
    other_failures: list[list[str]] = []

    for candidate in candidates:
        cleaned_json = strip_trailing_commas(candidate)
        try:
            payload = json.loads(cleaned_json)
        except json.JSONDecodeError as exc:
            repaired_json = strip_trailing_commas(repair_missing_commas(cleaned_json))
            try:
                payload = json.loads(repaired_json)
            except json.JSONDecodeError:
                other_failures.append(
                    [f"Invalid JSON from LLM: {exc.msg} at line {exc.lineno}, col {exc.colno}."]
                )
                continue

        if not isinstance(payload, dict):
            other_failures.append(["LLM JSON root must be a JSON object."])
            continue

        draft, errors, looks_full = _validate_script_payload_candidate(
            payload,
            raw_text=raw_text,
            active_bible=active_bible,
            active_assets=active_assets,
            expected_format_id=expected_format_id,
            approved_poses_by_char=approved_poses_by_char,
            approved_backgrounds=approved_backgrounds,
        )
        if draft is not None:
            valid_drafts.append(draft)
        elif errors:
            if looks_full:
                fullish_failures.append(errors)
            else:
                other_failures.append(errors)

    if valid_drafts:
        return valid_drafts[-1]

    if fullish_failures:
        chosen_errors = fullish_failures[-1]
        raise ScriptParseError(
            "Script JSON failed schema/field validation: " + "; ".join(chosen_errors),
            raw_text=raw_text,
            errors=chosen_errors,
        )

    chosen_errors = (
        other_failures[-1]
        if other_failures
        else ["LLM JSON candidates did not contain a valid full script."]
    )
    if has_unclosed and not other_failures:
        chosen_errors = ["LLM output contained an unclosed/truncated JSON object ('{...')."]
    raise ScriptParseError(
        "; ".join(chosen_errors),
        raw_text=raw_text,
        errors=chosen_errors,
    )


def parse_safety_verdict_json(raw_text: str) -> SafetyJudgeVerdict:
    """Parse and Pydantic-validate a SafetyJudgeVerdict from raw LLM JSON text."""
    json_str = strip_trailing_commas(extract_json_object(raw_text))
    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        try:
            payload = json.loads(strip_trailing_commas(repair_missing_commas(json_str)))
        except json.JSONDecodeError:
            raise ValueError(f"Invalid safety verdict JSON: {exc.msg}.") from exc

    try:
        return SafetyJudgeVerdict.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Safety verdict failed schema validation: {exc}") from exc
