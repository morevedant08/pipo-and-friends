"""Tests for tolerant parsing, render defaults, failure artifacts, logging, and replay CLI."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy.orm import Session

from app.cli import main as cli_main
from app.core.config import ConfigBundle
from app.core.logging import get_logger, setup_logging
from app.pipeline.batch import run_batch_pipeline
from app.providers.base import LLMProvider
from app.providers.factory import ProviderRegistry
from app.providers.local_hf_llm import LocalHF4BitLLMProvider
from app.providers.mock_image import MockImageProvider
from app.providers.mock_tts import MockTTSProvider
from app.providers.mock_youtube import MockYouTubeProvider
from app.render.composer import SceneComposer, infer_pose_for_scene
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import (
    AssetManifest,
    AssetRecord,
    SceneLine,
    ScriptDraft,
    TopicCandidate,
)
from app.scripts.eval import format_eval_report, run_script_evaluation
from app.scripts.generator import generate_validated_script, replay_raw_script
from app.scripts.parser import (
    MOTION_EFFECT_CYCLE,
    ScriptParseError,
    parse_script_draft_json,
    redact_secrets,
)
from app.scripts.prompts import build_script_prompt
from app.scripts.validator import validate_script_draft


def _valid_story_raw_dict() -> dict[str, Any]:
    return {
        "title": "Pipo Finds the Shiny Blue Pebble",
        "format_id": "moral_mini_story",
        "language": "en",
        "hook": "Look at that shiny blue pebble!",
        "hook_type": "curiosity_question",
        "lesson": "Sharing makes every game way more fun!",
        "description": "Pipo and friends learn why sharing shiny pebbles helps everyone smile.",
        "hashtags": ["#kidsshort", "#sharing", "#pipoandfriends"],
        "scenes": [
            {
                "speaker": "Pipo",
                "line": (
                    "Whoa! Look at that bright blue pebble! "
                    "Ooh, let's find out who wants to play! "
                    "Can we roll it by the red flowers?"
                ),
                "caption": "Shiny blue pebble!",
                "emotion": "curious",
                "location": "garden",
            },
            {
                "speaker": "Grumpo",
                "line": (
                    "Wait a minute! Mine! I saw that round pebble by the oak tree! "
                    "Can I keep it all for myself now?"
                ),
                "caption": "Grumpo says mine!",
                "emotion": "mischievous",
                "location": "garden",
            },
            {
                "speaker": "bobo",
                "line": (
                    "Oopsie! Let's help! Let us draw a neat ring in the soft dirt. "
                    "Then we all roll it together one by one!"
                ),
                "caption": "Take turns together!",
                "emotion": "happy",
                "location": "Night Sky",
            },
            {
                "speaker": "luna",
                "line": (
                    "Fun fact time! When friends share toys, games last twice as long! "
                    "Sharing one bright pebble brings big happy smiles!"
                ),
                "caption": "Sharing brings smiles!",
                "emotion": "talking",
                "location": "playground",
            },
        ],
    }


def _valid_8scene_story_dict() -> dict[str, Any]:
    return {
        "title": "Pipo Finds the Shiny Blue Pebble",
        "format_id": "moral_mini_story",
        "language": "en",
        "hook": "Look at that shiny blue pebble!",
        "hook_type": "curiosity_question",
        "lesson": "Sharing makes every game way more fun!",
        "description": "Pipo and friends learn why sharing shiny pebbles helps everyone smile.",
        "hashtags": ["#kidsshort", "#sharing", "#pipoandfriends"],
        "scenes": [
            {
                "speaker": "pipo",
                "line": "That shiny blue pebble glows by flowers!",
                "caption": "Blue pebble glows!",
                "emotion": "surprised",
                "location": "garden",
            },
            {
                "speaker": "grumpo",
                "line": "Mine! Wait till I roll this pebble alone!",
                "caption": "Grumpo says mine!",
                "emotion": "naughty_grin",
                "location": "garden",
            },
            {
                "speaker": "bobo",
                "line": "Oopsie! My silly sneeze bounced that pebble sideways!",
                "caption": "Pebble bounced!",
                "emotion": "happy",
                "location": "garden",
            },
            {
                "speaker": "pipo",
                "line": "Ooh, let's find out who rolls round rings!",
                "caption": "Roll round rings!",
                "emotion": "happy",
                "location": "garden",
            },
            {
                "speaker": "luna",
                "line": "Friends draw bright chalk rings on sunny moss.",
                "caption": "Chalk rings drawn!",
                "emotion": "talking",
                "location": "garden",
            },
            {
                "speaker": "grumpo",
                "line": "Hey! Taking calm turns keeps games super fair.",
                "caption": "Taking fair turns!",
                "emotion": "happy",
                "location": "garden",
            },
            {
                "speaker": "bobo",
                "line": "Whee! Sharing one pebble brings giant friendly giggles!",
                "caption": "Friendly giggles!",
                "emotion": "happy",
                "location": "garden",
            },
            {
                "speaker": "pipo",
                "line": "Say it together! Share and play fair!",
                "caption": "Share and play!",
                "emotion": "happy",
                "location": "garden",
            },
        ],
    }


def test_parse_script_tolerates_motion_effect_synonyms_null_and_render_extras() -> None:
    payload = _valid_story_raw_dict()
    bad_effects: list[Any] = ["zoom", "pan left", None, "none"]
    for idx, scene in enumerate(payload["scenes"]):
        scene["motion_effect"] = bad_effects[idx]
        scene["scale"] = 1.25
        scene["position"] = [100, 200]
        scene["flip"] = True
        scene["transition"] = "slide_fade"

    # Also wrap in markdown fences and add trailing commas inside lists and dicts
    raw_text = (
        "Here is your script JSON:\n```json\n"
        + json.dumps(payload, indent=2)
        .replace('"#pipoandfriends"\n  ]', '"#pipoandfriends",\n  ]')
        .replace('"transition": "slide_fade"\n    }', '"transition": "slide_fade",\n    }')
        + "\n```\nHope you like it!"
    )

    draft = parse_script_draft_json(raw_text)
    assert isinstance(draft, ScriptDraft)
    assert len(draft.scenes) == 4
    # Deterministic code assignment overrides all LLM-provided motion_effect hints
    for idx, scene in enumerate(draft.scenes):
        assert scene.motion_effect in MOTION_EFFECT_CYCLE
        assert scene.motion_effect == draft.scenes[idx].motion_effect
    assert draft.scenes[0].motion_effect == "zoom_in"
    assert draft.scenes[2].motion_effect == "pan_right"
    # Render extra fields were stripped rather than failing validation
    dumped = draft.model_dump()
    assert "scale" not in dumped["scenes"][0]
    assert "position" not in dumped["scenes"][0]


def test_parse_script_normalizes_aliases_and_story_synonyms() -> None:
    payload = _valid_story_raw_dict()
    payload["hashtags"] = "#kidsshort, #storytime  #sharing"
    raw_text = json.dumps(payload)

    draft = parse_script_draft_json(raw_text)
    assert draft.lesson_or_fact == "Sharing makes every game way more fun!"
    assert draft.hashtags == ["#kidsshort", "#storytime", "#sharing"]
    assert draft.scenes[0].speaker_id == "pipo"
    assert draft.scenes[0].speaker_name == "Pipo"
    assert draft.scenes[0].emotion == "talking"  # "curious" -> "talking"
    assert draft.scenes[1].speaker_id == "grumpo"
    assert draft.scenes[1].emotion == "naughty_grin"  # "mischievous" -> "naughty_grin"
    assert draft.scenes[2].location == "night_sky"  # "Night Sky" -> "night_sky"
    assert draft.scenes[0].visual_prompt  # synthesized when omitted
    assert 30.0 <= draft.estimated_duration_sec <= 60.0


def test_parse_script_reports_wrong_value_and_allowed_list_for_fixed_fields() -> None:
    payload = _valid_story_raw_dict()
    payload["hook_type"] = "clickbait_explosion"
    payload["scenes"][0]["emotion"] = "flying_squirrel"
    payload["scenes"][1]["location"] = "mars_volcano"
    payload["scenes"][2]["speaker"] = "sponge_buddy"

    with pytest.raises(ScriptParseError) as exc_info:
        parse_script_draft_json(json.dumps(payload))

    err_text = str(exc_info.value)
    assert "hook_type" in err_text
    assert "clickbait_explosion" in err_text
    assert "curiosity_question" in err_text
    assert "scenes[0].emotion" in err_text
    assert "flying_squirrel" in err_text
    assert "happy" in err_text
    assert "scenes[1].location" in err_text
    assert "mars_volcano" in err_text
    assert "garden" in err_text
    assert "scenes[2].speaker" in err_text
    assert "sponge_buddy" in err_text
    assert "pipo" in err_text


def test_parse_script_rejects_missing_required_fields() -> None:
    payload = _valid_story_raw_dict()
    del payload["title"]
    del payload["lesson"]

    with pytest.raises(ScriptParseError) as exc_info:
        parse_script_draft_json(json.dumps(payload))

    msg = str(exc_info.value)
    assert "title" in msg
    assert "lesson_or_fact" in msg


def test_system_prompt_omits_render_fields_and_shows_example_and_allowed_values(
    test_config: ConfigBundle,
) -> None:
    topic = TopicCandidate(
        topic_key="shiny_pebble",
        title="Sharing the Shiny Pebble",
        theme="Taking turns",
        format_id="moral_mini_story",
    )
    fmt = test_config.formats.get_format("moral_mini_story")
    prompt = build_script_prompt(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
        config_dir=test_config.config_dir,
    )
    assert '"motion_effect"' not in prompt
    assert "Complete valid example `scenes` item" in prompt
    assert "<<<FORMAT_EXAMPLE_DO_NOT_COPY>>>" in prompt
    assert "<<<END_FORMAT_EXAMPLE>>>" in prompt
    assert "SAMPLE_ONLY" in prompt
    assert "curiosity_question" in prompt
    assert "naughty_grin" in prompt
    assert "festive_courtyard" in prompt
    assert "professor_hoot" in prompt


class _RawFakeLLM(LLMProvider):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.feedbacks: list[str | None] = []
        self.last_raw_output: str | None = None

    @property
    def provider_name(self) -> str:
        return "raw_fake"

    def generate_script(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        audience: AudienceSettings,
        language: str = "en",
        feedback: str | None = None,
    ) -> tuple[ScriptDraft, str]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        self.feedbacks.append(feedback)
        raw = self._responses[idx]
        self.last_raw_output = raw
        draft = parse_script_draft_json(
            raw,
            bible=bible,
            expected_format_id=format_cfg.id,
        )
        return draft, f"prompt:{topic.topic_key}"

    def extract_theme(self, raw_trend_text: str) -> str:
        return raw_trend_text.strip()


def test_batch_failure_saves_redacted_artifact_logs_and_checkpoint(
    test_config: ConfigBundle,
    db_session: Session,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup_logging("WARNING")
    bad_payload = _valid_story_raw_dict()
    bad_payload["scenes"][0]["emotion"] = "banana_dance"
    bad_payload["scenes"][0]["line"] = (
        "Token leak test KGAT_fake123456789 hf_FakeSecretToken123 "
        + ("paddedword " * 450)
    )
    raw_bad = json.dumps(bad_payload)
    assert len(raw_bad) > 4200

    fake_llm = _RawFakeLLM([raw_bad, raw_bad, raw_bad])
    providers = ProviderRegistry(
        llm=fake_llm,
        tts=MockTTSProvider(),
        image=MockImageProvider(),
        youtube=MockYouTubeProvider(),
    )
    out_dir = tmp_path / "batch_out"
    summary = run_batch_pipeline(
        config=test_config,
        session=db_session,
        n=1,
        out_dir=out_dir,
        providers=providers,
    )

    assert summary.skipped_count == 1
    assert summary.total_completed == 0

    failures_dir = out_dir / "failures"
    saved_files = sorted(failures_dir.glob("*_attempt*.txt"))
    assert len(saved_files) == 3
    prompt_file = failures_dir / "_prompt.txt"
    assert prompt_file.exists()
    prompt_preview = prompt_file.read_text(encoding="utf-8")
    assert 0 < len(prompt_preview) <= 200
    assert "You are writing an original" in prompt_preview

    first_text = saved_files[0].read_text(encoding="utf-8")
    assert len(first_text) <= 4000
    assert "KGAT_fake123456789" not in first_text
    assert "hf_FakeSecretToken123" not in first_text
    assert "***REDACTED***" in first_text

    ckpt = json.loads((out_dir / "checkpoint.json").read_text(encoding="utf-8"))
    artifacts = ckpt["failure_artifacts"]["0"]
    assert len(artifacts) == 3
    assert artifacts[-1]["path"] == str(saved_files[-1])
    assert len(artifacts[-1]["preview"]) <= 300
    assert artifacts[-1]["preview"] == saved_files[-1].read_text(encoding="utf-8")[:300]
    assert str(saved_files[-1]) in ckpt["skipped_indices"]["0"]
    assert "KGAT_fake123456789" not in ckpt["skipped_indices"]["0"]

    joined_logs = capsys.readouterr().err
    assert str(saved_files[0]) in joined_logs
    assert "KGAT_fake123456789" not in joined_logs


def test_retry_feedback_lists_allowed_options_and_recovers(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    bad_payload = _valid_8scene_story_dict()
    bad_payload["scenes"][0]["emotion"] = "floating"
    good_payload = _valid_8scene_story_dict()

    fake_llm = _RawFakeLLM([json.dumps(bad_payload), json.dumps(good_payload)])
    topic = TopicCandidate(
        topic_key="pebble_recover",
        title="Sharing the Shiny Pebble",
        theme="Taking turns",
        format_id="moral_mini_story",
    )
    failure_dir = tmp_path / "failures"
    outcome = generate_validated_script(
        topic=topic,
        config=test_config,
        llm_provider=fake_llm,
        failure_dir=failure_dir,
    )

    assert outcome.attempt_number == 2
    assert len(outcome.failure_artifacts) == 1
    assert (failure_dir / "pebble_recover_attempt1.txt").exists()
    feedback = fake_llm.feedbacks[1]
    assert feedback is not None
    assert "scenes[0].emotion" in feedback
    assert "floating" in feedback
    assert "happy, sad, surprised" in feedback
    assert outcome.draft.scenes[0].motion_effect == "zoom_in"


def test_script_replay_cli_pass_and_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    good_payload = _valid_8scene_story_dict()
    good_payload["scenes"][0]["motion_effect"] = "zoom in"
    good_file = tmp_path / "good_attempt1.txt"
    good_file.write_text("```json\n" + json.dumps(good_payload) + "\n```", encoding="utf-8")

    rc_good = cli_main(["script-replay", str(good_file)])
    out_good = capsys.readouterr().out
    assert rc_good == 0
    assert "Result: PASS" in out_good
    assert "zoom_in" in out_good

    bad_payload = _valid_8scene_story_dict()
    bad_payload["scenes"][0]["emotion"] = "somersault_flip"
    bad_file = tmp_path / "bad_attempt1.txt"
    bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")

    rc_bad = cli_main(["script-replay", str(bad_file)])
    out_bad = capsys.readouterr().out
    assert rc_bad == 1
    assert "Result: FAIL" in out_bad
    assert "somersault_flip" in out_bad

    rc_json = cli_main(["script-replay", str(good_file), "--json"])
    parsed_json = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert parsed_json["passed"] is True
    assert parsed_json["draft"]["scenes"][0]["motion_effect"] == "zoom_in"

    rc_missing = cli_main(["script-replay", str(tmp_path / "missing.txt")])
    assert rc_missing == 2


def test_composer_uses_scene_emotion_and_location(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    assets_dir = tmp_path / "mini_assets"
    (assets_dir / "pipo").mkdir(parents=True)
    (assets_dir / "backgrounds").mkdir(parents=True)
    Image.new("RGBA", (24, 24), (255, 183, 3, 255)).save(assets_dir / "pipo" / "happy.png")
    Image.new("RGBA", (24, 24), (255, 100, 0, 255)).save(
        assets_dir / "pipo" / "naughty_grin.png"
    )
    Image.new("RGB", (64, 64), (100, 200, 100)).save(assets_dir / "backgrounds" / "garden.png")
    Image.new("RGB", (64, 64), (255, 220, 180)).save(assets_dir / "backgrounds" / "kitchen.png")

    now = datetime.now(UTC).isoformat()
    manifest = AssetManifest(
        updated_at=now,
        assets=[
            AssetRecord(
                asset_id="pipo__happy",
                kind="character",
                character_id="pipo",
                pose="happy",
                name="Pipo Happy",
                relative_path="pipo/happy.png",
                prompt="pipo happy",
                seed=1,
                model="mock",
                status="approved",
                created_at=now,
                updated_at=now,
            ),
            AssetRecord(
                asset_id="pipo__naughty_grin",
                kind="character",
                character_id="pipo",
                pose="naughty_grin",
                name="Pipo Naughty",
                relative_path="pipo/naughty_grin.png",
                prompt="pipo naughty",
                seed=2,
                model="mock",
                status="approved",
                created_at=now,
                updated_at=now,
            ),
            AssetRecord(
                asset_id="bg__garden",
                kind="background",
                name="garden",
                relative_path="backgrounds/garden.png",
                prompt="sunny garden",
                seed=3,
                model="mock",
                status="approved",
                created_at=now,
                updated_at=now,
            ),
            AssetRecord(
                asset_id="bg__kitchen",
                kind="background",
                name="kitchen",
                relative_path="backgrounds/kitchen.png",
                prompt="warm kitchen",
                seed=4,
                model="mock",
                status="approved",
                created_at=now,
                updated_at=now,
            ),
        ],
    )
    (assets_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(
            update={
                "storage": test_config.settings.storage.model_copy(
                    update={"assets_dir": str(assets_dir)}
                )
            }
        ),
    )
    composer = SceneComposer.from_assets_dir(cfg)
    scene = SceneLine(
        scene_number=1,
        speaker_id="pipo",
        speaker_name="Pipo",
        line="Let us tiptoe past the cookie jar together!",
        on_screen_caption="Tiptoe!",
        emotion="naughty_grin",
        location="kitchen",
        visual_prompt="Pipo smiling",
        action_hint="talking",
    )

    assert infer_pose_for_scene(scene) == "naughty_grin"
    bg_rec = composer._select_background(
        f"{scene.location} {scene.visual_prompt} {scene.action_hint}",
        fallback_index=0,
    )
    assert bg_rec.name == "kitchen"


def test_setup_logging_prevents_duplicate_app_logs_with_third_party_root_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_buf = io.StringIO()
    monkeypatch.setattr("sys.stderr", stderr_buf)

    root_logger = logging.getLogger()
    root_extra = logging.StreamHandler(stderr_buf)
    orig_handlers = list(root_logger.handlers)
    try:
        setup_logging("INFO")
        # Simulate third-party library attaching a StreamHandler to root AFTER setup_logging
        root_logger.addHandler(root_extra)
        test_logger = get_logger("app.test_duplicate_guard")
        test_logger.info("unique-line-check")
    finally:
        if root_extra in root_logger.handlers:
            root_logger.removeHandler(root_extra)
        app_logger = logging.getLogger("app")
        app_logger.handlers.clear()
        root_logger.handlers = orig_handlers

    assert stderr_buf.getvalue().count("unique-line-check") == 1


def test_parse_prompt_echo_example_first_fences_commas_truncated_and_missing_brace() -> (
    None
):
    real_one = _valid_story_raw_dict()
    real_two = _valid_story_raw_dict()
    real_two["title"] = "Luna Counts Every Bright Star"

    example_obj = {
        "speaker": "pipo",
        "line": "SAMPLE_ONLY: The polka-dot teapot hopped over a cardboard moon!",
        "caption": "SAMPLE ONLY",
        "emotion": "surprised",
        "location": "playroom",
    }

    # 1. Prompt echoed before assistant completion + example object before two full scripts
    echoed_with_multi_blocks = (
        "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n"
        "user\nYou are writing an original Shorts script.\n"
        "<<<FORMAT_EXAMPLE_DO_NOT_COPY>>>\n```json\n"
        + json.dumps(example_obj, indent=2)
        + "\n```\n<<<END_FORMAT_EXAMPLE>>>\n"
        "assistant\n"
        "Here is an example note:\n```json\n"
        + json.dumps(example_obj, indent=2)
        + "\n```\n"
        "Draft 1:\n```json\n"
        + json.dumps(real_one, indent=2)
        + "\n```\nFinal script with trailing commas:\n```json\n"
        + json.dumps(real_two, indent=2)
        .replace('"#pipoandfriends"\n  ]', '"#pipoandfriends",\n  ]')
        + "\n```\n"
    )
    parsed_last = parse_script_draft_json(echoed_with_multi_blocks)
    assert parsed_last.title == "Luna Counts Every Bright Star"

    # 2. Prompt echoed WITHOUT completion must NEVER parse example objects from the prompt
    prompt_only = (
        "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n"
        "user\nYou are writing an original Shorts script.\n"
        "### Hard Creative & Safety Rules\n"
        + json.dumps(real_one)
    )
    with pytest.raises(ScriptParseError, match="only echoed prompt"):
        parse_script_draft_json(prompt_only)

    # 3. Missing leading prefill '{' brace (with nested '{...}' scenes intact)
    raw_full = json.dumps(real_one, indent=2)
    without_opening_brace = raw_full.lstrip()[1:]
    assert not without_opening_brace.lstrip().startswith("{")
    parsed_missing_brace = parse_script_draft_json(without_opening_brace)
    assert parsed_missing_brace.title == real_one["title"]
    assert len(parsed_missing_brace.scenes) == 4

    # 4. Truncated mid-JSON output fails clearly
    truncated_json = raw_full[: len(raw_full) // 2]
    with pytest.raises(ScriptParseError, match="truncated|unclosed JSON"):
        parse_script_draft_json(truncated_json)


def test_failure_artifacts_strip_echoed_prompt_and_write_single_prompt_file(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    echoed_bad = (
        "system\nYou are Qwen, created by Alibaba Cloud.\n"
        "user\nYou are writing an original Shorts script.\n"
        "assistant\n"
        '{"title": "Broken", "scenes": [{"speaker": "unknown_person"}]}'
    )
    good_raw = json.dumps(_valid_8scene_story_dict())

    fake_llm = _RawFakeLLM([echoed_bad, good_raw])
    topic = TopicCandidate(
        topic_key="echo_cleanup",
        title="Cleanup Prompt Echo",
        theme="Echo hygiene",
        format_id="moral_mini_story",
    )
    failure_dir = tmp_path / "failures"
    outcome = generate_validated_script(
        topic=topic,
        config=test_config,
        llm_provider=fake_llm,
        failure_dir=failure_dir,
    )
    assert outcome.attempt_number == 2
    saved_completion = (failure_dir / "echo_cleanup_attempt1.txt").read_text(encoding="utf-8")
    assert saved_completion == '{"title": "Broken", "scenes": [{"speaker": "unknown_person"}]}'
    assert "You are Qwen" not in saved_completion

    prompt_files = sorted(failure_dir.glob("*_prompt.txt"))
    assert [p.name for p in prompt_files] == ["_prompt.txt"]
    prompt_head = prompt_files[0].read_text(encoding="utf-8")
    assert 0 < len(prompt_head) <= 200


def test_kaggle_failure_fixtures_have_no_secrets_and_fail_prompt_only_replay(
    test_config: ConfigBundle,
) -> None:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "kaggle_failures"
    fixture_files = sorted(fixtures_dir.glob("*.txt"))
    assert len(fixture_files) == 6

    for fixture in fixture_files:
        raw_text = fixture.read_text(encoding="utf-8")
        assert redact_secrets(raw_text) == raw_text
        res = replay_raw_script(raw_text, config=test_config)
        assert res.passed is False
        assert res.stage == "parse"
        assert res.draft is None
        assert any("only echoed prompt text" in err for err in res.parse_errors)


def test_prompt_trimmed_and_has_length_and_catchphrase_rules(test_config: ConfigBundle) -> None:
    expected_fmt_notes = {
        "moral_mini_story": "9 to 10 scenes",
        "rhyme_song": "9 to 10 bouncy rhyming",
        "quiz_time": "9 to 10 scenes",
        "fun_fact": "9 to 10 scenes",
    }
    for fmt_id, fmt_marker in expected_fmt_notes.items():
        topic = TopicCandidate(
            topic_key=f"trim_{fmt_id}",
            title="Test Topic",
            theme="Test Theme",
            format_id=fmt_id,
        )
        fmt = test_config.formats.get_format(fmt_id)
        prompt = build_script_prompt(
            topic=topic,
            format_cfg=fmt,
            bible=test_config.character_bible,
            audience=test_config.settings.audience,
            config_dir=test_config.config_dir,
        )
        assert "Write **9 or 10 scenes**" in prompt
        assert "72 to 94 words" in prompt
        assert "Too short or too long is a failure" in prompt
        assert "at most once per script" in prompt
        assert "stand-alone filler line" in prompt
        assert "repeatable line kids can say along" in prompt
        assert fmt_marker in prompt
        # Long image-generation descriptions were trimmed from script prompt
        assert "Image base:" not in prompt
        assert "mango-yellow fox-cub" not in prompt


def test_kaggle_real_completion_fixtures_replay_with_word_counts_and_scenes(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "kaggle_completions"
    prompt_file = fixtures_dir / "_prompt.txt"
    assert prompt_file.exists()
    prompt_head = prompt_file.read_text(encoding="utf-8")
    assert len(prompt_head) <= 210
    assert redact_secrets(prompt_head) == prompt_head

    completion_files = sorted(fixtures_dir.glob("*_attempt*.txt"))
    assert len(completion_files) == 6

    expected_words = {
        "sharing_blocks_20261216_082243_290210_attempt1.txt": ("Word count: 48", "Scenes (6):"),
        "sharing_blocks_20261216_082243_290210_attempt2.txt": ("Word count: 62", "Scenes (9):"),
        "sharing_blocks_20261216_082243_290210_attempt3.txt": ("Word count: 35", "Scenes (5):"),
        "why_stars_twinkle_20261216_082545_3fd36e_attempt1.txt": ("Word count: 26", "Scenes (4):"),
        "why_stars_twinkle_20261216_082545_3fd36e_attempt2.txt": ("Word count: 26", "Scenes (4):"),
        "why_stars_twinkle_20261216_082545_3fd36e_attempt3.txt": ("Word count: 29", "Scenes (4):"),
    }
    monkeypatch.chdir(tmp_path)
    for fpath in completion_files:
        raw = fpath.read_text(encoding="utf-8")
        assert redact_secrets(raw) == raw
        rc = cli_main(["script-replay", str(fpath)])
        cap = capsys.readouterr()
        assert rc == 1
        words_marker, scenes_marker = expected_words[fpath.name]
        assert "Result: FAIL (stage=validation)" in cap.out
        assert words_marker in cap.out
        assert scenes_marker in cap.out
        assert "[word_count]" in cap.out


def test_expand_and_shorten_followup_flow_and_eval_stats(test_config: ConfigBundle) -> None:
    short_payload = _valid_story_raw_dict()
    short_payload["scenes"] = [
        {
            "speaker": "pipo",
            "line": "Wait, why twinkle stars tonight?",
            "caption": "Why stars twinkle!",
            "emotion": "surprised",
            "location": "night sky",
        },
        {
            "speaker": "luna",
            "line": "Earth's moving air bends tiny starlight beams.",
            "caption": "Air bends light!",
            "emotion": "explaining",
            "location": "night sky",
        },
        {
            "speaker": "bobo",
            "line": "That sounds like starry magic dancing across skies!",
            "caption": "Starry light dance!",
            "emotion": "surprised",
            "location": "night sky",
        },
        {
            "speaker": "pipo",
            "line": "Yes, cool wiggly air makes stars sparkle bright!",
            "caption": "Wiggly air sparkles!",
            "emotion": "happy",
            "location": "night sky",
        },
    ]
    short_payload["hook"] = "Wait, why do stars twinkle?"
    short_payload["format_id"] = "fun_fact"

    expanded_payload = json.loads(json.dumps(short_payload))
    extra_scenes = [
        {
            "speaker": "luna",
            "line": "Far out in space, every star shines steady.",
            "caption": "Steady stars!",
            "emotion": "talking",
            "location": "night sky",
        },
        {
            "speaker": "bobo",
            "line": "Oopsie! Does warm air blow around like wind?",
            "caption": "Warm wind?",
            "emotion": "happy",
            "location": "night sky",
        },
        {
            "speaker": "luna",
            "line": "Yes! Cool air and warm air mix high.",
            "caption": "Cool warm mix!",
            "emotion": "talking",
            "location": "night sky",
        },
        {
            "speaker": "pipo",
            "line": "Stars blink softly like tiny bright golden fireflies!",
            "caption": "Golden fireflies!",
            "emotion": "happy",
            "location": "night sky",
        },
        {
            "speaker": "bobo",
            "line": "Say it together! Breeze makes stars twinkle tonight!",
            "caption": "Stars twinkle tonight!",
            "emotion": "walking",
            "location": "night sky",
        },
    ]
    expanded_payload["scenes"].extend(extra_scenes)

    # 1. Verify LocalHF4BitLLMProvider sends concise follow-up JSON instead of full prompt
    seen_script_prompts: list[str] = []
    hf_responses = iter([json.dumps(short_payload), json.dumps(expanded_payload)])

    def _fake_hf_pipeline(prompt: str, **_kwargs: Any) -> list[dict[str, str]]:
        if "strict child-safety" in prompt:
            return [
                {
                    "generated_text": json.dumps(
                        {"verdict": "pass", "reasons": [], "uncertain_factual_claims": []}
                    )
                }
            ]
        seen_script_prompts.append(prompt)
        return [{"generated_text": next(hf_responses)}]

    hf_llm = LocalHF4BitLLMProvider(
        config_dir=test_config.config_dir,
        pipeline_fn=_fake_hf_pipeline,
    )
    topic = TopicCandidate(
        topic_key="twinkle_expand",
        title="Why Do Stars Twinkle?",
        theme="Air bends starlight",
        format_id="fun_fact",
    )
    outcome = generate_validated_script(topic=topic, config=test_config, llm_provider=hf_llm)
    assert outcome.attempt_number == 1
    assert outcome.too_short_expanded_count == 1
    assert len(outcome.word_count_history) == 2
    assert len(seen_script_prompts) == 2
    assert "### Hard Creative & Safety Rules" in seen_script_prompts[0]
    assert seen_script_prompts[1].startswith("Here is your script (JSON):")
    assert "target 72-94 spoken words" in seen_script_prompts[1]
    assert "Keep the story, short <=8-word" in seen_script_prompts[1]
    assert "short scenes (6-9 words each)" in seen_script_prompts[1]
    assert "### Hard Creative & Safety Rules" not in seen_script_prompts[1]

    # 2. Verify too-long script (>150 words) triggers shorten follow-up and eval stats report it
    long_payload = json.loads(json.dumps(expanded_payload))
    for _i in range(6):
        long_payload["scenes"].append(
            {
                "speaker": "pipo",
                "line": (
                    "Look up high above the grassy garden hill "
                    "at every tiny silver star tonight."
                ),
                "caption": "Silver stars tonight!",
                "emotion": "happy",
                "location": "night sky",
            }
        )
    shorten_llm = _RawFakeLLM([json.dumps(long_payload), json.dumps(expanded_payload)])
    shorten_outcome = generate_validated_script(
        topic=topic, config=test_config, llm_provider=shorten_llm
    )
    assert shorten_outcome.attempt_number == 1
    assert shorten_outcome.too_long_shortened_count == 1
    assert "cut about" in str(shorten_llm.feedbacks[1])

    eval_llm = _RawFakeLLM([json.dumps(short_payload), json.dumps(expanded_payload)])
    eval_report = run_script_evaluation(
        config=test_config, n=1, llm_provider=eval_llm, format_override="fun_fact"
    )
    assert eval_report.passed_count == 1
    assert eval_report.too_short_expanded == 1
    assert eval_report.variety_stats["too_short_expanded"] == 1
    assert "too_short_expanded" in format_eval_report(eval_report)


def test_emotion_and_location_mapping_against_manifest_and_warnings(
    test_config: ConfigBundle,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    assets_dir = tmp_path / "partial_assets"
    (assets_dir / "luna").mkdir(parents=True)
    (assets_dir / "pipo").mkdir(parents=True)
    (assets_dir / "grumpo").mkdir(parents=True)
    (assets_dir / "bobo").mkdir(parents=True)
    (assets_dir / "backgrounds").mkdir(parents=True)

    # Luna ONLY has 'happy' and 'talking' approved; backgrounds ONLY 'garden' and 'night_sky'
    records: list[AssetRecord] = []
    now = datetime.now(UTC).isoformat()
    for cid, poses in [
        ("luna", ("happy", "talking")),
        ("pipo", ("happy", "talking", "surprised")),
        ("grumpo", ("naughty_grin", "happy")),
        ("bobo", ("happy", "talking")),
    ]:
        for pose in poses:
            rel = f"{cid}/{pose}.png"
            Image.new("RGBA", (24, 24), (255, 200, 100, 255)).save(assets_dir / rel)
            records.append(
                AssetRecord(
                    asset_id=f"{cid}__{pose}",
                    kind="character",
                    character_id=cid,
                    pose=pose,
                    name=f"{cid} {pose}",
                    relative_path=rel,
                    prompt="p",
                    seed=1,
                    model="mock",
                    status="approved",
                    created_at=now,
                    updated_at=now,
                )
            )
    for bg_name in ("garden", "night_sky"):
        rel_bg = f"backgrounds/{bg_name}.png"
        Image.new("RGB", (64, 64), (100, 150, 200)).save(assets_dir / rel_bg)
        records.append(
            AssetRecord(
                asset_id=f"bg__{bg_name}",
                kind="background",
                name=bg_name,
                relative_path=rel_bg,
                prompt="bg",
                seed=2,
                model="mock",
                status="approved",
                created_at=now,
                updated_at=now,
            )
        )
    (assets_dir / "manifest.json").write_text(
        AssetManifest(updated_at=now, assets=records).model_dump_json(indent=2),
        encoding="utf-8",
    )

    payload = _valid_story_raw_dict()
    payload["scenes"] = [
        {
            "speaker": "luna",
            "line": "Let us see how shadows stretch in our bright backyard!",
            "caption": "Explaining shadows!",
            "emotion": "explaining",
            "location": "backyard",
        },
        {
            "speaker": "luna",
            "line": "I feel excited and proud to share every cool clue!",
            "caption": "",
            "emotion": "proud",
            "location": "night sky",
        },
        {
            "speaker": "luna",
            "line": "Oh my, look at that sneaky cloud drifting past the moon!",
            "caption": "Worried look!",
            "emotion": "worried",
            "location": "playroom",
        },
        {
            "speaker": "pipo",
            "line": "I feel shocked and giggling while running after bubbles!",
            "caption": "Shocked Pipo!",
            "emotion": "shocked",
            "location": "garden",
        },
    ]

    parsed = parse_script_draft_json(
        json.dumps(payload),
        bible=test_config.character_bible,
        assets=test_config.assets,
        assets_dir=assets_dir,
    )
    assert parsed.scenes[0].emotion == "talking"
    assert parsed.scenes[0].location == "garden"
    assert parsed.scenes[1].emotion == "happy"
    assert parsed.scenes[1].location == "night_sky"
    assert parsed.scenes[1].on_screen_caption  # empty caption was auto-filled
    # Luna lacks approved 'sad' -> mapped 'worried' to closest approved Luna pose with warning
    assert parsed.scenes[2].emotion in {"talking", "happy"}
    assert parsed.scenes[2].location == "garden"  # 'playroom' -> closest approved 'garden'
    assert parsed.scenes[3].emotion == "surprised"  # 'shocked' -> 'surprised'
    assert any("Mapped scene" in rec.message for rec in caplog.records)

    # Also verify SceneComposer maps unapproved emotions/locations with warnings
    cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(
            update={
                "storage": test_config.settings.storage.model_copy(
                    update={"assets_dir": str(assets_dir)}
                )
            }
        ),
    )
    composer = SceneComposer.from_assets_dir(cfg)
    assert composer._select_character_pose("luna", "running").pose in {"happy", "talking"}
    assert composer._select_character_pose("luna", "giggling").pose in {"happy", "talking"}
    assert composer._select_background("night sky stars", fallback_index=0).name == "night_sky"


def test_catchphrase_repeat_and_filler_rejected(test_config: ConfigBundle) -> None:
    topic = TopicCandidate(
        topic_key="catchphrase_check",
        title="Sharing",
        theme="Sharing",
        format_id="moral_mini_story",
    )

    # 1. A character may say their own catchphrase once without hard failure
    own_once_payload = _valid_story_raw_dict()
    own_once_payload["scenes"][0]["line"] = "Ooh, let's find out!"
    own_once_draft = parse_script_draft_json(json.dumps(own_once_payload))
    own_once_res = validate_script_draft(own_once_draft, topic=topic, config=test_config)
    assert not any(err.startswith("[catchphrase") for err in own_once_res.hard_errors)

    # 2. Partial match ("Let's help!") & repeated short word ("Mine!") are warnings, not failures
    warn_payload = _valid_story_raw_dict()
    warn_payload["scenes"][0]["line"] = (
        "Let's help build a very tall rainbow castle right here in the garden!"
    )
    warn_payload["scenes"][1]["line"] = (
        "Hey friends! Mine! Give those blocks back to me right now!"
    )
    warn_payload["scenes"][3]["speaker"] = "grumpo"
    warn_payload["scenes"][3]["line"] = (
        "Wait a second! Mine! I want every single block to stay tall!"
    )
    warn_draft = parse_script_draft_json(json.dumps(warn_payload))
    warn_res = validate_script_draft(warn_draft, topic=topic, config=test_config)
    assert not any(err.startswith("[catchphrase") for err in warn_res.hard_errors)
    assert len(warn_res.warnings) >= 1

    # 3. Repeating a FULL multi-word catchphrase > 1 time is still caught
    multi_repeat = _valid_story_raw_dict()
    multi_repeat["scenes"][0]["line"] = (
        "Whoa! Ooh, let's find out how fast blocks stack up today!"
    )
    multi_repeat["scenes"][2]["speaker"] = "pipo"
    multi_repeat["scenes"][2]["line"] = (
        "Now friend, Ooh, let's find out if teamwork reaches the sky!"
    )
    multi_draft = parse_script_draft_json(json.dumps(multi_repeat))
    multi_res = validate_script_draft(multi_draft, topic=topic, config=test_config)
    assert any(err.startswith("[catchphrase_repeat]") for err in multi_res.hard_errors)


def test_two_expand_rounds_without_consuming_regen_attempts(
    test_config: ConfigBundle,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    # 1. Start at ~42 words -> expand round 1 reaches ~58 words -> expand round 2 reaches ~90 words
    short_scenes = [
        {
            "speaker": "pipo",
            "line": "Look! Tall red blocks wobble near trees!",
            "caption": "Red blocks wobble!",
            "emotion": "surprised",
            "location": "garden",
        },
        {
            "speaker": "grumpo",
            "line": "Grumpo hugs every shiny block tightly inside arms.",
            "caption": "Grumpo guards blocks!",
            "emotion": "naughty_grin",
            "location": "garden",
        },
        {
            "speaker": "bobo",
            "line": "Bobo points kindly toward our grassy picnic rug.",
            "caption": "Soft picnic rug!",
            "emotion": "happy",
            "location": "garden",
        },
        {
            "speaker": "luna",
            "line": "Luna whispers softly that shared towers grow tall.",
            "caption": "Shared towers grow!",
            "emotion": "talking",
            "location": "garden",
        },
        {
            "speaker": "pipo",
            "line": "Friends stack yellow triangles gently right on top.",
            "caption": "Stacking yellow bricks!",
            "emotion": "happy",
            "location": "garden",
        },
        {
            "speaker": "grumpo",
            "line": "Whoa, our colorful bridge stayed balanced in breezes!",
            "caption": "Balanced bright bridge!",
            "emotion": "surprised",
            "location": "garden",
        },
        {
            "speaker": "bobo",
            "line": "Bobo places green arches by the flower gate.",
            "caption": "Green arches placed!",
            "emotion": "walking",
            "location": "garden",
        },
        {
            "speaker": "luna",
            "line": "Luna cheers loudly as bright castle banners wave.",
            "caption": "Castle banners wave!",
            "emotion": "happy",
            "location": "garden",
        },
        {
            "speaker": "grumpo",
            "line": "Friends laugh because building together feels truly awesome.",
            "caption": "Building together rules!",
            "emotion": "happy",
            "location": "garden",
        },
    ]
    base = _valid_8scene_story_dict()
    base["format_id"] = "moral_mini_story"
    base["hook"] = "Look at Grumpo guarding every block!"

    p_42 = json.loads(json.dumps(base))
    p_42["scenes"] = short_scenes[:4]
    p_58 = json.loads(json.dumps(base))
    p_58["scenes"] = short_scenes[:6]
    p_full = json.loads(json.dumps(base))
    p_full["scenes"] = short_scenes[:9]

    llm = _RawFakeLLM([json.dumps(p_42), json.dumps(p_58), json.dumps(p_full)])
    topic = TopicCandidate(
        topic_key="two_expand_pass",
        title="Grumpo Shares",
        theme="Sharing blocks together",
        format_id="moral_mini_story",
    )
    outcome = generate_validated_script(topic=topic, config=test_config, llm_provider=llm)
    assert outcome.attempt_number == 1  # expand rounds never consume the 3 regen attempts
    assert outcome.too_short_expanded_count == 2
    assert len(outcome.word_count_history) == 3
    assert outcome.word_count_history[0] < 68
    assert outcome.word_count_history[1] < 68
    assert outcome.word_count_history[2] >= 68
    # Verify explicit scene count + word length guidance asked in expand follow-ups
    assert "short scenes (6-9 words each)" in str(llm.feedbacks[1])
    assert "short scenes (6-9 words each)" in str(llm.feedbacks[2])
    assert any("word count" in rec.message.lower() for rec in caplog.records)

    # 2. If 2 expand rounds stay too short, regeneration attempts 2 and 3 still run cleanly!
    fallback_llm = _RawFakeLLM(
        [
            json.dumps(p_42),  # regen attempt 1 -> expand 1
            json.dumps(p_58),  # expand 1 -> expand 2
            json.dumps(p_58),  # expand 2 -> exhausted -> regen attempt 2
            "{invalid json",  # regen attempt 2 fails parse -> regen attempt 3
            json.dumps(p_full),  # regen attempt 3 succeeds!
        ]
    )
    outcome2 = generate_validated_script(
        topic=topic, config=test_config, llm_provider=fallback_llm
    )
    assert outcome2.attempt_number == 3
    assert outcome2.too_short_expanded_count == 2
    assert len(outcome2.word_count_history) == 4


def test_real_kaggle_llm_emotion_adjectives_map_cleanly(test_config: ConfigBundle) -> None:
    payload = _valid_story_raw_dict()
    adjectives = ["defensive", "enthusiastic", "agreeable", "thoughtful"]
    for idx, emo in enumerate(adjectives):
        payload["scenes"][idx]["emotion"] = emo
        payload["scenes"][idx]["location"] = "art_room" if idx % 2 == 0 else "starry_night_sky"

    parsed = parse_script_draft_json(
        json.dumps(payload),
        bible=test_config.character_bible,
        assets=test_config.assets,
    )
    mapped_emotions = [sc.emotion for sc in parsed.scenes]
    assert mapped_emotions == ["naughty_grin", "happy", "happy", "talking"]
    assert parsed.scenes[0].location == "playroom"
    assert parsed.scenes[1].location == "night_sky"

    payload["scenes"][0]["emotion"] = "knowledgeable"
    payload["scenes"][1]["emotion"] = "awed"
    parsed2 = parse_script_draft_json(
        json.dumps(payload),
        bible=test_config.character_bible,
        assets=test_config.assets,
    )
    assert parsed2.scenes[0].emotion == "talking"
    assert parsed2.scenes[1].emotion == "surprised"


def test_missing_comma_json_repair_and_sympathetic_emotion(test_config: ConfigBundle) -> None:
    raw_missing_comma = (
        '{\n'
        '  "title": "Sharing Blocks Makes Fun",\n'
        '  "format_id": "moral_mini_story",\n'
        '  "language": "en",\n'
        '  "hook": "Grumpo guards blocks!",\n'
        '  "hook_type": "conflict_hook",\n'
        '  "scenes": [\n'
        '    {\n'
        '      "speaker": "pipo",\n'
        '      "line": "Grumpo hid yellow blocks."\n'
        '      "caption": "Grumpo hid blocks!",\n'
        '      "emotion": "sympathetic",\n'
        '      "location": "playroom"\n'
        '    }\n'
        '    {\n'
        '      "speaker": "grumpo",\n'
        '      "line": "Mine! Wait till I build something tall!"\n'
        '      "caption": "Wait till I build!",\n'
        '      "emotion": "naughty_grin",\n'
        '      "location": "playroom"\n'
        '    }\n'
        '    {\n'
        '      "speaker": "luna",\n'
        '      "line": "Friends share bright wooden blocks so every tower shines!",\n'
        '      "caption": "Friends share blocks!",\n'
        '      "emotion": "happy",\n'
        '      "location": "playroom"\n'
        '    }\n'
        '  ],\n'
        '  "lesson": "Sharing makes towers tall.",\n'
        '  "description": "Friends learn sharing together.",\n'
        '  "hashtags": ["#PipoAndFriends", "#Shorts"]\n'
        '}\n'
    )
    parsed = parse_script_draft_json(
        raw_missing_comma,
        bible=test_config.character_bible,
        assets=test_config.assets,
    )
    assert len(parsed.scenes) == 3
    assert parsed.scenes[0].emotion == "sad"
    assert parsed.scenes[1].emotion == "naughty_grin"


def test_expand_guidance_for_8scene_short_lines_and_recommended_hook(
    test_config: ConfigBundle,
) -> None:
    from app.scripts.prompts import build_script_prompt

    fmt = test_config.formats.get_format("funny_moment")
    prompt = build_script_prompt(
        topic=TopicCandidate(
            topic_key="hook_hint_check",
            title="Trixy Muffins",
            theme="Telling the truth right away",
            format_id="funny_moment",
            metadata={"hook_type_hint": "mystery_giggle"},
        ),
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
        config_dir=test_config.config_dir,
    )
    assert '"hook_type": "mystery_giggle"' in prompt

    # 8 scenes with tiny ~4-word lines should instruct expanding lines, not >10 scenes
    eight_tiny = _valid_8scene_story_dict()
    eight_tiny["hook"] = "Who dropped muffin crumbs?"
    eight_tiny["hook_type"] = "mystery_giggle"
    eight_tiny["format_id"] = "funny_moment"
    eight_tiny["scenes"] = [
        {
            "speaker": "pipo" if i % 2 == 0 else "trixy",
            "line": f"Tiny step {i}!",
            "caption": "Tiny step!",
            "emotion": "surprised" if i == 0 else "happy",
            "location": "kitchen",
        }
        for i in range(8)
    ]

    eight_full = _valid_8scene_story_dict()
    eight_full["hook"] = "Wait! Whose blue footprints are by the jar?"
    eight_full["hook_type"] = "mystery_giggle"
    eight_full["format_id"] = "funny_moment"
    eight_full["scenes"] = [
        {
            "speaker": "pipo" if i % 2 == 0 else "trixy",
            "line": (
                "Look at those footprints!"
                if i == 0
                else (
                    "Okay, it was me! Those warm muffins smelled so good!"
                    if i == 3
                    else f"Friends counted shiny muffin scene {i} with big bright smiles!"
                )
            ),
            "caption": "Muffin clues!",
            "emotion": "surprised" if i == 0 else "happy",
            "location": "kitchen",
        }
        for i in range(9)
    ]

    llm = _RawFakeLLM([json.dumps(eight_tiny), json.dumps(eight_full)])
    outcome = generate_validated_script(
        topic=TopicCandidate(
            topic_key="expand_8sc_short_lines",
            title="Trixy Muffins",
            theme="Telling the truth right away",
            format_id="funny_moment",
            metadata={"hook_type_hint": "mystery_giggle"},
        ),
        config=test_config,
        llm_provider=llm,
    )
    assert outcome.attempt_number == 1
    assert outcome.too_short_expanded_count == 1
    assert "do NOT exceed 10 scenes!" in str(llm.feedbacks[1])
    assert "Scenes 2, 3, 4, 5, 6, 7, 8 have <8 words" in str(llm.feedbacks[1])


def test_fuzzy_typos_collective_speaker_and_unknown_still_rejected(
    test_config: ConfigBundle,
) -> None:
    payload = _valid_story_raw_dict()
    payload["scenes"][0]["emotion"] = "talkng"
    payload["scenes"][1]["emotion"] = "understanding"
    payload["scenes"][2]["speaker"] = "boboo"
    payload["scenes"][3]["speaker"] = "all"

    parsed = parse_script_draft_json(
        json.dumps(payload),
        bible=test_config.character_bible,
        assets=test_config.assets,
    )
    assert parsed.scenes[0].emotion == "talking"
    assert parsed.scenes[1].emotion == "talking"
    assert parsed.scenes[2].speaker_id == "bobo"
    assert parsed.scenes[3].speaker_id == "pipo"

    # Totally unknown speakers or bogus emotions must STILL fail cleanly
    bad_speaker = json.loads(json.dumps(payload))
    bad_speaker["scenes"][0]["speaker"] = "mickey_mouse"
    with pytest.raises(ScriptParseError):
        parse_script_draft_json(
            json.dumps(bad_speaker),
            bible=test_config.character_bible,
            assets=test_config.assets,
        )

    bad_emo = json.loads(json.dumps(payload))
    bad_emo["scenes"][0]["emotion"] = "pineapple"
    with pytest.raises(ScriptParseError):
        parse_script_draft_json(
            json.dumps(bad_emo),
            bible=test_config.character_bible,
            assets=test_config.assets,
        )


