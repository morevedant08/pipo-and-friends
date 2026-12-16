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
from app.scripts.generator import generate_validated_script, replay_raw_script
from app.scripts.parser import (
    MOTION_EFFECT_CYCLE,
    ScriptParseError,
    parse_script_draft_json,
    redact_secrets,
)
from app.scripts.prompts import build_script_prompt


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
    assert draft.scenes[0].emotion == "surprised"  # "curious" -> "surprised"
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

    joined_logs = capsys.readouterr().out
    assert str(saved_files[0]) in joined_logs
    assert "KGAT_fake123456789" not in joined_logs


def test_retry_feedback_lists_allowed_options_and_recovers(
    test_config: ConfigBundle,
    tmp_path: Path,
) -> None:
    bad_payload = _valid_story_raw_dict()
    bad_payload["scenes"][0]["emotion"] = "floating"
    good_payload = _valid_story_raw_dict()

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

    good_payload = _valid_story_raw_dict()
    good_payload["scenes"][0]["motion_effect"] = "zoom in"
    good_file = tmp_path / "good_attempt1.txt"
    good_file.write_text("```json\n" + json.dumps(good_payload) + "\n```", encoding="utf-8")

    rc_good = cli_main(["script-replay", str(good_file)])
    out_good = capsys.readouterr().out
    assert rc_good == 0
    assert "Result: PASS" in out_good
    assert "zoom_in" in out_good

    bad_payload = _valid_story_raw_dict()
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
    stdout_buf = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout_buf)

    root_logger = logging.getLogger()
    root_extra = logging.StreamHandler(stdout_buf)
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

    assert stdout_buf.getvalue().count("unique-line-check") == 1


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
    good_raw = json.dumps(_valid_story_raw_dict())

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
