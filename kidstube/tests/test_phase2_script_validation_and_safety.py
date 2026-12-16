"""Phase 2 tests for validation retries, variety guard, bad LLM mock, and safety checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ConfigBundle
from app.db.models import SafetyResult, Script, Topic, Video
from app.pipeline.batch import run_batch_pipeline
from app.pipeline.runner import TopicSkippedError, execute_single_video_job
from app.providers.base import LLMProvider
from app.providers.factory import ProviderRegistry, build_providers
from app.providers.local_hf_llm import parse_script_draft_json
from app.providers.mock_llm import MockLLMProvider
from app.publish.review_queue import list_review_items
from app.safety.checker import BasicFrameSafetyChecker, check_script_safety
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import SafetyJudgeVerdict, ScriptDraft, TopicCandidate, VisualAsset
from app.scripts.generator import ScriptRejectedError, generate_validated_script
from app.scripts.validator import PROMPT_EXAMPLE_LINES, validate_script_draft
from app.scripts.variety import compute_ngram_similarity, draft_to_ref


class _ScriptedFakeLLM(LLMProvider):
    """Test double simulating 'bad LLM' outputs across retry attempts."""

    def __init__(
        self,
        responses: list[
            Callable[[TopicCandidate, FormatConfig, CharacterBible], ScriptDraft | str]
        ],
        judge_verdict: SafetyJudgeVerdict | None = None,
    ) -> None:
        self._responses = responses
        self._judge_verdict = judge_verdict or SafetyJudgeVerdict(verdict="pass")
        self.calls = 0
        self.feedback_history: list[str | None] = []

    @property
    def provider_name(self) -> str:
        return "bad_test_llm"

    def extract_theme(self, raw_trend_text: str) -> str:
        return f"Original theme: {raw_trend_text}"

    def generate_script(
        self,
        topic: TopicCandidate,
        format_cfg: FormatConfig,
        bible: CharacterBible,
        audience: AudienceSettings,
        language: str = "en",
        feedback: str | None = None,
    ) -> tuple[ScriptDraft, str]:
        self.feedback_history.append(feedback)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        outcome = self._responses[idx](topic, format_cfg, bible)
        if isinstance(outcome, str):
            return parse_script_draft_json(outcome), f"fake_prompt_attempt_{self.calls}"
        return outcome, f"fake_prompt_attempt_{self.calls}"

    def judge_script_safety(
        self,
        script: ScriptDraft,
        bible: CharacterBible,
        audience: AudienceSettings,
        judge_prompt: str,
    ) -> SafetyJudgeVerdict:
        return self._judge_verdict


def _good_draft(
    test_config: ConfigBundle,
    format_id: str = "moral_mini_story",
    variant: int = 0,
) -> ScriptDraft:
    fmt = test_config.formats.get_format(format_id)
    topic = TopicCandidate(
        topic_key=f"good_{format_id}_{variant}",
        title=f"Good Story {variant}",
        theme="Kindness and sharing",
        format_id=format_id,
        metadata={"mock_variant": variant},
    )
    draft, _ = MockLLMProvider().generate_script(
        topic=topic,
        format_cfg=fmt,
        bible=test_config.character_bible,
        audience=test_config.settings.audience,
    )
    return draft


@pytest.mark.parametrize(
    ("case_name", "expected_tag"),
    [
        ("invalid_json", "invalid_json"),
        ("too_short", "word_count"),
        ("unknown_char", "unknown_character"),
        ("catchphrase_mismatch", "catchphrase_mismatch"),
        ("complex_reading_level", "reading_level"),
        ("blocked_brand", "blocked_brand"),
        ("scary_content", "safety_fear"),
    ],
)
def test_bad_llm_outputs_caught_retried_and_recovered(
    test_config: ConfigBundle,
    case_name: str,
    expected_tag: str,
) -> None:
    good = _good_draft(test_config, format_id="moral_mini_story", variant=0)

    def make_bad(
        topic: TopicCandidate, fmt: FormatConfig, bible: CharacterBible
    ) -> ScriptDraft | str:
        if case_name == "invalid_json":
            return "{broken json without closing brace"
        if case_name == "too_short":
            short_scenes = [
                sc.model_copy(update={"line": "Hi friend! Look!"}) for sc in good.scenes[:3]
            ]
            return good.model_copy(update={"hook": "Hey look!", "scenes": short_scenes})
        if case_name == "unknown_char":
            bad_scenes = list(good.scenes)
            bad_scenes[1] = bad_scenes[1].model_copy(
                update={"speaker_id": "mystery_alien", "speaker_name": "Mystery Alien"}
            )
            return good.model_copy(update={"scenes": bad_scenes})
        if case_name == "catchphrase_mismatch":
            bad_scenes = list(good.scenes)
            bad_scenes[1] = bad_scenes[1].model_copy(
                update={"line": "Fun fact time! Bobo wants to stack big colourful blocks today!"}
            )
            return good.model_copy(update={"scenes": bad_scenes})
        if case_name == "complex_reading_level":
            complex_line = (
                "Notwithstanding our extraordinary architectural ambitions regarding "
                "collaborative block-stacking methodology, multidimensional equilibrium "
                "requires comprehensive thermodynamic coordination throughout every "
                "interconnected structural subassembly."
            )
            bad_scenes = [
                sc.model_copy(update={"line": complex_line}) for sc in good.scenes
            ]
            return good.model_copy(update={"scenes": bad_scenes})
        if case_name == "blocked_brand":
            bad_scenes = list(good.scenes)
            bad_scenes[2] = bad_scenes[2].model_copy(
                update={"line": "Let us share a cold Coca-Cola bottle together after playing!"}
            )
            return good.model_copy(update={"scenes": bad_scenes})
        # scary_content
        bad_scenes = list(good.scenes)
        bad_scenes[1] = bad_scenes[1].model_copy(
            update={
                "line": "A scary nightmare ghost chased everyone through the dark haunted room!"
            }
        )
        return good.model_copy(update={"scenes": bad_scenes})

    llm = _ScriptedFakeLLM([make_bad, lambda *_args: good])
    topic = TopicCandidate(
        topic_key=f"bad_{case_name}",
        title="Sharing Blocks",
        theme="Sharing is fun",
        format_id="moral_mini_story",
    )
    outcome = generate_validated_script(topic=topic, config=test_config, llm_provider=llm)
    assert outcome.attempt_number == 2
    assert llm.calls == 2
    assert llm.feedback_history[0] is None
    assert llm.feedback_history[1] is not None
    assert expected_tag in llm.feedback_history[1]


def test_repeated_script_rejected_and_names_catchphrases_excluded_from_similarity(
    test_config: ConfigBundle,
) -> None:
    d1 = _good_draft(test_config, format_id="moral_mini_story", variant=0)
    d2_different = _good_draft(test_config, format_id="moral_mini_story", variant=1)

    # Identical script fails similarity against d1, recovers when variant 1 is returned on retry
    llm = _ScriptedFakeLLM([lambda *_a: d1, lambda *_a: d2_different])
    topic = TopicCandidate(
        topic_key="repeat_test",
        title="Another Story",
        theme="Sharing",
        format_id="moral_mini_story",
    )
    outcome = generate_validated_script(
        topic=topic,
        config=test_config,
        llm_provider=llm,
        recent_scripts=[draft_to_ref(d1)],
    )
    assert outcome.attempt_number == 2
    assert llm.feedback_history[1] is not None
    assert "similarity_too_high" in llm.feedback_history[1]

    # Verify character names & catchphrases are excluded from n-gram similarity:
    # Distinct mini-stories sharing the same cast & catchphrases must stay well below 0.45
    sim = compute_ngram_similarity(
        d1.all_spoken_text,
        d2_different.all_spoken_text,
        bible=test_config.character_bible,
    )
    assert sim < test_config.settings.safety.similarity_threshold

    # Verify scripts sharing ONLY character names & catchphrases do not falsely inflate similarity
    text_a = (
        "Pipo: Ooh, let's find out! Luna: Fun fact time! Bobo: Oopsie! Let's help! "
        "Apples grow on sunny garden trees in spring."
    )
    text_b = (
        "Pipo: Ooh, let's find out! Luna: Fun fact time! Bobo: Oopsie! Let's help! "
        "Balloons float above blue ocean waves today."
    )
    assert compute_ngram_similarity(text_a, text_b, test_config.character_bible) == 0.0


def test_soft_hook_diversity_rule_configurable_and_bounded(test_config: ConfigBundle) -> None:
    updated_safety = test_config.settings.safety.model_copy(
        update={
            "hook_diversity_max_count": 2,
            "hook_diversity_window": 4,
            "max_script_retries": 3,
        }
    )
    cfg = replace(
        test_config,
        settings=test_config.settings.model_copy(update={"safety": updated_safety}),
    )

    d_variant0 = _good_draft(cfg, format_id="fun_fact", variant=0)  # curiosity_question
    d_variant1 = _good_draft(cfg, format_id="fun_fact", variant=1)  # curiosity_question
    d_variant2 = _good_draft(cfg, format_id="fun_fact", variant=2)  # festive_wonder

    # 2 prior curiosity_question scripts: 3rd exceeds max=2 in window=4 -> rejected -> retries
    recent = [draft_to_ref(d_variant0), draft_to_ref(d_variant1)]
    # Attempt 1 reuses curiosity_question (different plot), attempt 2 switches to festive_wonder
    d_curious_unique = d_variant2.model_copy(update={"hook_type": "curiosity_question"})
    llm = _ScriptedFakeLLM([lambda *_a: d_curious_unique, lambda *_a: d_variant2])
    topic = TopicCandidate(
        topic_key="hook_div",
        title="Rainbow Science",
        theme="Rainbows",
        format_id="fun_fact",
    )
    outcome = generate_validated_script(
        topic=topic, config=cfg, llm_provider=llm, recent_scripts=recent
    )
    assert outcome.attempt_number == 2
    assert llm.feedback_history[1] is not None
    assert "hook_diversity" in llm.feedback_history[1]

    # When LLM never switches hook_type, bounded at 3 attempts (never infinite loop)
    always_same_hook = _ScriptedFakeLLM([lambda *_a: d_curious_unique])
    with pytest.raises(ScriptRejectedError) as exc_info:
        generate_validated_script(
            topic=topic, config=cfg, llm_provider=always_same_hook, recent_scripts=recent
        )
    assert exc_info.value.attempts == 3
    assert always_same_hook.calls == 3
    assert exc_info.value.reason_category == "hook_diversity"


@pytest.mark.slow
def test_skipped_topic_persisted_on_topic_and_checkpoint_without_rendering(
    tiny_test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    good = _good_draft(tiny_test_config, format_id="moral_mini_story", variant=0)
    scary_draft = good.model_copy(
        update={
            "scenes": [
                good.scenes[0],
                good.scenes[1].model_copy(
                    update={"line": "A terrifying haunted ghost screamed in the dark basement!"}
                ),
                *good.scenes[2:],
            ]
        }
    )

    class _ConditionalLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "conditional_llm"

        def extract_theme(self, raw_trend_text: str) -> str:
            return raw_trend_text

        def generate_script(
            self,
            topic: TopicCandidate,
            format_cfg: FormatConfig,
            bible: CharacterBible,
            audience: AudienceSettings,
            language: str = "en",
            feedback: str | None = None,
        ) -> tuple[ScriptDraft, str]:
            # Seed 0 ("sharing_blocks") fails safety every attempt; seed 1 succeeds
            if topic.metadata.get("seed_id") == "sharing_blocks":
                return scary_draft, "prompt_scary"
            return _good_draft(tiny_test_config, format_id=format_cfg.id, variant=0), "prompt_ok"

    base_providers = build_providers(tiny_test_config)
    custom_providers = ProviderRegistry(
        llm=_ConditionalLLM(),
        tts=base_providers.tts,
        image=base_providers.image,
        youtube=base_providers.youtube,
    )

    # Single job: skips topic after 3 attempts and creates zero Video rows
    with pytest.raises(TopicSkippedError) as skip_exc:
        execute_single_video_job(
            config=tiny_test_config,
            session=db_session,
            topic_seed_id="sharing_blocks",
            providers=custom_providers,
        )
    assert skip_exc.value.attempts == 3
    assert skip_exc.value.skip_category == "safety_fear"

    skipped_topic = db_session.scalar(select(Topic).where(Topic.id == skip_exc.value.topic_id))
    assert skipped_topic is not None
    assert skipped_topic.status == "skipped"
    assert skipped_topic.metadata_json["skip_category"] == "safety_fear"
    assert "safety_fear" in skipped_topic.metadata_json["skip_reason"]
    assert db_session.scalars(select(Video)).all() == []

    # Batch run: index 0 skipped (reason recorded), index 1 completes!
    batch_out = tmp_path / "batch_skip"
    summary = run_batch_pipeline(
        config=tiny_test_config,
        session=db_session,
        n=2,
        out_dir=batch_out,
        providers=custom_providers,
    )
    assert summary.total_completed == 1
    assert summary.skipped_count == 1
    assert summary.skip_counts_by_reason == {"safety_fear": 1}

    ckpt_text = Path(summary.checkpoint_path).read_text(encoding="utf-8")
    assert "safety_fear" in ckpt_text
    assert "skipped_indices" in ckpt_text


@pytest.mark.slow
def test_fun_fact_uncertain_claim_flagged_in_safety_results_and_review_queue(
    tiny_test_config: ConfigBundle, db_session: Session
) -> None:
    execution = execute_single_video_job(
        config=tiny_test_config,
        session=db_session,
        topic_seed_id="why_stars_twinkle",
    )
    assert execution.safety_flagged is True
    assert any("factual" in r.lower() or "always" in r.lower() for r in execution.safety_reasons)

    safety_rows = db_session.scalars(
        select(SafetyResult).where(SafetyResult.video_id == execution.summary.video_id)
    ).all()
    assert any(r.stage == "script" and r.flagged_for_review for r in safety_rows)

    queue_items = list_review_items(db_session)
    assert len(queue_items) == 1
    assert queue_items[0]["safety_flagged"] is True
    assert len(queue_items[0]["safety_reasons"]) >= 1


@pytest.mark.slow
def test_llm_judge_fail_blocks_script_and_frame_safety_blocks_render(
    tiny_test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    good = _good_draft(tiny_test_config, format_id="moral_mini_story", variant=0)
    failing_judge = SafetyJudgeVerdict(
        verdict="fail", reasons=["Imitable unsafe jumping stunt implied."]
    )
    llm_fail = _ScriptedFakeLLM([lambda *_a: good], judge_verdict=failing_judge)
    safety_res = check_script_safety(good, tiny_test_config, llm_provider=llm_fail)
    assert safety_res.passed is False
    assert safety_res.flagged_for_review is True
    assert any("safety_llm_judge" in r for r in safety_res.reasons)

    # Frame safety check catches blank/solid-black PNG before FFmpeg render is ever called
    class _BlankFrameChecker(BasicFrameSafetyChecker):
        def check_frames(
            self,
            title_asset: VisualAsset,
            scene_assets: list[VisualAsset] | tuple[VisualAsset, ...],
            script: ScriptDraft,
            config: ConfigBundle,
        ):
            # Overwrite title image with solid black image so BasicFrameSafetyChecker fails it
            w, h = config.settings.render.width, config.settings.render.height
            Image.new("RGB", (w, h), (0, 0, 0)).save(title_asset.image_path)
            return super().check_frames(title_asset, scene_assets, script, config)

    with pytest.raises(TopicSkippedError) as frame_exc:
        execute_single_video_job(
            config=tiny_test_config,
            session=db_session,
            topic_seed_id="sharing_blocks",
            frame_checker=_BlankFrameChecker(),
        )
    assert frame_exc.value.skip_category == "frame_blank_or_dark"
    assert db_session.scalars(select(Video)).all() == []
    frame_safety_rows = db_session.scalars(
        select(SafetyResult).where(SafetyResult.stage == "frames")
    ).all()
    assert len(frame_safety_rows) == 1
    assert frame_safety_rows[0].passed is False
    script_row = db_session.scalars(select(Script)).first()
    assert script_row is not None
    assert script_row.status == "rejected"


@pytest.mark.parametrize("example_line", PROMPT_EXAMPLE_LINES)
def test_copied_prompt_example_line_is_rejected(
    test_config: ConfigBundle,
    example_line: str,
) -> None:
    good = _good_draft(test_config, format_id="moral_mini_story", variant=0)
    bad_scenes = list(good.scenes)
    bad_scenes[0] = bad_scenes[0].model_copy(update={"line": example_line})
    copied = good.model_copy(update={"scenes": bad_scenes})

    topic = TopicCandidate(
        topic_key="copied_ex",
        title="Sharing Blocks",
        theme="Sharing is fun",
        format_id="moral_mini_story",
    )
    res = validate_script_draft(draft=copied, topic=topic, config=test_config)
    assert res.passed is False
    assert any(err.startswith("[copied_example]") for err in res.hard_errors)
