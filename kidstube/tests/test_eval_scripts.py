"""Tests for `kidstube eval-scripts --n 20` reporting and mock disclaimer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.cli import main as cli_main
from app.core.config import ConfigBundle
from app.providers.base import LLMProvider
from app.providers.mock_llm import MockLLMProvider
from app.schemas.config import AudienceSettings, CharacterBible, FormatConfig
from app.schemas.pipeline import ScriptDraft, TopicCandidate
from app.scripts.eval import MOCK_EVAL_DISCLAIMER, run_script_evaluation


def test_eval_scripts_n20_mock_reports_variety_and_disclaimer(test_config: ConfigBundle) -> None:
    report = run_script_evaluation(config=test_config, n=20)
    assert report.requested_n == 20
    assert report.is_mock is True
    assert "not real llm model quality" in report.notice.lower()
    assert report.notice == MOCK_EVAL_DISCLAIMER
    assert report.passed_count == 20
    assert report.skipped_count == 0
    assert report.pass_rate == 1.0
    assert report.avg_attempts == 1.0
    assert report.flagged_count >= 1
    assert report.variety_stats["unique_formats"] == 7
    assert report.variety_stats["unique_hook_types"] >= 5
    assert (
        report.variety_stats["peak_similarity"]
        < test_config.settings.safety.similarity_threshold
    )


def test_eval_scripts_reports_retries_and_rejections_with_flaky_llm(
    test_config: ConfigBundle,
) -> None:
    mock = MockLLMProvider()

    class _FlakyLLM(LLMProvider):
        def __init__(self) -> None:
            self.seen_topics: dict[str, int] = {}

        @property
        def provider_name(self) -> str:
            return "flaky_test_llm"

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
            count = self.seen_topics.get(topic.topic_key, 0) + 1
            self.seen_topics[topic.topic_key] = count
            draft, prompt = mock.generate_script(
                topic=topic,
                format_cfg=format_cfg,
                bible=bible,
                audience=audience,
                language=language,
                feedback=feedback,
            )
            # First topic fails all 3 attempts with blocked brand; 2nd topic recovers on attempt 2
            if topic.topic_key.startswith("eval_01_"):
                bad_scenes = list(draft.scenes)
                bad_scenes[0] = bad_scenes[0].model_copy(
                    update={"line": "Look at this shiny Nike shoe and Lego box!"}
                )
                return draft.model_copy(update={"scenes": bad_scenes}), prompt
            if topic.topic_key.startswith("eval_02_") and count == 1:
                return draft.model_copy(update={"scenes": draft.scenes[:3]}), prompt
            return draft, prompt

    report = run_script_evaluation(config=test_config, n=4, llm_provider=_FlakyLLM())
    assert report.is_mock is False
    assert report.skipped_count == 1
    assert report.passed_count == 3
    assert report.avg_attempts > 1.0
    assert "blocked_brand" in report.rejection_reasons
    assert "word_count" in report.rejection_reasons


def test_cli_eval_scripts_writes_json_and_prints_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "eval_report.json"
    exit_code = cli_main(["eval-scripts", "--n", "20", "--out", str(out_json)])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "NOT real LLM model quality" in captured.out
    assert "Pass rate:" in captured.out
    assert "Variety stats:" in captured.out

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["requested_n"] == 20
    assert saved["is_mock"] is True
    assert "NOT real LLM model quality" in saved["notice"]
