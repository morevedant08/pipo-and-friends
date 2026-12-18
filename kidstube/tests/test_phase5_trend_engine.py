"""Phase 5 Trend Engine tests: free collectors, safety filters, dedup, mix weights, CLI, API."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.cli import main as cli_main
from app.core.config import ConfigBundle, EnvSettings
from app.db.models import Script, Topic
from app.db.session import create_db_engine, create_session_factory, init_db
from app.pipeline.runner import prepare_video_script_stage
from app.providers.base import LLMProvider
from app.providers.factory import build_providers
from app.schemas.config import FestivalConfig
from app.schemas.pipeline import (
    BatchCheckpointItem,
    MockRunSummary,
    RenderResult,
    ScriptDraft,
    TopicCandidate,
    TrendSignal,
)
from app.topics.collectors import collect_festival_signals, collect_google_trends_rss_signals
from app.topics.selector import (
    _allocate_category_slots,
    select_batch_topics,
)
from app.topics.trends import (
    add_manual_topic,
    compute_topic_similarity,
    evaluate_signal_safety_and_relevance,
    load_trend_pool,
    refresh_trend_candidates,
)

_FAKE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:ht="https://trends.google.com/trending/rss">
  <channel>
    <item>
      <title>Why Do Rainbows Form After Rain</title>
      <description>Sunlight passes through raindrops making rainbow colours for kids.</description>
      <ht:approx_traffic>200,000+</ht:approx_traffic>
    </item>
    <item>
      <title>Celebrity Divorce Scandal Update</title>
      <description>Hollywood breaking news gossip.</description>
      <ht:approx_traffic>500,000+</ht:approx_traffic>
    </item>
    <item>
      <title>Mickey Mouse Disney Park Ticket Deal</title>
      <description>Theme park discount ticket announcement.</description>
      <ht:approx_traffic>100,000+</ht:approx_traffic>
    </item>
    <item>
      <title>Murder Trial Verdict Live</title>
      <description>Court news coverage.</description>
      <ht:approx_traffic>300,000+</ht:approx_traffic>
    </item>
  </channel>
</rss>
"""


def _clone_bundle_with_root(
    base_cfg: ConfigBundle, tmp_path: Path, db_url: str = ""
) -> ConfigBundle:
    settings_copy = base_cfg.settings.model_copy(
        update={
            "topics": base_cfg.settings.topics.model_copy(
                update={"pool_file": str(tmp_path / "trend_pool.yaml")}
            )
        }
    )
    env_copy = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=db_url or base_cfg.env.database_url,
    )
    return ConfigBundle(
        root_dir=tmp_path,
        config_dir=base_cfg.config_dir,
        env=env_copy,
        settings=settings_copy,
        character_bible=base_cfg.character_bible,
        formats=base_cfg.formats,
        languages=base_cfg.languages,
        festivals=base_cfg.festivals,
        blocklist=base_cfg.blocklist,
        assets=base_cfg.assets,
        trends=base_cfg.trends,
    )


def _fake_fetcher(url: str, _timeout: int) -> str:
    if "suggestqueries.google.com" in url:
        return json.dumps(
            [
                "why do animals",
                [
                    "why do animals hibernate for kids",
                    "animal quiz for kids",
                    "elsa frozen song",
                ],
            ]
        )
    if "trends.google.com/trending/rss" in url:
        if "geo=FAIL" in url:
            raise OSError("Simulated offline timeout")
        return _FAKE_RSS_XML
    return ""


def test_festival_calendar_window_and_year_rollover(test_config: ConfigBundle) -> None:
    # Dec 16 falls within winter_sharing (Dec 20, lead_days=10); earth_day (Apr 22) does not
    dec16_signals = collect_festival_signals(test_config, reference_date=date(2026, 12, 16))
    ids = {str(s.metadata["festival_id"]) for s in dec16_signals}
    assert "winter_sharing" in ids
    assert "earth_day" not in ids
    winter_sig = next(s for s in dec16_signals if s.metadata["festival_id"] == "winter_sharing")
    assert 0.65 <= winter_sig.signal_score <= 1.0
    assert winter_sig.metadata["days_until"] == 4

    # Verify Dec 28 -> Jan 2 year rollover
    jan_fest = FestivalConfig(
        id="new_year_kindness",
        name="New Year Sharing Goals",
        month=1,
        day=2,
        lead_days=7,
        countries=["US"],
        theme_prompt="Making tiny cheerful kindness wishes with friends",
        suggested_format="moral_mini_story",
    )
    rollover_cfg = ConfigBundle(
        root_dir=test_config.root_dir,
        config_dir=test_config.config_dir,
        env=test_config.env,
        settings=test_config.settings,
        character_bible=test_config.character_bible,
        formats=test_config.formats,
        languages=test_config.languages,
        festivals=test_config.festivals.model_copy(update={"festivals": [jan_fest]}),
        blocklist=test_config.blocklist,
        assets=test_config.assets,
        trends=test_config.trends,
    )
    dec28 = collect_festival_signals(rollover_cfg, reference_date=date(2026, 12, 28))
    assert len(dec28) == 1
    assert dec28[0].metadata["days_until"] == 5


def test_collectors_safety_ip_offtopic_filter_and_fallback(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    cfg = _clone_bundle_with_root(test_config, tmp_path)

    # RSS network warning degrades gracefully without crashing
    rss_sigs, rss_warnings = collect_google_trends_rss_signals(
        cfg, countries=["FAIL", "US"], fetcher=_fake_fetcher
    )
    assert len(rss_warnings) == 1
    assert any("Rainbows" in s.raw_title for s in rss_sigs)

    # Explicit signal safety gate rejects copyrighted IP, brands, news, and violence
    ip_sig = TrendSignal(
        raw_title="Frozen Elsa Song",
        source="youtube_suggest",
        signal_score=0.9,
    )
    ok_ip, kind_ip, _ = evaluate_signal_safety_and_relevance(ip_sig, cfg)
    assert not ok_ip and kind_ip == "safety"

    news_sig = TrendSignal(
        raw_title="Stock Market Crash Today",
        source="google_trends_rss",
        signal_score=0.9,
    )
    ok_news, kind_news, _ = evaluate_signal_safety_and_relevance(news_sig, cfg)
    assert not ok_news and kind_news == "offtopic"

    summary = refresh_trend_candidates(
        cfg,
        db_session,
        offline=False,
        countries=["US"],
        fetcher=_fake_fetcher,
        save_pool=True,
    )
    # Rejected signals cover: elsa frozen (safety), Mickey Mouse/Disney (safety), Murder (safety),
    # Celebrity Divorce Scandal (offtopic). Safe kids items accepted & saved!
    assert summary.rejected_safety >= 3
    assert summary.rejected_offtopic >= 1
    assert summary.accepted_candidates >= 2
    assert summary.pool_file is not None and Path(summary.pool_file).exists()

    titles = [c.title for c in summary.candidates]
    assert any("Hibernate" in t for t in titles)
    assert any("Rainbows" in t for t in titles)
    assert all("Mickey" not in t and "Divorce" not in t and "Murder" not in t for t in titles)


def test_topic_deduplication_and_custom_extract_theme(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    cfg = _clone_bundle_with_root(test_config, tmp_path)

    # Similarity helper strips cast names/stop-words and detects near-duplicate block tower topics
    sim = compute_topic_similarity(
        "Grumpo Learns to Share the Tallest Block Tower",
        "Sharing toys makes building towers twice as tall",
        "Sharing Towers Twice as Tall",
        "Grumpo learns sharing makes block towers taller and more fun",
        cfg.character_bible,
    )
    assert sim >= 0.40

    # Seed existing DB Topic so near-duplicate signal during refresh gets deduplicated
    db_session.add(
        Topic(
            topic_key="existing_hibernate",
            title="Why Do Animals Hibernate",
            theme="Cozy winter sleep habits of animals in the forest.",
            format_id="fun_fact",
            category="trend_seasonal",
            source="youtube_suggest",
            score=0.8,
            status="selected",
            metadata_json={},
        )
    )
    db_session.commit()

    class _FakeLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "fake_local"

        def generate_script(self, *args: Any, **kwargs: Any) -> tuple[ScriptDraft, str]:
            raise NotImplementedError

        def extract_theme(self, raw_trend_text: str) -> str:
            return f"Joyful kid discovery about: {raw_trend_text[:40]}"

    summary = refresh_trend_candidates(
        cfg,
        db_session,
        offline=False,
        countries=["US"],
        fetcher=_fake_fetcher,
        llm_provider=_FakeLLM(),
    )
    assert summary.deduplicated >= 1
    assert not any("Hibernate" in c.title for c in summary.candidates)
    rainbow = next(c for c in summary.candidates if "Rainbows" in c.title)
    assert rainbow.theme.startswith("Joyful kid discovery about:")


def test_mix_weights_allocation_pool_sync_and_batch_topic_selection(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    slots = _allocate_category_slots(
        6, {"evergreen": 0.70, "trend_seasonal": 0.20, "experiment": 0.10}
    )
    assert slots == {"evergreen": 4, "trend_seasonal": 1, "experiment": 1}

    cfg = _clone_bundle_with_root(test_config, tmp_path)
    # Seed a script with common hook_type so experiment picks a less-used hook_type
    seed_topic = Topic(
        topic_key="prev_t1",
        title="Grumpo Learns to Share the Tallest Block Tower",
        theme="Sharing toys makes towers taller.",
        format_id="moral_mini_story",
        category="evergreen",
        source="evergreen_seed",
        status="selected",
        metadata_json={},
    )
    db_session.add(seed_topic)
    db_session.flush()
    db_session.add(
        Script(
            topic_id=seed_topic.id,
            title=seed_topic.title,
            format_id="moral_mini_story",
            hook="Mine! No!",
            hook_type="curiosity_question",
            scenes_json=[],
            lesson_or_fact="Sharing is fun!",
            description="Sharing",
        )
    )
    db_session.commit()

    # Save trends to pool YAML, then clear DB candidate rows to simulate clean Kaggle checkout
    refresh = refresh_trend_candidates(
        cfg, db_session, offline=False, countries=["US"], fetcher=_fake_fetcher, save_pool=True
    )
    assert refresh.accepted_candidates >= 2
    assert len(load_trend_pool(cfg)) >= 2

    # Remove DB trend candidate rows so selection reads directly from tracked trend_pool.yaml
    for row in db_session.scalars(select(Topic).where(Topic.status == "candidate")).all():
        db_session.delete(row)
    db_session.commit()

    plan = select_batch_topics(cfg, db_session, n=6, include_live_festivals=False)
    assert len(plan.selected) == 6
    assert plan.category_counts == {"evergreen": 4, "trend_seasonal": 1, "experiment": 1}
    # Distinct formats & no sharing_blocks duplicate
    titles = [c.title for c in plan.selected]
    assert "Grumpo Learns to Share the Tallest Block Tower" not in titles
    assert len(set(titles)) == 6
    exp_item = next(c for c in plan.selected if c.category == "experiment")
    assert exp_item.metadata.get("hook_type_hint") != "curiosity_question"


def test_prepare_script_stage_marks_trend_candidate_selected_and_cli_api(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "phase5_cli.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _clone_bundle_with_root(test_config, tmp_path, db_url=db_url)
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)

    with SessionLocal() as session:
        # Manual add blocks IP terms
        with pytest.raises(ValueError, match="blocklist"):
            add_manual_topic(
                cfg,
                session,
                title="Mickey Mouse Picnic",
                theme="Mickey goes to park",
                format_id="moral_mini_story",
            )
        added = add_manual_topic(
            cfg,
            session,
            title="How Honeybees Make Sweet Golden Honey",
            theme="Gentle bee pollination story with Pipo and Luna.",
            format_id="fun_fact",
            category="trend_seasonal",
            hook_type_hint="curiosity_question",
        )
        topic_id = int(added["id"])

        plan = select_batch_topics(cfg, session, n=2)
        trend_pick = next(c for c in plan.selected if c.category == "trend_seasonal")
        assert trend_pick.metadata.get("source_topic_id") == topic_id

        providers = build_providers(cfg)
        prepared = prepare_video_script_stage(
            config=cfg,
            session=session,
            topic_candidate=trend_pick,
            work_root_dir=tmp_path / "work",
            providers=providers,
        )
        assert prepared.topic_row.source in {"manual_curated", "festival_calendar", "seasonal_seed"}
        src_row = session.get(Topic, topic_id)
        assert src_row is not None and src_row.status == "selected"

    # CLI offline refresh + list + reject/approve + plan
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr("app.cli.load_config", lambda **_k: cfg)
    _ = capsys.readouterr()
    assert cli_main(["topics", "refresh", "--offline", "--save-pool", "--json"]) == 0
    ref_out = json.loads(capsys.readouterr().out)
    assert "accepted_candidates" in ref_out

    assert cli_main(["topics", "list", "--json"]) == 0
    list_rows = json.loads(capsys.readouterr().out)
    assert len(list_rows) >= 1
    first_id = list_rows[0]["id"]

    assert cli_main(["topics", "reject", str(first_id)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"
    assert cli_main(["topics", "approve", str(first_id)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "candidate"

    assert cli_main(["topics", "plan", "--n", "4", "--json"]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert len(plan_out["selected"]) == 4

    # FastAPI endpoints
    app = create_app(config=cfg)
    with TestClient(app) as client:
        r_list = client.get("/topics")
        assert r_list.status_code == 200
        assert len(r_list.json()) >= 1

        r_refresh = client.post("/topics/refresh?offline=true")
        assert r_refresh.status_code == 200
        assert "fetched_signals" in r_refresh.json()

        r_plan = client.get("/topics/plan?n=3")
        assert r_plan.status_code == 200
        assert len(r_plan.json()["selected"]) == 3


def test_batch_pipeline_uses_mix_weight_selector(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_batch_pipeline requests mix-weighted topics without slow FFmpeg renders."""
    from app.pipeline import batch as batch_mod
    from app.pipeline.runner import PreparedScriptJob, SingleVideoExecution

    db_path = tmp_path / "phase5_batch.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _clone_bundle_with_root(test_config, tmp_path, db_url=db_url)
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)

    seen_topics: list[TopicCandidate] = []

    def _fake_complete_render(
        config: ConfigBundle,
        session: Session,
        prepared: PreparedScriptJob,
        **_kwargs: Any,
    ) -> SingleVideoExecution:
        seen_topics.append(prepared.topic_candidate)
        mp4 = prepared.run_dir / "out.mp4"
        thumb = prepared.run_dir / "thumb.png"
        mp4.write_bytes(b"mp4")
        thumb.write_bytes(b"png")
        summary = MockRunSummary(
            run_id=prepared.run_id,
            topic_id=prepared.topic_row.id,
            script_id=prepared.script_row.id,
            video_id=100 + len(seen_topics),
            render_job_id=200 + len(seen_topics),
            title=prepared.script_draft.title,
            format_id=prepared.script_draft.format_id,
            language="en",
            video_path=str(mp4),
            thumbnail_path=str(thumb),
            combined_audio_path=str(prepared.run_dir / "a.wav"),
            duration_sec=32.0,
            width=270,
            height=480,
            characters_used=prepared.script_draft.characters_used,
            spoken_word_count=prepared.script_draft.spoken_word_count,
            upload_status="not_uploaded_phase_1",
        )
        return SingleVideoExecution(
            summary=summary,
            topic=prepared.topic_candidate,
            script=prepared.script_draft,
            render=RenderResult(
                video_path=str(mp4),
                thumbnail_path=str(thumb),
                bgm_audio_path=str(prepared.run_dir / "bgm.wav"),
                duration_sec=32.0,
                width=270,
                height=480,
                fps=24,
            ),
            providers=prepared.providers,
            work_dir=prepared.run_dir,
        )

    monkeypatch.setattr(batch_mod, "complete_video_render_stage", _fake_complete_render)

    with SessionLocal() as session:
        add_manual_topic(
            cfg,
            session,
            title="Why Fireflies Glow in Summer",
            theme="Gentle science about firefly light at dusk.",
            format_id="fun_fact",
            category="trend_seasonal",
        )
        summary = batch_mod.run_batch_pipeline(
            config=cfg,
            session=session,
            n=6,
            out_dir=tmp_path / "batch_out",
        )
    assert summary.total_completed == 6
    assert len(seen_topics) == 6
    cats = {t.category for t in seen_topics}
    assert "evergreen" in cats
    assert "trend_seasonal" in cats
    assert "experiment" in cats
    assert len(summary.items) == 6
    assert isinstance(
        BatchCheckpointItem.model_validate(summary.items[0].model_dump()),
        BatchCheckpointItem,
    )
