"""Phase 6 tests: YouTube Analytics/CSV ingestion, reward scoring, bandit optimizer, & UI."""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analytics.ingest import import_studio_csv_text, ingest_youtube_analytics
from app.analytics.optimizer import (
    build_analytics_report,
    compute_video_reward,
    create_experiment,
    evaluate_experiments,
    get_optimizer_arm_scores,
    sync_optimizer_state,
)
from app.api.main import create_app
from app.cli import main as cli_main
from app.core.config import ConfigBundle, EnvSettings
from app.db.models import (
    ContentAttribute,
    Metric,
    RenderJob,
    SafetyResult,
    Script,
    Topic,
    Upload,
    Video,
)
from app.db.session import create_db_engine, create_session_factory, init_db
from app.providers.youtube_api import YouTubeAPIProvider
from app.topics.selector import select_batch_topics


def _clone_phase6_cfg(base_cfg: ConfigBundle, tmp_path: Path, db_url: str = "") -> ConfigBundle:
    analytics_copy = base_cfg.settings.analytics.model_copy(
        update={
            "min_views_for_update": 20,
            "experiment_min_samples": 2,
            "experiment_min_uplift": 0.08,
        }
    )
    settings_copy = base_cfg.settings.model_copy(
        update={
            "analytics": analytics_copy,
            "publish": base_cfg.settings.publish.model_copy(
                update={
                    "client_secrets_path": str(tmp_path / "missing_secret.json"),
                    "token_path": str(tmp_path / "missing_token.json"),
                }
            ),
        }
    )
    env_copy = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=db_url or base_cfg.env.database_url,
        youtube_provider="youtube_api",
    )
    return ConfigBundle(
        root_dir=base_cfg.root_dir,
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


def _seed_uploaded_short(
    session: Session,
    tmp_path: Path,
    *,
    tag: str,
    yt_id: str,
    format_id: str = "fun_fact",
    hook_type: str = "curiosity_question",
    music_style: str = "playful_marimba",
    duration_sec: float = 33.0,
) -> tuple[Video, Upload]:
    mp4 = tmp_path / f"{tag}.mp4"
    thumb = tmp_path / f"{tag}.png"
    mp4.write_bytes(f"mp4-{tag}".encode())
    thumb.write_bytes(b"png")

    topic = Topic(
        topic_key=f"topic_{tag}",
        title=f"Story {tag}",
        theme="Kids discovery",
        format_id=format_id,
        category="evergreen",
        source="evergreen_seed",
        status="selected",
        metadata_json={},
    )
    session.add(topic)
    session.flush()
    script = Script(
        topic_id=topic.id,
        title=f"Story {tag}",
        format_id=format_id,
        hook="Surprise hook!",
        hook_type=hook_type,
        scenes_json=[],
        lesson_or_fact="Kindness wins.",
        description="Kids educational Short",
        provider_name="local_hf_4bit",
        spoken_word_count=76,
    )
    session.add(script)
    session.flush()
    video = Video(
        run_id=f"run_{tag}",
        script_id=script.id,
        title=f"Story {tag}",
        format_id=format_id,
        video_path=str(mp4),
        thumbnail_path=str(thumb),
        combined_audio_path="",
        duration_sec=duration_sec,
        width=1080,
        height=1920,
        status="completed",
    )
    session.add(video)
    session.flush()
    session.add(
        RenderJob(
            video_id=video.id,
            tts_provider="kokoro",
            image_provider="flux2_klein",
            audio_path=str(tmp_path / f"{tag}.wav"),
            status="completed",
        )
    )
    session.add(
        SafetyResult(
            script_id=script.id,
            video_id=video.id,
            stage="script",
            passed=True,
            flagged_for_review=False,
            reasons_json=[],
        )
    )
    session.add(
        ContentAttribute(
            video_id=video.id,
            topic_category="evergreen",
            format_id=format_id,
            hook_type=hook_type,
            duration_sec=duration_sec,
            duration_bucket="short_30_36" if duration_sec < 36.0 else "medium_36_42",
            language="en",
            voice_profile="kokoro",
            music_style=music_style,
            characters_json=["pipo", "luna"],
            extra_tags_json={
                "providers": {
                    "llm": "local_hf_4bit",
                    "tts": "kokoro",
                    "image": "flux2_klein",
                }
            },
        )
    )
    upload = Upload(
        video_id=video.id,
        provider_name="youtube_api",
        external_video_id=yt_id,
        youtube_video_id=yt_id,
        url=f"https://www.youtube.com/watch?v={yt_id}",
        privacy_status="public",
        review_status="approved",
        metadata_json={
            "providers": {
                "llm": "local_hf_4bit",
                "tts": "kokoro",
                "image": "flux2_klein",
            }
        },
    )
    session.add(upload)
    session.commit()
    return video, upload


class _FakeStatsYouTubeService:
    def videos(self) -> Any:
        return self

    def list(self, **_kwargs: Any) -> Any:
        return self

    def execute(self) -> dict[str, Any]:
        return {
            "items": [
                {"id": "yt_1", "statistics": {"viewCount": "350", "likeCount": "22"}},
            ]
        }


class _FakeAnalyticsReportsService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def reports(self) -> Any:
        return self

    def query(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self

    def execute(self) -> dict[str, Any]:
        return {
            "columnHeaders": [
                {"name": "day"},
                {"name": "video"},
                {"name": "views"},
                {"name": "engagedViews"},
                {"name": "averageViewDuration"},
                {"name": "averageViewPercentage"},
                {"name": "subscribersGained"},
                {"name": "shares"},
            ],
            "rows": [
                ["2026-12-18", "yt_1", 600, 480, 29.5, 88.2, 6, 12],
            ],
        }


def test_analytics_api_and_statistics_fallback_idempotent_upsert(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    cfg = _clone_phase6_cfg(test_config, tmp_path)
    video, _ = _seed_uploaded_short(db_session, tmp_path, tag="a1", yt_id="yt_1")

    # 1. Missing yt-analytics scope & analytics client -> falls back to statistics cleanly
    stats_provider = YouTubeAPIProvider(cfg, service=_FakeStatsYouTubeService())
    fallback_res = ingest_youtube_analytics(cfg, db_session, youtube_provider=stats_provider)
    assert fallback_res.source == "youtube_data_statistics"
    assert fallback_res.rows_upserted == 1
    assert any("yt-analytics.readonly" in w for w in fallback_res.warnings)

    # 2. With injected Analytics API v2 service -> parses engagedViews/retention/subs & upserts
    analytics_svc = _FakeAnalyticsReportsService()
    full_provider = YouTubeAPIProvider(
        cfg,
        service=_FakeStatsYouTubeService(),
        analytics_service=analytics_svc,
    )
    api_res = ingest_youtube_analytics(cfg, db_session, youtube_provider=full_provider, days=7)
    assert api_res.source == "youtube_analytics_api"
    assert api_res.rows_upserted == 1
    assert analytics_svc.calls[0]["ids"] == "channel==MINE"

    # Re-running updates existing row rather than inserting duplicates
    api_res_2 = ingest_youtube_analytics(cfg, db_session, youtube_provider=full_provider, days=7)
    assert api_res_2.rows_upserted == 1
    metric_rows = db_session.scalars(select(Metric).where(Metric.video_id == video.id)).all()
    assert len(metric_rows) == 1
    assert metric_rows[0].views == 600
    assert metric_rows[0].pct_viewed == pytest.approx(88.2)
    assert metric_rows[0].pct_swiped_away == pytest.approx(20.0)
    assert metric_rows[0].subs_gained_per_1k == pytest.approx(10.0)


def test_studio_csv_importer_and_idempotent_bandit_optimizer(
    test_config: ConfigBundle, db_session: Session, tmp_path: Path
) -> None:
    cfg = _clone_phase6_cfg(test_config, tmp_path)
    v_win1, _ = _seed_uploaded_short(
        db_session,
        tmp_path,
        tag="w1",
        yt_id="yt_win1",
        format_id="fun_fact",
        hook_type="curiosity_question",
    )
    v_win2, _ = _seed_uploaded_short(
        db_session,
        tmp_path,
        tag="w2",
        yt_id="yt_win2",
        format_id="fun_fact",
        hook_type="curiosity_question",
    )
    v_lose1, _ = _seed_uploaded_short(
        db_session,
        tmp_path,
        tag="l1",
        yt_id="yt_l1",
        format_id="rhyme_song",
        hook_type="singalong_hook",
    )
    v_lose2, _ = _seed_uploaded_short(
        db_session,
        tmp_path,
        tag="l2",
        yt_id="yt_l2",
        format_id="rhyme_song",
        hook_type="singalong_hook",
    )
    v_tiny, _ = _seed_uploaded_short(
        db_session, tmp_path, tag="tiny", yt_id="yt_tiny", format_id="quiz_time"
    )

    csv_text = "\n".join(
        [
            (
                "Content,Video title,Views,Average view duration,Average percentage viewed (%),"
                "Viewed (%),Swiped away (%),Subscribers,Shares"
            ),
            "Total,Total,1810,0:24,62.0,55.0,45.0,10,15",
            "yt_win1,Story w1,600,0:29,91.0,80.0,20.0,6,10",
            ",Story w2,500,0:28,87.0,76.0,24.0,4,5",
            "yt_l1,Story l1,350,0:12,38.0,32.0,68.0,0,0",
            "yt_l2,Story l2,350,0:13,40.0,35.0,65.0,0,0",
            "yt_tiny,Story tiny,10,0:30,95.0,90.0,10.0,1,1",
        ]
    )
    csv_res = import_studio_csv_text(db_session, csv_text, metric_date=date(2026, 12, 18))
    assert csv_res.rows_upserted == 5
    assert set(csv_res.synced_video_ids) == {
        v_win1.id,
        v_win2.id,
        v_lose1.id,
        v_lose2.id,
        v_tiny.id,
    }

    # Tiny video (10 views < min 20) ignored in reward calculation
    assert compute_video_reward(
        db_session.scalars(select(Metric).where(Metric.video_id == v_tiny.id)).all(), cfg
    ) is None
    win_r = compute_video_reward(
        db_session.scalars(select(Metric).where(Metric.video_id == v_win1.id)).all(), cfg
    )
    lose_r = compute_video_reward(
        db_session.scalars(select(Metric).where(Metric.video_id == v_lose1.id)).all(), cfg
    )
    assert win_r is not None and lose_r is not None
    assert win_r[0] > lose_r[0]

    create_experiment(
        db_session,
        name="fact_vs_rhyme",
        hypothesis="Fun facts retain higher than rhymes",
        attribute_key="format_id",
        variant_a="fun_fact",
        variant_b="rhyme_song",
    )

    arms_first = sync_optimizer_state(db_session, cfg)
    arms_second = sync_optimizer_state(db_session, cfg)
    # Idempotent: re-optimizing yields identical Beta posteriors
    assert arms_first == arms_second

    fmt_scores = get_optimizer_arm_scores(db_session, "format_id", sample=False)
    assert fmt_scores["fun_fact"] > fmt_scores["rhyme_song"]
    sampled = get_optimizer_arm_scores(db_session, "format_id", sample=True, rng=random.Random(7))
    assert 0.0 <= sampled["fun_fact"] <= 1.0

    exps = evaluate_experiments(db_session, cfg)
    assert len(exps) == 1
    assert exps[0].status == "completed"
    assert exps[0].winner == "fun_fact"

    # Selector safely integrates learned bandit weights without breaking mix weights
    plan = select_batch_topics(cfg, db_session, n=6)
    assert len(plan.selected) == 6
    report = build_analytics_report(db_session, cfg)
    assert report.total_uploaded_videos == 5
    assert report.total_views == 1810


def test_dashboard_ui_api_controls_and_analytics_cli(
    test_config: ConfigBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "phase6_dash.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _clone_phase6_cfg(test_config, tmp_path, db_url=db_url)
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)

    with SessionLocal() as session:
        v_up, _ = _seed_uploaded_short(session, tmp_path, tag="u1", yt_id="yt_u1")

    app = create_app(config=cfg)
    with TestClient(app) as client:
        # Unified dashboard HTML & shared navigation across /dashboard, /review, /assets
        dash_resp = client.get("/dashboard")
        assert dash_resp.status_code == 200
        assert "Control Dashboard" in dash_resp.text
        assert "/review" in dash_resp.text and "/assets" in dash_resp.text
        assert "/dashboard" in client.get("/review").text
        assert "/dashboard" in client.get("/assets").text

        # CSV import, optimize, summary, experiment create
        imp = client.post(
            "/analytics/import-csv",
            json={
                "csv_text": (
                    "Content,Views,Average percentage viewed (%),Swiped away (%),"
                    "Subscribers,Shares\n"
                    "yt_u1,400,85,22,4,5\n"
                )
            },
        )
        assert imp.status_code == 200 and imp.json()["rows_upserted"] == 1

        opt = client.post("/analytics/optimize")
        assert opt.status_code == 200
        assert len(opt.json()["arms"]) >= 1

        summary = client.get("/analytics/summary")
        assert summary.status_code == 200
        assert summary.json()["total_views"] == 400

        exp = client.post(
            "/analytics/experiments",
            json={
                "name": "quiz_test",
                "attribute_key": "format_id",
                "variant_a": "quiz_time",
                "variant_b": "fun_fact",
            },
        )
        assert exp.status_code == 200 and exp.json()["status"] == "active"

        # Topic manual add + reject + approve from dashboard API
        t_add = client.post(
            "/topics/add",
            json={
                "title": "Why Honeybees Dance",
                "theme": "Playful bee waggle dance discovery.",
                "format_id": "fun_fact",
            },
        )
        assert t_add.status_code == 200
        tid = t_add.json()["id"]
        assert client.post(f"/topics/{tid}/reject").json()["status"] == "rejected"
        assert client.post(f"/topics/{tid}/approve").json()["status"] == "candidate"

        # Guarded publish endpoint refuses already-uploaded video cleanly
        pub_refuse = client.post(f"/publish/{v_up.id}", json={"dry_run": True})
        assert pub_refuse.status_code == 400

        doc = client.get("/dashboard/youtube-doctor")
        assert doc.status_code == 200
        assert "checks" in doc.json()

    # CLI analytics commands
    csv_file = tmp_path / "studio_export.csv"
    csv_file.write_text(
        "Content,Views,Average percentage viewed (%),Swiped away (%)\nyt_u1,450,86,21\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr("app.cli.load_config", lambda **_k: cfg)
    _ = capsys.readouterr()

    assert cli_main(["analytics", "import-csv", str(csv_file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rows_upserted"] == 1

    assert cli_main(["analytics", "optimize", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["arms"]) >= 1

    assert cli_main(["analytics", "report", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_views"] == 450

    assert cli_main(["analytics", "experiment", "evaluate", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 1
