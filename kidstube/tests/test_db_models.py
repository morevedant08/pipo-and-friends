"""Tests for SQLAlchemy ORM schema, defaults, and Alembic migration."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from alembic import command
from app.core.config import PACKAGE_ROOT
from app.db.models import Script, Topic, Upload, Video
from app.db.session import create_db_engine


def test_all_ten_tables_exist(db_session: Session) -> None:
    inspector = inspect(db_session.get_bind())
    table_names = set(inspector.get_table_names())
    expected = {
        "topics",
        "scripts",
        "videos",
        "render_jobs",
        "uploads",
        "safety_results",
        "metrics",
        "attributes",
        "experiments",
        "optimizer_state",
    }
    assert expected.issubset(table_names)


def test_upload_defaults_private_and_made_for_kids(db_session: Session) -> None:
    topic = Topic(topic_key="t1", title="Test Topic", theme="Sharing", format_id="moral_mini_story")
    db_session.add(topic)
    db_session.flush()

    script = Script(
        topic_id=topic.id,
        title="Test Script",
        format_id="moral_mini_story",
        hook="Wait! Look!",
        scenes_json=[],
        lesson_or_fact="Share toys.",
        description="Kids sharing story.",
    )
    db_session.add(script)
    db_session.flush()

    video = Video(
        run_id="run_test_1",
        script_id=script.id,
        title="Test Video",
        format_id="moral_mini_story",
        video_path="/tmp/v.mp4",
        thumbnail_path="/tmp/t.png",
        combined_audio_path="/tmp/a.wav",
        duration_sec=35.0,
    )
    db_session.add(video)
    db_session.flush()

    upload = Upload(video_id=video.id)
    db_session.add(upload)
    db_session.commit()

    assert upload.privacy_status == "private"
    assert upload.self_declared_made_for_kids is True
    assert upload.publish_mode == "review_required"


def test_alembic_upgrade_head_on_fresh_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_test.db"
    alembic_cfg = Config(str(PACKAGE_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PACKAGE_ROOT / "alembic"))
    db_url = f"sqlite:///{db_path.as_posix()}"
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")

    engine = create_db_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    engine.dispose()
    assert "optimizer_state" in tables
    assert "metrics" in tables
