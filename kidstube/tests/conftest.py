"""Shared pytest fixtures isolating DB and artifact outputs per test."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.db.session import create_db_engine, create_session_factory, init_db


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register optional CLI flag to include slow FFmpeg/full-size tests."""
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow FFmpeg and full-resolution image tests as well as fast tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Include slow tests when --run-slow is passed unless user gave a custom -m filter."""
    if config.getoption("--run-slow") and config.option.markexpr == "not slow":
        config.option.markexpr = ""


@pytest.fixture()
def test_config(tmp_path: Path) -> ConfigBundle:
    """Return a ConfigBundle pointing DB and artifacts to a temporary directory."""
    db_path = tmp_path / "test_kidstube.db"
    env = EnvSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=f"sqlite:///{db_path.as_posix()}",
        llm_provider="mock",
        tts_provider="mock",
        image_provider="mock",
        youtube_provider="mock",
    )
    bundle = load_config(root_dir=PACKAGE_ROOT, env_settings=env)
    updated_storage = bundle.settings.storage.model_copy(
        update={
            "artifacts_dir": str(tmp_path / "artifacts"),
            "data_dir": str(tmp_path / "data"),
            "assets_dir": str(tmp_path / "assets"),
        }
    )
    updated_render = bundle.settings.render.model_copy(
        update={
            "preset": "ultrafast",
            "ffmpeg_threads": 2,
        }
    )
    updated_settings = bundle.settings.model_copy(
        update={
            "storage": updated_storage,
            "render": updated_render,
        }
    )
    return replace(bundle, settings=updated_settings)


@pytest.fixture()
def tiny_test_config(test_config: ConfigBundle) -> ConfigBundle:
    """Return a ConfigBundle rendering fast tiny 270x480 clips capped at ~2.5s for tests."""
    tiny_render = test_config.settings.render.model_copy(
        update={
            "width": 270,
            "height": 480,
            "fps": 10,
            "preset": "ultrafast",
            "ffmpeg_threads": 2,
            "test_max_duration_sec": 2.5,
        }
    )
    return replace(
        test_config,
        settings=test_config.settings.model_copy(update={"render": tiny_render}),
    )


@pytest.fixture()
def db_session(test_config: ConfigBundle) -> Session:
    """Provide an initialized SQLAlchemy session against temp SQLite."""
    engine = create_db_engine(test_config.env.database_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as session:
        yield session
    engine.dispose()
