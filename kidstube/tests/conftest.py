"""Shared pytest fixtures isolating DB and artifact outputs per test."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.core.config import PACKAGE_ROOT, ConfigBundle, EnvSettings, load_config
from app.db.session import create_db_engine, create_session_factory, init_db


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
    updated_settings = bundle.settings.model_copy(update={"storage": updated_storage})
    return replace(bundle, settings=updated_settings)


@pytest.fixture()
def db_session(test_config: ConfigBundle) -> Session:
    """Provide an initialized SQLAlchemy session against temp SQLite."""
    engine = create_db_engine(test_config.env.database_url)
    init_db(engine)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as session:
        yield session
    engine.dispose()
