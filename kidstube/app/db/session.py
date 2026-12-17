"""Database engine, session factory, and schema initialization."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base

_UPLOAD_SCHEMA_ADDITIONS: tuple[tuple[str, str], ...] = (
    ("youtube_video_id", "VARCHAR(128)"),
    ("url", "VARCHAR(512)"),
    ("made_for_kids", "BOOLEAN NOT NULL DEFAULT 1"),
    ("synthetic_media_flag", "BOOLEAN NOT NULL DEFAULT 1"),
    ("safety_cleared", "BOOLEAN NOT NULL DEFAULT 0"),
    ("publish_at", "DATETIME"),
    ("request_hash", "VARCHAR(128)"),
    ("error", "TEXT"),
)


def _upgrade_existing_uploads_table(engine: Engine) -> None:
    """Safely add Phase 4 Upload columns to pre-existing SQLite/Postgres databases."""
    inspector = inspect(engine)
    if not inspector.has_table("uploads"):
        return
    existing = {col["name"] for col in inspector.get_columns("uploads")}
    missing = [(name, ddl) for name, ddl in _UPLOAD_SCHEMA_ADDITIONS if name not in existing]
    if not missing:
        return
    with engine.begin() as conn:
        for col_name, col_ddl in missing:
            conn.execute(text(f"ALTER TABLE uploads ADD COLUMN {col_name} {col_ddl}"))
        if "youtube_video_id" in {n for n, _ in missing} and "external_video_id" in existing:
            conn.execute(
                text(
                    "UPDATE uploads SET youtube_video_id = external_video_id "
                    "WHERE youtube_video_id IS NULL AND external_video_id IS NOT NULL"
                )
            )
        if "made_for_kids" in {n for n, _ in missing} and "self_declared_made_for_kids" in existing:
            conn.execute(text("UPDATE uploads SET made_for_kids = self_declared_made_for_kids"))
        if "publish_at" in {n for n, _ in missing} and "scheduled_for" in existing:
            conn.execute(
                text(
                    "UPDATE uploads SET publish_at = scheduled_for "
                    "WHERE publish_at IS NULL AND scheduled_for IS NOT NULL"
                )
            )


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///"):
        raw_path = database_url.removeprefix("sqlite:///")
        if raw_path != ":memory:":
            Path(raw_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine compatible with SQLite and PostgreSQL."""
    _ensure_sqlite_parent_dir(database_url)
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(database_url, future=True, connect_args=connect_args)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured sessionmaker bound to the engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables if they do not exist and apply lightweight Upload column upgrades."""
    import app.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _upgrade_existing_uploads_table(engine)


def get_session(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a transactional database session."""
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
