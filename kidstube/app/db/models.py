"""SQLAlchemy 2.0 ORM models for Pipo & Friends (SQLite & Postgres-ready)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Topic(Base):
    """Candidate or selected content topic."""

    __tablename__ = "topics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(256))
    theme: Mapped[str] = mapped_column(Text)
    format_id: Mapped[str] = mapped_column(String(64), index=True)
    category: Mapped[str] = mapped_column(String(32), default="evergreen")
    source: Mapped[str] = mapped_column(String(64), default="evergreen_seed")
    language: Mapped[str] = mapped_column(String(16), default="en")
    score: Mapped[float] = mapped_column(Float, default=1.0)
    status: Mapped[str] = mapped_column(String(32), default="selected")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    scripts: Mapped[list[Script]] = relationship(back_populates="topic")


class Script(Base):
    """Generated structured script and exact prompt provenance."""

    __tablename__ = "scripts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id"), index=True)
    title: Mapped[str] = mapped_column(String(256))
    format_id: Mapped[str] = mapped_column(String(64), index=True)
    language: Mapped[str] = mapped_column(String(16), default="en")
    hook: Mapped[str] = mapped_column(Text)
    hook_type: Mapped[str] = mapped_column(String(64), default="curiosity_question")
    scenes_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    lesson_or_fact: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    hashtags_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    prompt_used: Mapped[str] = mapped_column(Text, default="")
    provider_name: Mapped[str] = mapped_column(String(64), default="mock")
    attempt_number: Mapped[int] = mapped_column(Integer, default=1)
    spoken_word_count: Mapped[int] = mapped_column(Integer, default=0)
    estimated_duration_sec: Mapped[float] = mapped_column(Float, default=40.0)
    status: Mapped[str] = mapped_column(String(32), default="generated")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    topic: Mapped[Topic] = relationship(back_populates="scripts")
    videos: Mapped[list[Video]] = relationship(back_populates="script")
    safety_results: Mapped[list[SafetyResult]] = relationship(back_populates="script")


class Video(Base):
    """Rendered Short artifact record."""

    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    script_id: Mapped[int] = mapped_column(ForeignKey("scripts.id"), index=True)
    title: Mapped[str] = mapped_column(String(256))
    format_id: Mapped[str] = mapped_column(String(64), index=True)
    language: Mapped[str] = mapped_column(String(16), default="en")
    video_path: Mapped[str] = mapped_column(Text)
    thumbnail_path: Mapped[str] = mapped_column(Text)
    combined_audio_path: Mapped[str] = mapped_column(Text)
    duration_sec: Mapped[float] = mapped_column(Float)
    width: Mapped[int] = mapped_column(Integer, default=1080)
    height: Mapped[int] = mapped_column(Integer, default=1920)
    fps: Mapped[int] = mapped_column(Integer, default=30)
    status: Mapped[str] = mapped_column(String(32), default="rendered")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    script: Mapped[Script] = relationship(back_populates="videos")
    render_jobs: Mapped[list[RenderJob]] = relationship(back_populates="video")
    uploads: Mapped[list[Upload]] = relationship(back_populates="video")
    safety_results: Mapped[list[SafetyResult]] = relationship(back_populates="video")
    metrics: Mapped[list[Metric]] = relationship(back_populates="video")
    attributes: Mapped[ContentAttribute | None] = relationship(
        back_populates="video", uselist=False
    )


class RenderJob(Base):
    """Detailed render inputs, prompts, timings, and FFmpeg command log."""

    __tablename__ = "render_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), index=True)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    tts_provider: Mapped[str] = mapped_column(String(64), default="mock")
    image_provider: Mapped[str] = mapped_column(String(64), default="mock")
    audio_path: Mapped[str] = mapped_column(Text)
    bgm_path: Mapped[str] = mapped_column(Text, default="")
    word_timings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    scene_assets_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    captions_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    ffmpeg_command: Mapped[str] = mapped_column(Text, default="")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    video: Mapped[Video] = relationship(back_populates="render_jobs")


class Upload(Base):
    """YouTube upload status & safety guardrails (Private + Made for Kids by default)."""

    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), index=True)
    provider_name: Mapped[str] = mapped_column(String(64), default="mock")
    external_video_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    youtube_video_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    privacy_status: Mapped[str] = mapped_column(String(32), default="private")
    self_declared_made_for_kids: Mapped[bool] = mapped_column(Boolean, default=True)
    made_for_kids: Mapped[bool] = mapped_column(Boolean, default=True)
    synthetic_media_flag: Mapped[bool] = mapped_column(Boolean, default=True)
    publish_mode: Mapped[str] = mapped_column(String(32), default="review_required")
    review_status: Mapped[str] = mapped_column(String(32), default="pending_review")
    safety_cleared: Mapped[bool] = mapped_column(Boolean, default=False)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    publish_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    request_hash: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    uploaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    video: Mapped[Video] = relationship(back_populates="uploads")


class SafetyResult(Base):
    """Safety inspection outcomes for scripts and rendered frames."""

    __tablename__ = "safety_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    script_id: Mapped[int | None] = mapped_column(
        ForeignKey("scripts.id"), nullable=True, index=True
    )
    video_id: Mapped[int | None] = mapped_column(
        ForeignKey("videos.id"), nullable=True, index=True
    )
    stage: Mapped[str] = mapped_column(String(32))
    passed: Mapped[bool] = mapped_column(Boolean, default=True)
    flagged_for_review: Mapped[bool] = mapped_column(Boolean, default=False)
    reasons_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    script: Mapped[Script | None] = relationship(back_populates="safety_results")
    video: Mapped[Video | None] = relationship(back_populates="safety_results")


class Metric(Base):
    """Daily analytics metrics per video and country."""

    __tablename__ = "metrics"
    __table_args__ = (
        UniqueConstraint("video_id", "metric_date", "country_code", name="uq_metric_video_date_cc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), index=True)
    metric_date: Mapped[date] = mapped_column(Date, index=True)
    country_code: Mapped[str] = mapped_column(String(8), default="US", index=True)
    views: Mapped[int] = mapped_column(Integer, default=0)
    avg_view_duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    pct_viewed: Mapped[float] = mapped_column(Float, default=0.0)
    pct_swiped_away: Mapped[float] = mapped_column(Float, default=0.0)
    subs_gained_per_1k: Mapped[float] = mapped_column(Float, default=0.0)
    shares: Mapped[int] = mapped_column(Integer, default=0)
    estimated_revenue_usd: Mapped[float] = mapped_column(Float, default=0.0)
    rpm_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    video: Mapped[Video] = relationship(back_populates="metrics")


class ContentAttribute(Base):
    """Content tagging attributes recorded at creation time for bandit optimization."""

    __tablename__ = "attributes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), unique=True, index=True)
    topic_category: Mapped[str] = mapped_column(String(32))
    format_id: Mapped[str] = mapped_column(String(64), index=True)
    hook_type: Mapped[str] = mapped_column(String(64))
    duration_sec: Mapped[float] = mapped_column(Float)
    duration_bucket: Mapped[str] = mapped_column(String(32))
    language: Mapped[str] = mapped_column(String(16), default="en")
    voice_profile: Mapped[str] = mapped_column(String(64), default="mock")
    music_style: Mapped[str] = mapped_column(String(64), default="playful_marimba")
    characters_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    posting_hour_utc: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extra_tags_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    video: Mapped[Video] = relationship(back_populates="attributes")


class Experiment(Base):
    """A/B or bandit experiments across attributes."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    hypothesis: Mapped[str] = mapped_column(Text)
    attribute_key: Mapped[str] = mapped_column(String(64))
    variant_a: Mapped[str] = mapped_column(String(64))
    variant_b: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="active")
    winner: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OptimizerState(Base):
    """Thompson-sampling Beta-Bernoulli / reward state per attribute arm."""

    __tablename__ = "optimizer_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    arm_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    attribute_type: Mapped[str] = mapped_column(String(64), index=True)
    alpha: Mapped[float] = mapped_column(Float, default=1.0)
    beta: Mapped[float] = mapped_column(Float, default=1.0)
    pulls: Mapped[int] = mapped_column(Integer, default=0)
    reward_sum: Mapped[float] = mapped_column(Float, default=0.0)
    last_pulled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
