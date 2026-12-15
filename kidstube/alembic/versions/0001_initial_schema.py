"""Initial schema for all 10 kidstube tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-15
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "topics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("topic_key", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column("theme", sa.Text(), nullable=False),
        sa.Column("format_id", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("topic_key"),
    )
    op.create_index(op.f("ix_topics_format_id"), "topics", ["format_id"], unique=False)
    op.create_index(op.f("ix_topics_topic_key"), "topics", ["topic_key"], unique=True)

    op.create_table(
        "scripts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("topic_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column("format_id", sa.String(length=64), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("hook", sa.Text(), nullable=False),
        sa.Column("hook_type", sa.String(length=64), nullable=False),
        sa.Column("scenes_json", sa.JSON(), nullable=False),
        sa.Column("lesson_or_fact", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("hashtags_json", sa.JSON(), nullable=False),
        sa.Column("prompt_used", sa.Text(), nullable=False),
        sa.Column("provider_name", sa.String(length=64), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("spoken_word_count", sa.Integer(), nullable=False),
        sa.Column("estimated_duration_sec", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["topic_id"], ["topics.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_scripts_format_id"), "scripts", ["format_id"], unique=False)
    op.create_index(op.f("ix_scripts_topic_id"), "scripts", ["topic_id"], unique=False)

    op.create_table(
        "videos",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("script_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column("format_id", sa.String(length=64), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("video_path", sa.Text(), nullable=False),
        sa.Column("thumbnail_path", sa.Text(), nullable=False),
        sa.Column("combined_audio_path", sa.Text(), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("fps", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["script_id"], ["scripts.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id"),
    )
    op.create_index(op.f("ix_videos_format_id"), "videos", ["format_id"], unique=False)
    op.create_index(op.f("ix_videos_run_id"), "videos", ["run_id"], unique=True)
    op.create_index(op.f("ix_videos_script_id"), "videos", ["script_id"], unique=False)

    op.create_table(
        "render_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("tts_provider", sa.String(length=64), nullable=False),
        sa.Column("image_provider", sa.String(length=64), nullable=False),
        sa.Column("audio_path", sa.Text(), nullable=False),
        sa.Column("bgm_path", sa.Text(), nullable=False),
        sa.Column("word_timings_json", sa.JSON(), nullable=False),
        sa.Column("scene_assets_json", sa.JSON(), nullable=False),
        sa.Column("captions_json", sa.JSON(), nullable=False),
        sa.Column("ffmpeg_command", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_render_jobs_video_id"), "render_jobs", ["video_id"], unique=False)

    op.create_table(
        "uploads",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_id", sa.Integer(), nullable=False),
        sa.Column("provider_name", sa.String(length=64), nullable=False),
        sa.Column("external_video_id", sa.String(length=128), nullable=True),
        sa.Column("privacy_status", sa.String(length=32), nullable=False),
        sa.Column("self_declared_made_for_kids", sa.Boolean(), nullable=False),
        sa.Column("publish_mode", sa.String(length=32), nullable=False),
        sa.Column("review_status", sa.String(length=32), nullable=False),
        sa.Column("scheduled_for", sa.DateTime(timezone=True), nullable=True),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_uploads_video_id"), "uploads", ["video_id"], unique=False)

    op.create_table(
        "safety_results",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("script_id", sa.Integer(), nullable=True),
        sa.Column("video_id", sa.Integer(), nullable=True),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("flagged_for_review", sa.Boolean(), nullable=False),
        sa.Column("reasons_json", sa.JSON(), nullable=False),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["script_id"], ["scripts.id"]),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_safety_results_script_id"), "safety_results", ["script_id"], unique=False
    )
    op.create_index(
        op.f("ix_safety_results_video_id"), "safety_results", ["video_id"], unique=False
    )

    op.create_table(
        "metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_id", sa.Integer(), nullable=False),
        sa.Column("metric_date", sa.Date(), nullable=False),
        sa.Column("country_code", sa.String(length=8), nullable=False),
        sa.Column("views", sa.Integer(), nullable=False),
        sa.Column("avg_view_duration_sec", sa.Float(), nullable=False),
        sa.Column("pct_viewed", sa.Float(), nullable=False),
        sa.Column("pct_swiped_away", sa.Float(), nullable=False),
        sa.Column("subs_gained_per_1k", sa.Float(), nullable=False),
        sa.Column("shares", sa.Integer(), nullable=False),
        sa.Column("estimated_revenue_usd", sa.Float(), nullable=False),
        sa.Column("rpm_usd", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("video_id", "metric_date", "country_code", name="uq_metric_video_date_cc"),
    )
    op.create_index(op.f("ix_metrics_country_code"), "metrics", ["country_code"], unique=False)
    op.create_index(op.f("ix_metrics_metric_date"), "metrics", ["metric_date"], unique=False)
    op.create_index(op.f("ix_metrics_video_id"), "metrics", ["video_id"], unique=False)

    op.create_table(
        "attributes",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("video_id", sa.Integer(), nullable=False),
        sa.Column("topic_category", sa.String(length=32), nullable=False),
        sa.Column("format_id", sa.String(length=64), nullable=False),
        sa.Column("hook_type", sa.String(length=64), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=False),
        sa.Column("duration_bucket", sa.String(length=32), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("voice_profile", sa.String(length=64), nullable=False),
        sa.Column("music_style", sa.String(length=64), nullable=False),
        sa.Column("characters_json", sa.JSON(), nullable=False),
        sa.Column("posting_hour_utc", sa.Integer(), nullable=True),
        sa.Column("extra_tags_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("video_id"),
    )
    op.create_index(op.f("ix_attributes_format_id"), "attributes", ["format_id"], unique=False)
    op.create_index(op.f("ix_attributes_video_id"), "attributes", ["video_id"], unique=True)

    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("hypothesis", sa.Text(), nullable=False),
        sa.Column("attribute_key", sa.String(length=64), nullable=False),
        sa.Column("variant_a", sa.String(length=64), nullable=False),
        sa.Column("variant_b", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("winner", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )

    op.create_table(
        "optimizer_state",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("arm_key", sa.String(length=128), nullable=False),
        sa.Column("attribute_type", sa.String(length=64), nullable=False),
        sa.Column("alpha", sa.Float(), nullable=False),
        sa.Column("beta", sa.Float(), nullable=False),
        sa.Column("pulls", sa.Integer(), nullable=False),
        sa.Column("reward_sum", sa.Float(), nullable=False),
        sa.Column("last_pulled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("arm_key"),
    )
    op.create_index(
        op.f("ix_optimizer_state_arm_key"), "optimizer_state", ["arm_key"], unique=True
    )
    op.create_index(
        op.f("ix_optimizer_state_attribute_type"),
        "optimizer_state",
        ["attribute_type"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("optimizer_state")
    op.drop_table("experiments")
    op.drop_table("attributes")
    op.drop_table("metrics")
    op.drop_table("safety_results")
    op.drop_table("uploads")
    op.drop_table("render_jobs")
    op.drop_table("videos")
    op.drop_table("scripts")
    op.drop_table("topics")
