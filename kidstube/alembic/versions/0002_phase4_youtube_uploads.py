"""Add Phase 4 YouTube upload metadata, scheduling, safety clearance, and error columns.

Revision ID: 0002_phase4_youtube_uploads
Revises: 0001_initial_schema
Create Date: 2026-12-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_phase4_youtube_uploads"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("uploads", sa.Column("youtube_video_id", sa.String(length=128), nullable=True))
    op.add_column("uploads", sa.Column("url", sa.String(length=512), nullable=True))
    op.add_column(
        "uploads",
        sa.Column("made_for_kids", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.add_column(
        "uploads",
        sa.Column(
            "synthetic_media_flag", sa.Boolean(), nullable=False, server_default=sa.true()
        ),
    )
    op.add_column(
        "uploads",
        sa.Column("safety_cleared", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("uploads", sa.Column("publish_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("uploads", sa.Column("request_hash", sa.String(length=128), nullable=True))
    op.add_column("uploads", sa.Column("error", sa.Text(), nullable=True))
    op.create_index(
        op.f("ix_uploads_youtube_video_id"), "uploads", ["youtube_video_id"], unique=False
    )
    op.create_index(op.f("ix_uploads_request_hash"), "uploads", ["request_hash"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_uploads_request_hash"), table_name="uploads")
    op.drop_index(op.f("ix_uploads_youtube_video_id"), table_name="uploads")
    op.drop_column("uploads", "error")
    op.drop_column("uploads", "request_hash")
    op.drop_column("uploads", "publish_at")
    op.drop_column("uploads", "safety_cleared")
    op.drop_column("uploads", "synthetic_media_flag")
    op.drop_column("uploads", "made_for_kids")
    op.drop_column("uploads", "url")
    op.drop_column("uploads", "youtube_video_id")
