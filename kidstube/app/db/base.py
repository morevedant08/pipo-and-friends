"""SQLAlchemy DeclarativeBase for all kidstube tables."""

from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared base class for ORM models."""
