"""SQLAlchemy ORM model for stored leads."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


# JSONB on PostgreSQL, plain JSON on SQLite (tests / local demo).
JSONVariant = JSON().with_variant(JSONB(), "postgresql")


class LeadRow(Base):
    """One processed lead; domain is unique (idempotent re-runs).

    ``seq`` is an autoincrement primary key giving a deterministic
    insert order (created_at has only second resolution on SQLite).
    ``crm_record_id`` is the outbox marker: a qualified lead with a
    NULL record id was saved but not yet delivered to the CRM and is
    retried on the next run (ADR-006).
    """

    __tablename__ = "leads"

    seq: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    id: Mapped[uuid.UUID] = mapped_column(unique=True, default=uuid.uuid4)
    domain: Mapped[str] = mapped_column(String(253), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(200))
    platform: Mapped[str] = mapped_column(String(20))
    score: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))
    is_qualified: Mapped[bool] = mapped_column(Boolean)
    crm_record_id: Mapped[str | None] = mapped_column(String(100), nullable=True, default=None)
    crm_pushed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    payload: Mapped[dict[str, object]] = mapped_column(JSONVariant)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
