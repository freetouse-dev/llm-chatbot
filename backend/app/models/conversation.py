"""SQLAlchemy ORM models for conversations and ordered chat messages."""

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
import uuid

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.memory import EntityMemory, EpisodicMemory, MemorySummary, SemanticMemory


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp for database defaults."""
    return datetime.now(timezone.utc)


class Conversation(Base):
    """Represents a chat thread along with its active memory settings."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(
        String(128), nullable=False, default="default_user", index=True
    )
    title: Mapped[str] = mapped_column(
        String(255), nullable=False, default="New Conversation"
    )
    memory_strategy: Mapped[str] = mapped_column(
        String(50), nullable=False, default="buffer"
    )
    window_size: Mapped[int] = mapped_column(Integer, nullable=False, default=6)
    long_term_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
    )

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.sequence_number",
    )
    summary: Mapped["MemorySummary | None"] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        uselist=False,
    )
    entities: Mapped[list["EntityMemory"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    semantic_memories: Mapped[list["SemanticMemory"]] = relationship(
        back_populates="conversation",
    )
    episodic_memories: Mapped[list["EpisodicMemory"]] = relationship(
        back_populates="conversation",
    )


class Message(Base):
    """Canonical ordered chat messages stored for a conversation."""

    __tablename__ = "messages"
    # Composite unique index preserves deterministic message order even when timestamps match.
    __table_args__ = (
        Index("ix_messages_conv_seq", "conversation_id", "sequence_number", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


__all__ = ["Conversation", "Message", "utc_now"]
