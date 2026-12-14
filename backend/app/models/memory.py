"""SQLAlchemy ORM models for derived LLM memory layers and pgvector embeddings."""

from datetime import datetime
from typing import TYPE_CHECKING, Any
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.conversation import utc_now

if TYPE_CHECKING:
    from app.models.conversation import Conversation

# Matches the vector(768) column size created in Alembic migrations (gemini-embedding-001).
EMBEDDING_DIMENSIONS = 768


class MemorySummary(Base):
    """Incremental running summary of older messages in a conversation."""

    __tablename__ = "memory_summaries"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    summarized_up_to_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    message_count_summarized: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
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

    conversation: Mapped["Conversation"] = relationship(back_populates="summary")


class EntityMemory(Base):
    """Structured facts about named entities such as people, projects, and tools."""

    __tablename__ = "entity_memories"
    __table_args__ = (
        Index("ix_entity_memories_user_scope_name", "user_id", "scope", "entity_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    # "conversation" keeps facts thread-local; "user" shares them across sessions.
    scope: Mapped[str] = mapped_column(
        String(32), nullable=False, default="conversation", index=True
    )
    entity_name: Mapped[str] = mapped_column(String(255), nullable=False)
    entity_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="general"
    )
    facts: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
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

    conversation: Mapped["Conversation | None"] = relationship(back_populates="entities")


class SemanticMemory(Base):
    """Distilled facts indexed with pgvector embeddings for meaning-based retrieval."""

    __tablename__ = "semantic_memories"
    __table_args__ = (
        Index("ix_semantic_memories_user_scope_active", "user_id", "scope", "is_active"),
        # HNSW cosine index accelerates nearest-neighbor vector similarity searches.
        Index(
            "ix_semantic_memories_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    scope: Mapped[str] = mapped_column(
        String(32), nullable=False, default="conversation", index=True
    )
    fact_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="fact")
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=False
    )
    importance: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    # Newer conflicting facts mark older ones inactive via is_active/superseded_by_id.
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    superseded_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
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

    conversation: Mapped["Conversation | None"] = relationship(
        back_populates="semantic_memories"
    )


class EpisodicMemory(Base):
    """Timestamped interaction events and outcomes, optionally indexed by vector."""

    __tablename__ = "episodic_memories"
    __table_args__ = (
        Index("ix_episodic_memories_user_scope_time", "user_id", "scope", "occurred_at"),
        Index(
            "ix_episodic_memories_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    scope: Mapped[str] = mapped_column(
        String(32), nullable=False, default="conversation", index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    event_summary: Mapped[str] = mapped_column(Text, nullable=False)
    outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=True
    )
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, server_default=func.now()
    )

    conversation: Mapped["Conversation | None"] = relationship(
        back_populates="episodic_memories"
    )


__all__ = [
    "EMBEDDING_DIMENSIONS",
    "EntityMemory",
    "EpisodicMemory",
    "MemorySummary",
    "SemanticMemory",
]
