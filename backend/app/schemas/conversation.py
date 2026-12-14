"""Pydantic schemas for conversations and persisted chat messages."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

MemoryStrategyType = Literal[
    "none",
    "buffer",
    "window",
    "summary",
    "summary_buffer",
    "entity",
    "semantic",
    "episodic",
]


class ConversationCreate(BaseModel):
    """Payload for creating a new conversation thread."""

    user_id: str = Field(
        default="default_user",
        min_length=1,
        max_length=128,
        description="Owner identifier used to isolate conversations per user.",
    )
    title: str = Field(
        default="New Conversation",
        min_length=1,
        max_length=255,
        description="Display title for the conversation.",
    )
    memory_strategy: MemoryStrategyType = Field(
        default="buffer",
        description="Initial memory strategy for the conversation.",
    )
    window_size: int = Field(
        default=4,
        ge=1,
        le=100,
        description="Recent message count retained by Window and Summary Buffer memory.",
    )
    long_term_enabled: bool = Field(
        default=False,
        description="Whether cross-conversation long-term memory is enabled.",
    )


class ConversationUpdate(BaseModel):
    """Payload for updating a conversation's active memory settings."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    memory_strategy: MemoryStrategyType | None = Field(default=None)
    window_size: int | None = Field(default=None, ge=1, le=100)
    long_term_enabled: bool | None = Field(default=None)


class MessageRead(BaseModel):
    """Serialized representation of a stored chat message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: str
    content: str
    sequence_number: int
    token_count: int | None = None
    created_at: datetime


class ConversationSummaryRead(BaseModel):
    """Conversation metadata returned in sidebar listings."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: str
    title: str
    memory_strategy: str
    window_size: int
    long_term_enabled: bool
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class ConversationDetailRead(ConversationSummaryRead):
    """Full conversation metadata together with ordered message history."""

    messages: list[MessageRead] = Field(default_factory=list)


__all__ = [
    "ConversationCreate",
    "ConversationDetailRead",
    "ConversationSummaryRead",
    "ConversationUpdate",
    "MemoryStrategyType",
    "MessageRead",
]
