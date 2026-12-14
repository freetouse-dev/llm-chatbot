"""Pydantic request and response schemas for chat endpoints and memory inspection."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.conversation import MemoryStrategyType


class PromptMessagePreview(BaseModel):
    """Compact preview of one message actually supplied to the LLM."""

    role: str
    content: str


class EntityMemoryRead(BaseModel):
    """Serialized view of an extracted entity and its stored facts."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID | None = None
    user_id: str
    scope: str
    entity_name: str
    entity_type: str
    facts: list[str] = Field(default_factory=list)
    description: str = ""
    updated_at: datetime | None = None


class SemanticMemoryRead(BaseModel):
    """Serialized view of a distilled semantic or long-term fact stored with pgvector."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    conversation_id: UUID | None = None
    user_id: str
    scope: str
    fact_text: str
    category: str
    importance: float
    is_active: bool = True
    superseded_by_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_json")
    similarity: float | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class LongTermMemoryCreate(BaseModel):
    """Payload for manually creating a user-scoped long-term memory."""

    user_id: str = Field(
        default="default_user",
        min_length=1,
        max_length=128,
        description="Owner user_id isolating this long-term memory across conversations.",
    )
    fact_text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Durable user preference or fact remembered across sessions.",
    )
    category: str = Field(
        default="preference",
        min_length=1,
        max_length=64,
        description="Category such as preference, profile, skill, project, constraint, or fact.",
    )
    importance: float = Field(default=0.8, ge=0.1, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LongTermMemoryUpdate(BaseModel):
    """Payload for updating an existing user-scoped long-term memory."""

    fact_text: str | None = Field(default=None, min_length=1, max_length=2000)
    category: str | None = Field(default=None, min_length=1, max_length=64)
    importance: float | None = Field(default=None, ge=0.1, le=1.0)
    is_active: bool | None = None
    metadata: dict[str, Any] | None = None


class EpisodicMemoryRead(BaseModel):
    """Serialized view of a timestamped interaction event and its outcome."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    conversation_id: UUID | None = None
    user_id: str
    scope: str
    title: str
    event_summary: str
    outcome: str | None = None
    occurred_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_json")
    similarity: float | None = None


class MemoryDebugInfo(BaseModel):
    """Observability details showing how the active memory strategy built the prompt."""

    strategy: str
    window_size: int | None = None
    long_term_enabled: bool = False
    total_history_messages: int
    messages_sent_to_llm: int
    dropped_messages: int = 0
    summary_text: str | None = None
    summary_updated: bool = False
    retrieved_entities: list[EntityMemoryRead] = Field(default_factory=list)
    extracted_entity_count: int = 0
    retrieved_semantic: list[SemanticMemoryRead] = Field(default_factory=list)
    extracted_semantic_count: int = 0
    retrieved_episodes: list[EpisodicMemoryRead] = Field(default_factory=list)
    extracted_episode_count: int = 0
    retrieved_long_term: list[SemanticMemoryRead] = Field(default_factory=list)
    extracted_long_term_count: int = 0
    prompt_messages: list[PromptMessagePreview] = Field(default_factory=list)


class MemorySummaryRead(BaseModel):
    """Stored running summary metadata for a conversation."""

    model_config = ConfigDict(from_attributes=True)

    conversation_id: UUID
    user_id: str
    summary_text: str
    summarized_up_to_seq: int
    message_count_summarized: int
    updated_at: datetime | None = None


class ChatRequest(BaseModel):
    """Input payload accepted by the chat endpoint."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=16000,
        description="User message sent to the chatbot.",
    )
    conversation_id: UUID | None = Field(
        default=None,
        description="Optional conversation UUID (and LangGraph thread_id) to continue.",
    )
    user_id: str = Field(
        default="default_user",
        min_length=1,
        max_length=128,
        description="User scope identifier for conversation isolation.",
    )
    memory_strategy: MemoryStrategyType | None = Field(
        default=None,
        description=(
            "Memory strategy override ('none', 'buffer', 'window', 'summary', "
            "'summary_buffer', 'entity', 'semantic', or 'episodic')."
        ),
    )
    window_size: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Recent message count for window-based strategies.",
    )
    long_term_enabled: bool | None = Field(
        default=None,
        description="Optional override enabling cross-session long-term memory for this conversation.",
    )
    system_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional system instruction to override the default assistant prompt.",
    )


class ChatResponse(BaseModel):
    """Output payload returned by the chat endpoint."""

    reply: str = Field(..., description="Assistant response text generated by Gemini.")
    model: str = Field(..., description="Gemini model identifier used for generation.")
    memory_strategy: str = Field(
        default="none",
        description="Memory strategy applied to this turn.",
    )
    long_term_enabled: bool = Field(
        default=False,
        description="Whether cross-session long-term memory was active for this turn.",
    )
    conversation_id: UUID | None = Field(
        default=None,
        description="Conversation UUID when persistence/memory is active.",
    )
    message_count: int | None = Field(
        default=None,
        description="Total messages persisted in this conversation after the turn.",
    )
    usage: dict[str, int] | None = Field(
        default=None,
        description="Optional token usage counts reported by the LLM.",
    )
    memory_debug: MemoryDebugInfo | None = Field(
        default=None,
        description="Details of what context was supplied to the LLM for learning inspection.",
    )


__all__ = [
    "ChatRequest",
    "ChatResponse",
    "EntityMemoryRead",
    "EpisodicMemoryRead",
    "LongTermMemoryCreate",
    "LongTermMemoryUpdate",
    "MemoryDebugInfo",
    "MemorySummaryRead",
    "PromptMessagePreview",
    "SemanticMemoryRead",
]
