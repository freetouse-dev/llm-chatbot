"""Memory inspection and long-term memory CRUD endpoints."""

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.chat import get_embeddings_dependency
from app.database import get_db
from app.memory import (
    clear_conversation_memories,
    clear_long_term_memories,
    create_long_term_memory,
    delete_long_term_memory,
    get_conninfo_from_session,
    get_conversation_summary,
    list_conversation_entities,
    list_episodic_memories,
    list_long_term_memories,
    list_semantic_memories,
    update_long_term_memory,
)
from app.schemas import (
    EntityMemoryRead,
    EpisodicMemoryRead,
    LongTermMemoryCreate,
    LongTermMemoryUpdate,
    MemorySummaryRead,
    SemanticMemoryRead,
)
from app.services import get_conversation

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get("/long-term", response_model=list[SemanticMemoryRead])
def list_long_term_memories_endpoint(
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    include_inactive: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> list[SemanticMemoryRead]:
    """Return user-scoped long-term memories shared across conversations."""
    memories = list_long_term_memories(
        db=db,
        user_id=user_id,
        include_inactive=include_inactive,
    )
    return [SemanticMemoryRead.model_validate(m) for m in memories]


@router.post(
    "/long-term",
    response_model=SemanticMemoryRead,
    status_code=status.HTTP_201_CREATED,
)
def create_long_term_memory_endpoint(
    payload: LongTermMemoryCreate,
    embeddings: Any = Depends(get_embeddings_dependency),
    db: Session = Depends(get_db),
) -> SemanticMemoryRead:
    """Manually store and embed a user-scoped long-term memory."""
    if embeddings is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is required to embed long-term memories.",
        )

    memory = create_long_term_memory(
        db=db,
        user_id=payload.user_id,
        fact_text=payload.fact_text,
        embeddings=embeddings,
        category=payload.category,
        importance=payload.importance,
        metadata=payload.metadata,
    )
    return SemanticMemoryRead.model_validate(memory)


@router.patch("/long-term/{memory_id}", response_model=SemanticMemoryRead)
def update_long_term_memory_endpoint(
    memory_id: UUID,
    payload: LongTermMemoryUpdate,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    embeddings: Any = Depends(get_embeddings_dependency),
    db: Session = Depends(get_db),
) -> SemanticMemoryRead:
    """Update a user-scoped long-term memory and refresh its pgvector embedding if edited."""
    if payload.fact_text is not None and embeddings is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is required to re-embed updated long-term memories.",
        )

    updated = update_long_term_memory(
        db=db,
        memory_id=memory_id,
        user_id=user_id,
        embeddings=embeddings,
        fact_text=payload.fact_text,
        category=payload.category,
        importance=payload.importance,
        is_active=payload.is_active,
        metadata=payload.metadata,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Long-term memory not found.",
        )
    return SemanticMemoryRead.model_validate(updated)


@router.delete("/long-term/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_long_term_memory_endpoint(
    memory_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> Response:
    """Delete one user-scoped long-term memory isolated by user_id."""
    deleted = delete_long_term_memory(db=db, memory_id=memory_id, user_id=user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Long-term memory not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/long-term")
def clear_long_term_memories_endpoint(
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    """Clear all user-scoped long-term memories for the given user_id."""
    deleted_count = clear_long_term_memories(db=db, user_id=user_id)
    return {"deleted_count": deleted_count}


@router.get("/{conversation_id}/summary", response_model=MemorySummaryRead)
def get_summary_memory_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> MemorySummaryRead:
    """Return the stored running summary for a user's conversation."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    summary = get_conversation_summary(db, conversation_id=conversation_id)
    if summary is None:
        return MemorySummaryRead(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            summary_text="",
            summarized_up_to_seq=0,
            message_count_summarized=0,
            updated_at=None,
        )
    return MemorySummaryRead.model_validate(summary)


@router.get("/{conversation_id}/entities", response_model=list[EntityMemoryRead])
def get_entity_memory_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> list[EntityMemoryRead]:
    """Return all extracted entity profiles stored for a user's conversation."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    entities = list_conversation_entities(
        db=db, conversation_id=conversation_id, user_id=user_id
    )
    return [EntityMemoryRead.model_validate(e) for e in entities]


@router.get("/{conversation_id}/semantic", response_model=list[SemanticMemoryRead])
def get_semantic_memory_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    include_inactive: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> list[SemanticMemoryRead]:
    """Return distilled semantic facts (active and superseded) for a conversation."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    memories = list_semantic_memories(
        db=db,
        conversation_id=conversation_id,
        user_id=user_id,
        include_inactive=include_inactive,
    )
    return [SemanticMemoryRead.model_validate(m) for m in memories]


@router.get("/{conversation_id}/episodes", response_model=list[EpisodicMemoryRead])
def get_episodic_memory_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> list[EpisodicMemoryRead]:
    """Return timestamped interaction episodes recorded for a conversation."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    episodes = list_episodic_memories(
        db=db, conversation_id=conversation_id, user_id=user_id
    )
    return [EpisodicMemoryRead.model_validate(ep) for ep in episodes]


@router.delete("/{conversation_id}")
def clear_conversation_memory_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> dict[str, dict[str, int]]:
    """Clear derived conversation-scoped memories while preserving long-term user memories."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    conninfo = get_conninfo_from_session(db)
    cleared = clear_conversation_memories(
        db=db,
        conversation_id=conversation_id,
        user_id=user_id,
        conninfo=conninfo,
    )
    return {"cleared": cleared}


__all__ = ["router"]
