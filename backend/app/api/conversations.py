"""Conversation management endpoints backed by PostgreSQL."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    ConversationCreate,
    ConversationDetailRead,
    ConversationSummaryRead,
    ConversationUpdate,
    MessageRead,
)
from app.services import (
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    update_conversation,
)

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationSummaryRead, status_code=status.HTTP_201_CREATED)
def create_conversation_endpoint(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
) -> ConversationSummaryRead:
    """Create a new isolated conversation thread."""
    conv = create_conversation(db, payload)
    return ConversationSummaryRead(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        memory_strategy=conv.memory_strategy,
        window_size=conv.window_size,
        long_term_enabled=conv.long_term_enabled,
        message_count=0,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("", response_model=list[ConversationSummaryRead])
def list_conversations_endpoint(
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> list[ConversationSummaryRead]:
    """List conversations belonging to a user ordered by most recent activity."""
    rows = list_conversations(db, user_id=user_id)
    return [
        ConversationSummaryRead(
            id=conv.id,
            user_id=conv.user_id,
            title=conv.title,
            memory_strategy=conv.memory_strategy,
            window_size=conv.window_size,
            long_term_enabled=conv.long_term_enabled,
            message_count=msg_count,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )
        for conv, msg_count in rows
    ]


@router.get("/{conversation_id}", response_model=ConversationDetailRead)
def get_conversation_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> ConversationDetailRead:
    """Retrieve a conversation along with its full ordered message history."""
    conv = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    return ConversationDetailRead(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        memory_strategy=conv.memory_strategy,
        window_size=conv.window_size,
        long_term_enabled=conv.long_term_enabled,
        message_count=len(conv.messages),
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[MessageRead.model_validate(msg) for msg in conv.messages],
    )


@router.patch("/{conversation_id}", response_model=ConversationSummaryRead)
def update_conversation_endpoint(
    conversation_id: UUID,
    payload: ConversationUpdate,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> ConversationSummaryRead:
    """Update a conversation's active memory strategy, window size, or title."""
    result = update_conversation(
        db,
        conversation_id=conversation_id,
        payload=payload,
        user_id=user_id,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    conv, msg_count = result
    return ConversationSummaryRead(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        memory_strategy=conv.memory_strategy,
        window_size=conv.window_size,
        long_term_enabled=conv.long_term_enabled,
        message_count=msg_count,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation_endpoint(
    conversation_id: UUID,
    user_id: str = Query(default="default_user", min_length=1, max_length=128),
    db: Session = Depends(get_db),
) -> Response:
    """Delete a conversation, its stored messages, and its LangGraph checkpoints."""
    deleted = delete_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
