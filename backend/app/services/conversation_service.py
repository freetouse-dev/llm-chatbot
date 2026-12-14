"""Database CRUD and message-ordering helpers for conversations."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.memory import delete_thread_checkpoints, get_conninfo_from_session
from app.models import Conversation, Message, utc_now
from app.schemas import ConversationCreate, ConversationUpdate


def create_conversation(db: Session, payload: ConversationCreate) -> Conversation:
    """Create and persist a new conversation thread in PostgreSQL."""
    conversation = Conversation(
        user_id=payload.user_id,
        title=payload.title.strip() or "New Conversation",
        memory_strategy=payload.memory_strategy,
        window_size=payload.window_size,
        long_term_enabled=payload.long_term_enabled,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def list_conversations(
    db: Session,
    user_id: str = "default_user",
) -> list[tuple[Conversation, int]]:
    """Return all conversations for a user ordered by most recently updated."""
    stmt = (
        select(Conversation, func.count(Message.id).label("message_count"))
        .outerjoin(Message, Message.conversation_id == Conversation.id)
        .where(Conversation.user_id == user_id)
        .group_by(Conversation.id)
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [(row[0], int(row[1])) for row in rows]


def get_conversation(
    db: Session,
    conversation_id: UUID,
    user_id: str | None = None,
) -> Conversation | None:
    """Fetch a single conversation with its ordered messages, scoped by user_id."""
    stmt = (
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conversation_id)
    )
    if user_id is not None:
        stmt = stmt.where(Conversation.user_id == user_id)
    return db.execute(stmt).scalar_one_or_none()


def update_conversation(
    db: Session,
    conversation_id: UUID,
    payload: ConversationUpdate,
    user_id: str | None = None,
) -> tuple[Conversation, int] | None:
    """Update a conversation's title or memory configuration."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        return None

    if payload.title is not None:
        conversation.title = payload.title.strip() or conversation.title
    if payload.memory_strategy is not None:
        conversation.memory_strategy = payload.memory_strategy
    if payload.window_size is not None:
        conversation.window_size = payload.window_size
    if payload.long_term_enabled is not None:
        conversation.long_term_enabled = payload.long_term_enabled
    conversation.updated_at = utc_now()

    msg_count = len(conversation.messages)
    db.commit()
    db.refresh(conversation)
    return conversation, msg_count


def delete_conversation(
    db: Session,
    conversation_id: UUID,
    user_id: str | None = None,
) -> bool:
    """Delete a conversation, its cascaded messages, and its LangGraph checkpoints."""
    conversation = get_conversation(db, conversation_id=conversation_id, user_id=user_id)
    if conversation is None:
        return False

    conninfo = get_conninfo_from_session(db)
    db.delete(conversation)
    db.commit()

    # Keep LangGraph checkpoint tables in sync when a conversation is deleted.
    delete_thread_checkpoints(conninfo=conninfo, thread_id=str(conversation_id))
    return True


def append_turn_messages(
    db: Session,
    conversation_id: UUID,
    user_message: str,
    assistant_reply: str,
    assistant_tokens: int | None = None,
) -> int:
    """Persist a user+assistant turn in deterministic sequence order.

    Returns:
        Total message count in the conversation after saving this turn.
    """
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} no longer exists.")

    max_seq = db.execute(
        select(func.coalesce(func.max(Message.sequence_number), 0)).where(
            Message.conversation_id == conversation_id
        )
    ).scalar_one()

    next_seq = int(max_seq) + 1
    user_row = Message(
        conversation_id=conversation_id,
        role="user",
        content=user_message,
        sequence_number=next_seq,
    )
    assistant_row = Message(
        conversation_id=conversation_id,
        role="assistant",
        content=assistant_reply,
        sequence_number=next_seq + 1,
        token_count=assistant_tokens,
    )

    if conversation.title == "New Conversation":
        snippet = " ".join(user_message.split())
        conversation.title = snippet[:57] + "..." if len(snippet) > 60 else snippet
    conversation.updated_at = utc_now()

    db.add_all([user_row, assistant_row])
    db.commit()
    return next_seq + 1


__all__ = [
    "append_turn_messages",
    "create_conversation",
    "delete_conversation",
    "get_conversation",
    "list_conversations",
    "update_conversation",
]
