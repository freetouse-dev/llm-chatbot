"""Persistent cross-conversation long-term user memory backed by PostgreSQL + pgvector."""

from typing import Any
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core import get_logger
from app.memory.checkpointer import delete_thread_checkpoints
from app.memory.semantic import parse_extracted_facts, should_extract_semantic_facts
from app.models import (
    EntityMemory,
    EpisodicMemory,
    MemorySummary,
    SemanticMemory,
    utc_now,
)
from app.services.llm_service import extract_text_content

logger = get_logger(__name__)

LONG_TERM_EXTRACTION_PROMPT = (
    "You are a long-term user profile distiller. Extract ONLY durable facts that will "
    "still matter in future separate chat sessions (such as user preferences, preferred "
    "languages or tools, job role, name, recurring constraints, or ongoing goals). "
    "Do NOT store greetings, one-off questions, or temporary task chatter. "
    "If a new fact updates or contradicts an existing user memory listed below, set "
    '"supersedes" to the exact existing fact text being replaced. '
    "If an existing memory already captures the same meaning, do NOT emit a duplicate. "
    "Respond ONLY with a JSON array of objects having keys: "
    '"fact_text" (string), "category" (preference|profile|skill|project|constraint|fact), '
    '"importance" (number 0.1-1.0), and "supersedes" (string or null). '
    "Return [] if there are no durable cross-session facts."
)


def list_long_term_memories(
    db: Session,
    user_id: str,
    include_inactive: bool = False,
) -> list[SemanticMemory]:
    """List cross-conversation user-scoped long-term memories ordered by status and recency."""
    stmt = select(SemanticMemory).where(
        SemanticMemory.user_id == user_id,
        SemanticMemory.scope == "user",
    )
    if not include_inactive:
        stmt = stmt.where(SemanticMemory.is_active.is_(True))
    stmt = stmt.order_by(SemanticMemory.is_active.desc(), SemanticMemory.updated_at.desc())
    return list(db.execute(stmt).scalars().all())


def create_long_term_memory(
    db: Session,
    user_id: str,
    fact_text: str,
    embeddings: Any,
    category: str = "preference",
    importance: float = 0.8,
    metadata: dict[str, Any] | None = None,
    conversation_id: UUID | None = None,
) -> SemanticMemory:
    """Create and embed a user-scoped long-term memory in PostgreSQL pgvector."""
    cleaned_fact = fact_text.strip()
    vector = embeddings.embed_query(cleaned_fact)
    memory = SemanticMemory(
        user_id=user_id,
        conversation_id=conversation_id,
        scope="user",
        fact_text=cleaned_fact,
        category=category.strip().lower()[:64] or "preference",
        embedding=vector,
        importance=max(0.1, min(1.0, float(importance))),
        is_active=True,
        metadata_json=dict(metadata or {"source": "manual"}),
    )
    db.add(memory)
    db.commit()
    db.refresh(memory)
    return memory


def update_long_term_memory(
    db: Session,
    memory_id: UUID,
    user_id: str,
    embeddings: Any | None = None,
    fact_text: str | None = None,
    category: str | None = None,
    importance: float | None = None,
    is_active: bool | None = None,
    metadata: dict[str, Any] | None = None,
) -> SemanticMemory | None:
    """Update a user-scoped long-term memory, re-embedding if fact_text changed."""
    stmt = select(SemanticMemory).where(
        SemanticMemory.id == memory_id,
        SemanticMemory.user_id == user_id,
        SemanticMemory.scope == "user",
    )
    memory = db.execute(stmt).scalar_one_or_none()
    if memory is None:
        return None

    if fact_text is not None:
        cleaned = fact_text.strip()
        if cleaned and cleaned != memory.fact_text:
            memory.fact_text = cleaned
            if embeddings is not None:
                memory.embedding = embeddings.embed_query(cleaned)
    if category is not None:
        memory.category = category.strip().lower()[:64] or memory.category
    if importance is not None:
        memory.importance = max(0.1, min(1.0, float(importance)))
    if is_active is not None:
        memory.is_active = bool(is_active)
    if metadata is not None:
        memory.metadata_json = dict(metadata)
    memory.updated_at = utc_now()

    db.commit()
    db.refresh(memory)
    return memory


def delete_long_term_memory(
    db: Session,
    memory_id: UUID,
    user_id: str,
) -> bool:
    """Delete a single user-scoped long-term memory isolated by user_id."""
    stmt = select(SemanticMemory).where(
        SemanticMemory.id == memory_id,
        SemanticMemory.user_id == user_id,
        SemanticMemory.scope == "user",
    )
    memory = db.execute(stmt).scalar_one_or_none()
    if memory is None:
        return False
    db.delete(memory)
    db.commit()
    return True


def clear_long_term_memories(db: Session, user_id: str) -> int:
    """Delete all user-scoped long-term memories belonging to a single user."""
    result = db.execute(
        delete(SemanticMemory).where(
            SemanticMemory.user_id == user_id,
            SemanticMemory.scope == "user",
        )
    )
    db.commit()
    return int(result.rowcount or 0)


def clear_conversation_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    conninfo: str,
) -> dict[str, int]:
    """Clear derived conversation-scoped memories while preserving user long-term memory."""
    summary_deleted = int(
        db.execute(
            delete(MemorySummary).where(
                MemorySummary.conversation_id == conversation_id,
                MemorySummary.user_id == user_id,
            )
        ).rowcount
        or 0
    )
    entities_deleted = int(
        db.execute(
            delete(EntityMemory).where(
                EntityMemory.conversation_id == conversation_id,
                EntityMemory.user_id == user_id,
                EntityMemory.scope == "conversation",
            )
        ).rowcount
        or 0
    )
    semantic_deleted = int(
        db.execute(
            delete(SemanticMemory).where(
                SemanticMemory.conversation_id == conversation_id,
                SemanticMemory.user_id == user_id,
                SemanticMemory.scope == "conversation",
            )
        ).rowcount
        or 0
    )
    episodes_deleted = int(
        db.execute(
            delete(EpisodicMemory).where(
                EpisodicMemory.conversation_id == conversation_id,
                EpisodicMemory.user_id == user_id,
                EpisodicMemory.scope == "conversation",
            )
        ).rowcount
        or 0
    )
    db.commit()

    delete_thread_checkpoints(conninfo=conninfo, thread_id=str(conversation_id))
    return {
        "summary": summary_deleted,
        "entities": entities_deleted,
        "semantic": semantic_deleted,
        "episodes": episodes_deleted,
    }


def retrieve_long_term_memories(
    db: Session,
    user_id: str,
    query_text: str,
    embeddings: Any,
    limit: int = 6,
    max_distance: float = 0.80,
) -> list[tuple[SemanticMemory, float]]:
    """Retrieve relevant user-scoped long-term memories across all conversations."""
    active_count = db.execute(
        select(func.count(SemanticMemory.id)).where(
            SemanticMemory.user_id == user_id,
            SemanticMemory.scope == "user",
            SemanticMemory.is_active.is_(True),
        )
    ).scalar_one()

    if int(active_count) == 0:
        return []

    query_vector = embeddings.embed_query(query_text)
    distance_expr = SemanticMemory.embedding.cosine_distance(query_vector)
    stmt = (
        select(SemanticMemory, distance_expr.label("distance"))
        .where(
            SemanticMemory.user_id == user_id,
            SemanticMemory.scope == "user",
            SemanticMemory.is_active.is_(True),
        )
        .order_by(distance_expr)
        .limit(limit)
    )
    rows = db.execute(stmt).all()
    results: list[tuple[SemanticMemory, float]] = []
    for memory_row, dist in rows:
        distance_val = float(dist)
        if distance_val <= max_distance:
            similarity = round(max(0.0, 1.0 - distance_val), 4)
            results.append((memory_row, similarity))
    return results


def extract_and_store_long_term_memories(
    db: Session,
    conversation_id: UUID | None,
    user_id: str,
    user_message: str,
    assistant_reply: str,
    llm: Any,
    embeddings: Any,
) -> int:
    """Extract durable cross-session facts for user_id, handling updates and deduplication."""
    if not should_extract_semantic_facts(user_message):
        return 0

    existing_active = list_long_term_memories(
        db=db, user_id=user_id, include_inactive=False
    )
    existing_lines = "\n".join(f"- {m.fact_text}" for m in existing_active[:20])
    extraction_prompt = (
        f"Existing active user long-term memories:\n{existing_lines or '(none)'}\n\n"
        f"Latest turn:\nUser: {user_message}\nAssistant: {assistant_reply}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=LONG_TERM_EXTRACTION_PROMPT),
            HumanMessage(content=extraction_prompt),
        ]
    )
    extracted = parse_extracted_facts(extract_text_content(response.content))
    if not extracted:
        return 0

    vectors = embeddings.embed_documents([item["fact_text"] for item in extracted])
    stored_count = 0

    for item, vector in zip(extracted, vectors):
        fact_lower = item["fact_text"].lower()
        if any(m.fact_text.strip().lower() == fact_lower for m in existing_active):
            continue

        new_memory = SemanticMemory(
            conversation_id=conversation_id,
            user_id=user_id,
            scope="user",
            fact_text=item["fact_text"],
            category=item["category"],
            embedding=vector,
            importance=item["importance"],
            is_active=True,
            metadata_json={
                "source": "chat",
                "source_conversation_id": str(conversation_id) if conversation_id else None,
            },
        )
        db.add(new_memory)
        db.flush()

        supersedes_target = (item["supersedes"] or "").lower()
        if supersedes_target:
            for old_mem in existing_active:
                old_lower = old_mem.fact_text.strip().lower()
                if old_mem.is_active and (
                    old_lower == supersedes_target or supersedes_target in old_lower
                ):
                    old_mem.is_active = False
                    old_mem.superseded_by_id = new_memory.id
                    old_mem.updated_at = utc_now()

        existing_active.append(new_memory)
        stored_count += 1

    if stored_count > 0:
        db.commit()
    return stored_count


__all__ = [
    "LONG_TERM_EXTRACTION_PROMPT",
    "clear_conversation_memories",
    "clear_long_term_memories",
    "create_long_term_memory",
    "delete_long_term_memory",
    "extract_and_store_long_term_memories",
    "list_long_term_memories",
    "retrieve_long_term_memories",
    "update_long_term_memory",
]
