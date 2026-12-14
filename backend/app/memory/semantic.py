"""Semantic memory extraction, conflict resolution, and pgvector similarity search."""

import json
import re
from typing import Any
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core import get_logger
from app.models import SemanticMemory, utc_now
from app.services.llm_service import extract_text_content

logger = get_logger(__name__)

_TRIVIAL_MESSAGES = {
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "thanks",
    "thank you",
    "bye",
    "yes",
    "no",
    "cool",
    "great",
}

SEMANTIC_EXTRACTION_PROMPT = (
    "You are a semantic memory distiller. Extract ONLY durable, reusable facts, "
    "preferences, constraints, skills, or decisions stated by the user. "
    "Do NOT store greetings, questions, or ephemeral chit-chat. "
    "If a new fact contradicts or updates an existing fact listed below, set "
    '"supersedes" to the exact existing fact text being replaced. '
    "If an existing fact already captures the exact same meaning, do NOT emit a duplicate. "
    "Respond ONLY with a JSON array of objects having keys: "
    '"fact_text" (string), "category" (preference|skill|project|constraint|fact), '
    '"importance" (number 0.1-1.0), and "supersedes" (string or null). '
    "Return [] if there are no durable new facts."
)


def list_semantic_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    include_inactive: bool = False,
) -> list[SemanticMemory]:
    """List stored semantic facts for a conversation ordered by recency."""
    stmt = select(SemanticMemory).where(
        SemanticMemory.conversation_id == conversation_id,
        SemanticMemory.user_id == user_id,
        SemanticMemory.scope == "conversation",
    )
    if not include_inactive:
        stmt = stmt.where(SemanticMemory.is_active.is_(True))
    stmt = stmt.order_by(SemanticMemory.is_active.desc(), SemanticMemory.updated_at.desc())
    return list(db.execute(stmt).scalars().all())


def retrieve_semantic_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    query_text: str,
    embeddings: Any,
    limit: int = 5,
    max_distance: float = 0.75,
) -> list[tuple[SemanticMemory, float]]:
    """Retrieve semantically similar active facts via pgvector cosine distance.

    Returns:
        List of ``(SemanticMemory, similarity_score)`` tuples sorted by highest similarity.
    """
    active_count = db.execute(
        select(func.count(SemanticMemory.id)).where(
            SemanticMemory.conversation_id == conversation_id,
            SemanticMemory.user_id == user_id,
            SemanticMemory.scope == "conversation",
            SemanticMemory.is_active.is_(True),
        )
    ).scalar_one()

    if int(active_count) == 0:
        # Skip calling Gemini embeddings when no semantic facts are stored yet.
        return []

    query_vector = embeddings.embed_query(query_text)
    distance_expr = SemanticMemory.embedding.cosine_distance(query_vector)
    stmt = (
        select(SemanticMemory, distance_expr.label("distance"))
        .where(
            SemanticMemory.conversation_id == conversation_id,
            SemanticMemory.user_id == user_id,
            SemanticMemory.scope == "conversation",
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


def should_extract_semantic_facts(user_message: str) -> bool:
    """Avoid calling Gemini extraction on trivial greetings or ultra-short inputs."""
    cleaned = user_message.strip().lower().rstrip("!.?")
    if len(cleaned) < 8 or cleaned in _TRIVIAL_MESSAGES:
        return False
    return True


def parse_extracted_facts(raw_text: str) -> list[dict[str, Any]]:
    """Parse JSON semantic fact array, stripping optional Markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Semantic fact extractor returned non-JSON output; skipping.")
        return []

    if not isinstance(parsed, list):
        return []

    items: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        fact_text = str(item.get("fact_text", "")).strip()
        if not fact_text:
            continue
        category = str(item.get("category", "fact")).strip().lower() or "fact"
        try:
            importance = float(item.get("importance", 0.7))
        except (TypeError, ValueError):
            importance = 0.7
        importance = max(0.1, min(1.0, importance))
        supersedes_raw = item.get("supersedes")
        supersedes = str(supersedes_raw).strip() if supersedes_raw else None
        items.append(
            {
                "fact_text": fact_text,
                "category": category[:64],
                "importance": importance,
                "supersedes": supersedes,
            }
        )
    return items


def extract_and_store_semantic_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    user_message: str,
    assistant_reply: str,
    llm: Any,
    embeddings: Any,
) -> int:
    """Distill durable facts, generate embeddings, supersede conflicts, and store in pgvector."""
    if not should_extract_semantic_facts(user_message):
        return 0

    existing_active = list_semantic_memories(
        db=db, conversation_id=conversation_id, user_id=user_id, include_inactive=False
    )
    existing_lines = "\n".join(f"- {m.fact_text}" for m in existing_active[:15])
    extraction_prompt = (
        f"Existing active facts:\n{existing_lines or '(none)'}\n\n"
        f"Latest turn:\nUser: {user_message}\nAssistant: {assistant_reply}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=SEMANTIC_EXTRACTION_PROMPT),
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
        # Skip exact case-insensitive duplicate facts.
        if any(m.fact_text.strip().lower() == fact_lower for m in existing_active):
            continue

        new_memory = SemanticMemory(
            conversation_id=conversation_id,
            user_id=user_id,
            scope="conversation",
            fact_text=item["fact_text"],
            category=item["category"],
            embedding=vector,
            importance=item["importance"],
            is_active=True,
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
    "SEMANTIC_EXTRACTION_PROMPT",
    "extract_and_store_semantic_memories",
    "list_semantic_memories",
    "parse_extracted_facts",
    "retrieve_semantic_memories",
    "should_extract_semantic_facts",
]
