"""Entity extraction, upsert, and retrieval backed by PostgreSQL."""

import json
import re
from typing import Any
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core import get_logger
from app.models import EntityMemory, utc_now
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

ENTITY_EXTRACTION_PROMPT = (
    "You are an entity memory extractor. Identify important named entities "
    "(people, projects, organizations, tools, products, locations) and factual "
    "attributes mentioned in the latest user turn. "
    "Respond ONLY with a JSON array of objects, each having keys: "
    '"entity_name" (string), "entity_type" (person|project|organization|tool|location|general), '
    '"facts" (array of concise factual strings), and "description" (1-sentence summary). '
    "If no concrete entities or facts are stated, respond with []."
)


def list_conversation_entities(
    db: Session,
    conversation_id: UUID,
    user_id: str,
) -> list[EntityMemory]:
    """Return all entity profiles stored for a conversation ordered by recent update."""
    stmt = (
        select(EntityMemory)
        .where(
            EntityMemory.conversation_id == conversation_id,
            EntityMemory.user_id == user_id,
            EntityMemory.scope == "conversation",
        )
        .order_by(EntityMemory.updated_at.desc(), EntityMemory.entity_name.asc())
    )
    return list(db.execute(stmt).scalars().all())


def retrieve_relevant_entities(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    query_text: str,
    limit: int = 8,
) -> list[EntityMemory]:
    """Retrieve relevant entities for the incoming user message.

    Entities directly named or referenced in ``query_text`` are prioritized,
    followed by recently updated entities so follow-up pronoun questions still work.
    """
    entities = list_conversation_entities(
        db=db, conversation_id=conversation_id, user_id=user_id
    )
    if not entities:
        return []

    lowered_query = query_text.lower()
    query_tokens = {tok for tok in re.findall(r"[a-z0-9_]+", lowered_query) if len(tok) >= 3}

    def relevance_score(entity: EntityMemory) -> tuple[int, float]:
        name_lower = entity.entity_name.lower()
        if name_lower in lowered_query:
            return (2, entity.updated_at.timestamp())
        name_tokens = {tok for tok in re.findall(r"[a-z0-9_]+", name_lower) if len(tok) >= 3}
        fact_tokens = {
            tok
            for fact in entity.facts
            for tok in re.findall(r"[a-z0-9_]+", fact.lower())
            if len(tok) >= 3
        }
        overlap = len(query_tokens & (name_tokens | fact_tokens))
        return (1 if overlap > 0 else 0, entity.updated_at.timestamp())

    ranked = sorted(entities, key=relevance_score, reverse=True)
    return ranked[:limit]


def should_extract_entities(user_message: str) -> bool:
    """Skip entity extraction on trivial greetings or ultra-short acknowledgements."""
    cleaned = user_message.strip().lower().rstrip("!.?")
    if len(cleaned) < 6 or cleaned in _TRIVIAL_MESSAGES:
        return False
    return True


def parse_extracted_entities(raw_text: str) -> list[dict[str, Any]]:
    """Parse JSON entity extraction output, stripping optional Markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Entity extractor returned non-JSON output; skipping update.")
        return []

    if not isinstance(parsed, list):
        return []

    valid_items: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        name = str(item.get("entity_name", "")).strip()
        if not name:
            continue
        entity_type = str(item.get("entity_type", "general")).strip().lower() or "general"
        raw_facts = item.get("facts", [])
        facts = [str(f).strip() for f in raw_facts if str(f).strip()] if isinstance(raw_facts, list) else []
        description = str(item.get("description", "")).strip()
        if not description and facts:
            description = "; ".join(facts[:3])
        valid_items.append(
            {
                "entity_name": name[:255],
                "entity_type": entity_type[:64],
                "facts": facts,
                "description": description,
            }
        )
    return valid_items


def _merge_facts(existing_facts: list[str], new_facts: list[str]) -> list[str]:
    """Merge fact lists while deduplicating case-insensitively and keeping newest updates."""
    merged: list[str] = []
    seen: set[str] = set()
    for fact in [*existing_facts, *new_facts]:
        key = fact.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(fact.strip())
    return merged[-15:]


def extract_and_upsert_entities(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    user_message: str,
    assistant_reply: str,
    llm: Any,
) -> int:
    """Extract entities from the latest turn and upsert them into PostgreSQL.

    Returns:
        Count of entities created or updated.
    """
    if not should_extract_entities(user_message):
        return 0

    existing = list_conversation_entities(
        db=db, conversation_id=conversation_id, user_id=user_id
    )
    existing_summary = "\n".join(
        f"- {e.entity_name} ({e.entity_type}): {', '.join(e.facts[:5])}"
        for e in existing[:10]
    )

    extraction_input = (
        f"Existing known entities:\n{existing_summary or '(none)'}\n\n"
        f"Latest turn:\nUser: {user_message}\nAssistant: {assistant_reply}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=ENTITY_EXTRACTION_PROMPT),
            HumanMessage(content=extraction_input),
        ]
    )
    extracted = parse_extracted_entities(extract_text_content(response.content))
    if not extracted:
        return 0

    updated_count = 0
    for item in extracted:
        stmt = select(EntityMemory).where(
            EntityMemory.conversation_id == conversation_id,
            EntityMemory.user_id == user_id,
            EntityMemory.scope == "conversation",
            func.lower(EntityMemory.entity_name) == item["entity_name"].lower(),
        )
        record = db.execute(stmt).scalar_one_or_none()

        if record is None:
            record = EntityMemory(
                conversation_id=conversation_id,
                user_id=user_id,
                scope="conversation",
                entity_name=item["entity_name"],
                entity_type=item["entity_type"],
                facts=item["facts"],
                description=item["description"],
            )
            db.add(record)
        else:
            record.entity_type = item["entity_type"]
            record.facts = _merge_facts(record.facts or [], item["facts"])
            if item["description"]:
                record.description = item["description"]
            record.updated_at = utc_now()
        updated_count += 1

    db.commit()
    return updated_count


__all__ = [
    "ENTITY_EXTRACTION_PROMPT",
    "extract_and_upsert_entities",
    "list_conversation_entities",
    "parse_extracted_entities",
    "retrieve_relevant_entities",
    "should_extract_entities",
]
