"""Episodic memory capture, timestamped storage, and experience retrieval."""

import json
import re
from typing import Any
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core import get_logger
from app.models import EpisodicMemory, utc_now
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

EPISODIC_EXTRACTION_PROMPT = (
    "You are an episodic memory recorder. Capture a meaningful interaction event "
    "ONLY when the turn represents a notable experience, solved problem, bug fix, "
    "decision made, milestone reached, or concrete plan agreed upon. "
    "Do NOT record routine greetings or generic Q&A with no event/outcome. "
    "Respond ONLY with either null or a single JSON object having keys: "
    '"title" (short 3-8 word event title), '
    '"event_summary" (1-2 sentences describing what happened), '
    '"outcome" (what was decided, resolved, or achieved), '
    '"event_type" (bugfix|decision|milestone|troubleshooting|learning), and '
    '"tags" (array of up to 4 short lowercase keywords).'
)


def list_episodic_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
) -> list[EpisodicMemory]:
    """List timestamped episodes for a conversation ordered newest first."""
    stmt = (
        select(EpisodicMemory)
        .where(
            EpisodicMemory.conversation_id == conversation_id,
            EpisodicMemory.user_id == user_id,
            EpisodicMemory.scope == "conversation",
        )
        .order_by(EpisodicMemory.occurred_at.desc(), EpisodicMemory.created_at.desc())
    )
    return list(db.execute(stmt).scalars().all())


def retrieve_episodic_memories(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    query_text: str,
    embeddings: Any | None = None,
    limit: int = 4,
    max_distance: float = 0.78,
) -> list[tuple[EpisodicMemory, float | None]]:
    """Retrieve related past interaction episodes using pgvector similarity search."""
    count = db.execute(
        select(func.count(EpisodicMemory.id)).where(
            EpisodicMemory.conversation_id == conversation_id,
            EpisodicMemory.user_id == user_id,
            EpisodicMemory.scope == "conversation",
        )
    ).scalar_one()

    if int(count) == 0:
        return []

    if embeddings is not None:
        embedded_count = db.execute(
            select(func.count(EpisodicMemory.id)).where(
                EpisodicMemory.conversation_id == conversation_id,
                EpisodicMemory.user_id == user_id,
                EpisodicMemory.scope == "conversation",
                EpisodicMemory.embedding.is_not(None),
            )
        ).scalar_one()

        if int(embedded_count) > 0:
            query_vector = embeddings.embed_query(query_text)
            distance_expr = EpisodicMemory.embedding.cosine_distance(query_vector)
            stmt = (
                select(EpisodicMemory, distance_expr.label("distance"))
                .where(
                    EpisodicMemory.conversation_id == conversation_id,
                    EpisodicMemory.user_id == user_id,
                    EpisodicMemory.scope == "conversation",
                    EpisodicMemory.embedding.is_not(None),
                )
                .order_by(distance_expr, EpisodicMemory.occurred_at.desc())
                .limit(limit)
            )
            rows = db.execute(stmt).all()
            matches: list[tuple[EpisodicMemory, float | None]] = []
            for episode_row, dist in rows:
                distance_val = float(dist)
                if distance_val <= max_distance:
                    similarity = round(max(0.0, 1.0 - distance_val), 4)
                    matches.append((episode_row, similarity))
            return matches

    recent = list_episodic_memories(
        db=db, conversation_id=conversation_id, user_id=user_id
    )[:limit]
    return [(row, None) for row in recent]


def should_extract_episode(user_message: str) -> bool:
    """Skip episodic extraction on trivial greetings or ultra-short turns."""
    cleaned = user_message.strip().lower().rstrip("!.?")
    if len(cleaned) < 10 or cleaned in _TRIVIAL_MESSAGES:
        return False
    return True


def parse_extracted_episode(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON episode output (or null) from the LLM."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    if not cleaned or cleaned.lower() == "null":
        return None

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Episodic extractor returned non-JSON output; skipping.")
        return None

    if isinstance(parsed, list):
        parsed = parsed[0] if parsed else None
    if not isinstance(parsed, dict):
        return None

    title = str(parsed.get("title", "")).strip()
    event_summary = str(parsed.get("event_summary", "")).strip()
    if not title or not event_summary:
        return None

    outcome_raw = parsed.get("outcome")
    outcome = str(outcome_raw).strip() if outcome_raw else None
    event_type = str(parsed.get("event_type", "learning")).strip().lower() or "learning"
    raw_tags = parsed.get("tags", [])
    tags = (
        [str(t).strip().lower() for t in raw_tags if str(t).strip()][:5]
        if isinstance(raw_tags, list)
        else []
    )
    return {
        "title": title[:255],
        "event_summary": event_summary,
        "outcome": outcome,
        "event_type": event_type[:64],
        "tags": tags,
    }


def extract_and_store_episode(
    db: Session,
    conversation_id: UUID,
    user_id: str,
    user_message: str,
    assistant_reply: str,
    llm: Any,
    embeddings: Any | None = None,
) -> int:
    """Capture a meaningful interaction episode and persist it to PostgreSQL."""
    if not should_extract_episode(user_message):
        return 0

    prompt_input = f"User: {user_message}\nAssistant: {assistant_reply}"
    response = llm.invoke(
        [
            SystemMessage(content=EPISODIC_EXTRACTION_PROMPT),
            HumanMessage(content=prompt_input),
        ]
    )
    parsed = parse_extracted_episode(extract_text_content(response.content))
    if parsed is None:
        return 0

    vector = None
    if embeddings is not None:
        embed_text = f"{parsed['title']}. {parsed['event_summary']}"
        if parsed["outcome"]:
            embed_text += f" Outcome: {parsed['outcome']}"
        vector = embeddings.embed_query(embed_text)

    episode = EpisodicMemory(
        conversation_id=conversation_id,
        user_id=user_id,
        scope="conversation",
        title=parsed["title"],
        event_summary=parsed["event_summary"],
        outcome=parsed["outcome"],
        embedding=vector,
        occurred_at=utc_now(),
        metadata_json={
            "event_type": parsed["event_type"],
            "tags": parsed["tags"],
        },
    )
    db.add(episode)
    db.commit()
    return 1


__all__ = [
    "EPISODIC_EXTRACTION_PROMPT",
    "extract_and_store_episode",
    "list_episodic_memories",
    "parse_extracted_episode",
    "retrieve_episodic_memories",
    "should_extract_episode",
]
