"""Tests for PostgreSQL configuration, ORM persistence, and pgvector similarity search."""

from pydantic import ValidationError
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.models import Conversation, EMBEDDING_DIMENSIONS, Message, SemanticMemory


def make_unit_vector(hot_index: int, secondary_index: int | None = None) -> list[float]:
    """Create a normalized 768-d test vector pointing along selected dimensions."""
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[hot_index] = 1.0
    if secondary_index is not None:
        vec[secondary_index] = 0.2
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


def test_sqlite_url_is_rejected() -> None:
    """Settings must reject SQLite URLs and allow only PostgreSQL."""
    with pytest.raises(ValidationError):
        Settings(database_url="sqlite:///./local.db")


def test_conversation_and_ordered_messages_persistence(db_session) -> None:
    """Messages saved to a conversation are returned in sequence_number order."""
    conv = Conversation(
        user_id="learner_1",
        title="Ordered History Test",
        memory_strategy="buffer",
    )
    db_session.add(conv)
    db_session.flush()

    db_session.add_all(
        [
            Message(
                conversation_id=conv.id,
                role="assistant",
                content="Hello! How can I help?",
                sequence_number=2,
            ),
            Message(
                conversation_id=conv.id,
                role="user",
                content="Hi Gemini!",
                sequence_number=1,
            ),
        ]
    )
    db_session.commit()
    db_session.refresh(conv)

    assert [m.sequence_number for m in conv.messages] == [1, 2]
    assert [m.role for m in conv.messages] == ["user", "assistant"]


def test_pgvector_cosine_similarity_ranking(db_session) -> None:
    """pgvector cosine_distance ranks the closest embedding vector first."""
    conv = Conversation(
        user_id="learner_1",
        title="PGVector Similarity Test",
        memory_strategy="semantic",
    )
    db_session.add(conv)
    db_session.flush()

    python_fact = SemanticMemory(
        user_id="learner_1",
        conversation_id=conv.id,
        scope="user",
        fact_text="User prefers Python for backend services.",
        category="preference",
        embedding=make_unit_vector(0, 1),
    )
    cooking_fact = SemanticMemory(
        user_id="learner_1",
        conversation_id=conv.id,
        scope="user",
        fact_text="User enjoys baking sourdough bread.",
        category="hobby",
        embedding=make_unit_vector(50),
    )
    db_session.add_all([python_fact, cooking_fact])
    db_session.commit()

    query_vector = make_unit_vector(0)
    distance = SemanticMemory.embedding.cosine_distance(query_vector)
    stmt = (
        select(SemanticMemory, distance.label("distance"))
        .where(SemanticMemory.user_id == "learner_1", SemanticMemory.is_active.is_(True))
        .order_by(distance)
        .limit(2)
    )
    results = db_session.execute(stmt).all()

    assert len(results) == 2
    top_memory, top_distance = results[0]
    second_memory, second_distance = results[1]
    assert top_memory.fact_text == "User prefers Python for backend services."
    assert top_distance < second_distance
    assert second_memory.fact_text == "User enjoys baking sourdough bread."
