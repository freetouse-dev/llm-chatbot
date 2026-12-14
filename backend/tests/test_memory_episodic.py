"""Tests for Episodic Memory event capture, PostgreSQL persistence, and retrieval."""

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import get_embeddings_dependency, get_llm_dependency
from app.database import get_db
from app.main import app
from app.models import EMBEDDING_DIMENSIONS


class EpisodeTopicFakeEmbeddings:
    """Deterministic 768-d embeddings grouping database/migration troubleshooting turns."""

    def __init__(self) -> None:
        self.query_calls: list[str] = []

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * EMBEDDING_DIMENSIONS
        if any(k in lowered for k in ("pgvector", "extension", "migration", "database", "vector")):
            vec[0] = 1.0
        elif any(k in lowered for k in ("css", "theme", "color", "font")):
            vec[1] = 1.0
        else:
            vec[10] = 1.0
        return vec

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


class EpisodeAwareFakeGemini:
    """Fake LLM handling chat turns and JSON episodic event extraction."""

    def __init__(self) -> None:
        self.chat_calls: list[list] = []
        self.extraction_calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        system_text = str(messages[0].content)
        if "episodic memory recorder" in system_text:
            self.extraction_calls.append(messages)
            turn_text = str(messages[1].content)
            if "pgvector error" in turn_text:
                payload = {
                    "title": "Resolved pgvector extension error",
                    "event_summary": "Alembic migration failed because vector extension was missing.",
                    "outcome": "Fixed by adding CREATE EXTENSION vector in the initial migration.",
                    "event_type": "bugfix",
                    "tags": ["postgresql", "pgvector", "alembic"],
                }
                return AIMessage(content=json.dumps(payload))
            return AIMessage(content="null")

        self.chat_calls.append(messages)
        return AIMessage(
            content=f"Reply #{len(self.chat_calls)}",
            usage_metadata={"input_tokens": 28, "output_tokens": 9, "total_tokens": 37},
        )


def test_trivial_and_routine_turns_store_no_episodes(db_session) -> None:
    """Greetings skip extraction and null episodes skip embedding/storage."""
    fake_llm = EpisodeAwareFakeGemini()
    fake_emb = EpisodeTopicFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"memory_strategy": "episodic"}
        ).json()["id"]

        r1 = client.post("/api/chat", json={"conversation_id": conv_id, "message": "hi"}).json()
        assert r1["memory_debug"]["extracted_episode_count"] == 0
        assert len(fake_llm.extraction_calls) == 0

        r2 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "What is the weather like in general?"},
        ).json()
        assert r2["memory_debug"]["extracted_episode_count"] == 0
        assert len(fake_llm.extraction_calls) == 1
        assert len(fake_emb.query_calls) == 0
        assert client.get(f"/api/memory/{conv_id}/episodes").json() == []
    finally:
        app.dependency_overrides.clear()


def test_episodic_memory_stores_event_and_recalls_experience(db_session) -> None:
    """Meaningful events are stored with timestamps and retrieved for related questions."""
    fake_llm = EpisodeAwareFakeGemini()
    fake_emb = EpisodeTopicFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "episodic", "window_size": 2},
        ).json()["id"]

        t1 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "We fixed the pgvector error by adding CREATE EXTENSION vector to Alembic.",
            },
        ).json()
        assert t1["memory_debug"]["extracted_episode_count"] == 1

        # Push Turn 1 outside window_size=2 with an unrelated turn.
        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Which CSS font should we pick?"},
        )

        # Ask about the earlier troubleshooting experience.
        t3 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "How did we solve that database migration issue earlier?",
            },
        ).json()
        retrieved = t3["memory_debug"]["retrieved_episodes"]
        assert len(retrieved) == 1
        assert retrieved[0]["title"] == "Resolved pgvector extension error"
        assert "CREATE EXTENSION vector" in retrieved[0]["outcome"]
        assert retrieved[0]["similarity"] >= 0.99
        assert "Relevant Past Episodes:" in fake_llm.chat_calls[2][0].content

        episodes = client.get(f"/api/memory/{conv_id}/episodes").json()
        assert len(episodes) == 1
        assert episodes[0]["metadata"]["event_type"] == "bugfix"
        assert "pgvector" in episodes[0]["metadata"]["tags"]
    finally:
        app.dependency_overrides.clear()


def test_get_episodes_enforces_user_isolation(db_session) -> None:
    """GET /api/memory/{id}/episodes restricts access to the owning user_id."""
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"user_id": "alice", "memory_strategy": "episodic"}
        ).json()["id"]

        assert (
            client.get(f"/api/memory/{conv_id}/episodes", params={"user_id": "alice"}).status_code
            == 200
        )
        assert (
            client.get(f"/api/memory/{conv_id}/episodes", params={"user_id": "bob"}).status_code
            == 404
        )
    finally:
        app.dependency_overrides.clear()
