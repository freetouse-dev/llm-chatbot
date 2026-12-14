"""Tests for Semantic Memory extraction, pgvector similarity search, and conflict updates."""

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import get_embeddings_dependency, get_llm_dependency
from app.database import get_db
from app.main import app
from app.models import EMBEDDING_DIMENSIONS


class TopicFakeEmbeddings:
    """Deterministic 768-d embeddings mapping topic concepts onto orthogonal axes."""

    def __init__(self) -> None:
        self.query_calls: list[str] = []
        self.document_calls: list[list[str]] = []

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * EMBEDDING_DIMENSIONS
        if any(k in lowered for k in ("postgres", "mysql", "database", "data storage", "stack")):
            vec[0] = 1.0
        if any(k in lowered for k in ("dark mode", "theme", "ui")):
            vec[1] = 1.0
        if any(k in lowered for k in ("hobby", "bread", "baking")):
            vec[2] = 1.0
        if sum(vec) == 0.0:
            vec[10] = 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return [self._encode(t) for t in texts]


class SemanticAwareFakeGemini:
    """Fake LLM handling chat turns and JSON semantic fact distillation."""

    def __init__(self) -> None:
        self.chat_calls: list[list] = []
        self.extraction_calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        system_text = str(messages[0].content)
        if "semantic memory distiller" in system_text:
            self.extraction_calls.append(messages)
            turn_text = str(messages[1].content)
            if "switched and prefer PostgreSQL" in turn_text:
                payload = [
                    {
                        "fact_text": "User prefers PostgreSQL.",
                        "category": "preference",
                        "importance": 0.9,
                        "supersedes": "User prefers MySQL.",
                    }
                ]
            elif "MySQL" in turn_text:
                payload = [
                    {
                        "fact_text": "User prefers MySQL.",
                        "category": "preference",
                        "importance": 0.8,
                        "supersedes": None,
                    }
                ]
            elif "dark mode and PostgreSQL" in turn_text:
                payload = [
                    {
                        "fact_text": "User prefers dark mode.",
                        "category": "preference",
                        "importance": 0.8,
                        "supersedes": None,
                    },
                    {
                        "fact_text": "User prefers PostgreSQL.",
                        "category": "preference",
                        "importance": 0.9,
                        "supersedes": None,
                    },
                ]
            else:
                payload = []
            return AIMessage(content=json.dumps(payload))

        self.chat_calls.append(messages)
        return AIMessage(
            content=f"Reply #{len(self.chat_calls)}",
            usage_metadata={"input_tokens": 30, "output_tokens": 8, "total_tokens": 38},
        )


def test_trivial_turn_and_empty_db_skip_unnecessary_calls(db_session) -> None:
    """Short greetings skip extraction and empty semantic DB skips embed_query."""
    fake_llm = SemanticAwareFakeGemini()
    fake_emb = TopicFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"memory_strategy": "semantic"}
        ).json()["id"]

        res = client.post("/api/chat", json={"conversation_id": conv_id, "message": "ok"})
        assert res.status_code == 200
        assert res.json()["memory_debug"]["extracted_semantic_count"] == 0
        assert len(fake_llm.extraction_calls) == 0
        assert len(fake_emb.query_calls) == 0
        assert len(fake_emb.document_calls) == 0
    finally:
        app.dependency_overrides.clear()


def test_semantic_memory_retrieves_facts_with_different_wording(db_session) -> None:
    """pgvector similarity search retrieves facts even when query wording differs."""
    fake_llm = SemanticAwareFakeGemini()
    fake_emb = TopicFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "semantic", "window_size": 2},
        ).json()["id"]

        t1 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "I like dark mode and PostgreSQL for backend apps.",
            },
        ).json()
        assert t1["memory_debug"]["extracted_semantic_count"] == 2

        # Push Turn 1 outside window_size=2 with an unrelated turn.
        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Tell me a bread baking tip."},
        )

        # Query uses "data storage" / "stack" instead of "PostgreSQL".
        t3 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "Which data storage fits my stack?",
            },
        ).json()
        retrieved = t3["memory_debug"]["retrieved_semantic"]
        assert len(retrieved) == 1
        assert retrieved[0]["fact_text"] == "User prefers PostgreSQL."
        assert retrieved[0]["similarity"] >= 0.99
        assert "Relevant Semantic Facts:" in fake_llm.chat_calls[2][0].content
        assert "User prefers PostgreSQL." in fake_llm.chat_calls[2][0].content
    finally:
        app.dependency_overrides.clear()


def test_semantic_memory_supersedes_conflicting_fact(db_session) -> None:
    """Updating a preference deactivates the old fact so stale facts are not retrieved."""
    fake_llm = SemanticAwareFakeGemini()
    fake_emb = TopicFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "semantic", "window_size": 2},
        ).json()["id"]

        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "My favorite database is MySQL."},
        )
        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "Actually I switched and prefer PostgreSQL now.",
            },
        )

        t3 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Which data storage fits my stack?"},
        ).json()
        retrieved_texts = [m["fact_text"] for m in t3["memory_debug"]["retrieved_semantic"]]
        assert retrieved_texts == ["User prefers PostgreSQL."]

        all_facts = client.get(f"/api/memory/{conv_id}/semantic").json()
        by_text = {m["fact_text"]: m for m in all_facts}
        assert by_text["User prefers PostgreSQL."]["is_active"] is True
        assert by_text["User prefers MySQL."]["is_active"] is False
        assert (
            by_text["User prefers MySQL."]["superseded_by_id"]
            == by_text["User prefers PostgreSQL."]["id"]
        )
    finally:
        app.dependency_overrides.clear()
