"""Tests for Phase 7 persistent cross-conversation Long-Term Memory and CRUD endpoints."""

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import get_embeddings_dependency, get_llm_dependency
from app.database import get_db
from app.main import app
from app.models import EMBEDDING_DIMENSIONS


class LongTermFakeEmbeddings:
    """Deterministic 768-d embeddings grouping programming language and editor topics."""

    def __init__(self) -> None:
        self.query_calls: list[str] = []

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * EMBEDDING_DIMENSIONS
        if any(
            k in lowered
            for k in ("python", "rust", "programming", "language", "prefer", "code")
        ):
            vec[0] = 1.0
        elif any(k in lowered for k in ("vim", "neovim", "editor", "ide")):
            vec[1] = 1.0
        else:
            vec[15] = 1.0
        return vec

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


class LongTermAwareFakeGemini:
    """Fake LLM handling chat replies and JSON long-term user fact extraction."""

    def __init__(self) -> None:
        self.chat_calls: list[list] = []
        self.extraction_calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        system_text = str(messages[0].content)
        if "long-term user profile distiller" in system_text:
            self.extraction_calls.append(messages)
            turn_text = str(messages[1].content).lower()
            if "switched" in turn_text and "rust" in turn_text:
                payload = [
                    {
                        "fact_text": "User prefers Rust as their preferred programming language.",
                        "category": "preference",
                        "importance": 0.95,
                        "supersedes": "User prefers Python as their preferred programming language.",
                    }
                ]
                return AIMessage(content=json.dumps(payload))
            if "preferred programming language is python" in turn_text:
                payload = [
                    {
                        "fact_text": "User prefers Python as their preferred programming language.",
                        "category": "preference",
                        "importance": 0.9,
                        "supersedes": None,
                    }
                ]
                return AIMessage(content=json.dumps(payload))
            return AIMessage(content="[]")

        self.chat_calls.append(messages)
        return AIMessage(
            content=f"Reply #{len(self.chat_calls)}",
            usage_metadata={"input_tokens": 25, "output_tokens": 8, "total_tokens": 33},
        )


def test_cross_conversation_long_term_recall_and_conflict_update(db_session) -> None:
    """Facts learned in Conversation 1 are recalled in Conversation 2 and updated safely."""
    fake_llm = LongTermAwareFakeGemini()
    fake_emb = LongTermFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        uid = "ltm_alice"

        conv1 = client.post(
            "/api/conversations",
            json={"user_id": uid, "memory_strategy": "buffer", "long_term_enabled": True},
        ).json()["id"]

        t1 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv1,
                "user_id": uid,
                "message": "My preferred programming language is Python.",
            },
        ).json()
        assert t1["long_term_enabled"] is True
        assert t1["memory_debug"]["extracted_long_term_count"] == 1

        # Start a brand new Conversation 2 and ask without mentioning Python.
        conv2 = client.post(
            "/api/conversations",
            json={"user_id": uid, "memory_strategy": "window", "long_term_enabled": True},
        ).json()["id"]

        t2 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv2,
                "user_id": uid,
                "message": "Which programming language do I prefer?",
            },
        ).json()
        retrieved = t2["memory_debug"]["retrieved_long_term"]
        assert len(retrieved) == 1
        assert "Python" in retrieved[0]["fact_text"]
        assert retrieved[0]["scope"] == "user"
        assert "Long-Term User Memories (Across Sessions):" in fake_llm.chat_calls[1][0].content

        # Update preference in Conversation 2 -> supersedes Python with Rust.
        t3 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv2,
                "user_id": uid,
                "message": "Actually I switched my preferred language from Python to Rust.",
            },
        ).json()
        assert t3["memory_debug"]["extracted_long_term_count"] == 1

        # Conversation 3 recalls only active Rust preference.
        t4 = client.post(
            "/api/chat",
            json={
                "user_id": uid,
                "memory_strategy": "buffer",
                "long_term_enabled": True,
                "message": "What coding language should you use in examples for me?",
            },
        ).json()
        retrieved_3 = t4["memory_debug"]["retrieved_long_term"]
        assert len(retrieved_3) == 1
        assert "Rust" in retrieved_3[0]["fact_text"]

        all_ltm = client.get(
            "/api/memory/long-term", params={"user_id": uid, "include_inactive": True}
        ).json()
        active_facts = [m["fact_text"] for m in all_ltm if m["is_active"]]
        inactive_facts = [m["fact_text"] for m in all_ltm if not m["is_active"]]
        assert len(active_facts) == 1 and "Rust" in active_facts[0]
        assert len(inactive_facts) == 1 and "Python" in inactive_facts[0]
    finally:
        app.dependency_overrides.clear()


def test_long_term_memory_user_isolation_toggle_and_thread_deletion(db_session) -> None:
    """User isolation prevents cross-user leaks and deleting thread keeps user memories."""
    fake_llm = LongTermAwareFakeGemini()
    fake_emb = LongTermFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)

        conv_alice = client.post(
            "/api/conversations",
            json={"user_id": "user_a", "memory_strategy": "buffer", "long_term_enabled": True},
        ).json()["id"]

        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_alice,
                "user_id": "user_a",
                "message": "My preferred programming language is Python.",
            },
        )

        # User B sees zero long-term memories and gets zero cross-user injection.
        assert client.get("/api/memory/long-term", params={"user_id": "user_b"}).json() == []
        bob_chat = client.post(
            "/api/chat",
            json={
                "user_id": "user_b",
                "memory_strategy": "buffer",
                "long_term_enabled": True,
                "message": "Which programming language do I prefer?",
            },
        ).json()
        assert bob_chat["memory_debug"]["retrieved_long_term"] == []

        # User A with long_term_enabled=False does not inject long-term memories.
        alice_off = client.post(
            "/api/chat",
            json={
                "user_id": "user_a",
                "memory_strategy": "buffer",
                "long_term_enabled": False,
                "message": "Which programming language do I prefer?",
            },
        ).json()
        assert alice_off["long_term_enabled"] is False
        assert alice_off["memory_debug"]["retrieved_long_term"] == []
        assert "Long-Term User Memories" not in fake_llm.chat_calls[-1][0].content

        # Deleting source conversation preserves user_a long-term memory (conversation_id becomes null).
        assert (
            client.delete(
                f"/api/conversations/{conv_alice}", params={"user_id": "user_a"}
            ).status_code
            == 204
        )
        surviving = client.get("/api/memory/long-term", params={"user_id": "user_a"}).json()
        assert len(surviving) == 1
        assert surviving[0]["conversation_id"] is None
        assert "Python" in surviving[0]["fact_text"]
    finally:
        app.dependency_overrides.clear()


def test_long_term_memory_crud_and_clear_conversation_memory(db_session) -> None:
    """Manual CRUD endpoints update/re-embed user memories and clearing thread preserves them."""
    fake_emb = LongTermFakeEmbeddings()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embeddings_dependency] = lambda: fake_emb
    try:
        client = TestClient(app)
        uid = "crud_user"

        created = client.post(
            "/api/memory/long-term",
            json={
                "user_id": uid,
                "fact_text": "Uses Neovim as primary code editor.",
                "category": "tool",
                "importance": 0.85,
                "metadata": {"source": "profile_form"},
            },
        )
        assert created.status_code == 201
        mem = created.json()
        mem_id = mem["id"]
        assert mem["scope"] == "user"
        assert mem["metadata"]["source"] == "profile_form"

        # Other user cannot update or delete crud_user's memory.
        assert (
            client.patch(
                f"/api/memory/long-term/{mem_id}",
                params={"user_id": "intruder"},
                json={"fact_text": "Hacked"},
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/memory/long-term/{mem_id}",
                params={"user_id": "intruder"},
            ).status_code
            == 404
        )

        # Owner can update fact_text and metadata.
        updated = client.patch(
            f"/api/memory/long-term/{mem_id}",
            params={"user_id": uid},
            json={
                "fact_text": "Uses Vim keybindings in Neovim.",
                "metadata": {"source": "manual_edit"},
            },
        )
        assert updated.status_code == 200
        assert updated.json()["fact_text"] == "Uses Vim keybindings in Neovim."
        assert updated.json()["metadata"]["source"] == "manual_edit"

        # Clear conversation-scoped memory leaves user-scoped long-term memories untouched.
        conv_id = client.post(
            "/api/conversations", json={"user_id": uid, "long_term_enabled": True}
        ).json()["id"]
        cleared = client.delete(f"/api/memory/{conv_id}", params={"user_id": uid})
        assert cleared.status_code == 200
        assert len(client.get("/api/memory/long-term", params={"user_id": uid}).json()) == 1

        # Delete single and clear all for uid.
        assert (
            client.delete(
                f"/api/memory/long-term/{mem_id}", params={"user_id": uid}
            ).status_code
            == 204
        )
        assert client.get("/api/memory/long-term", params={"user_id": uid}).json() == []

        client.post(
            "/api/memory/long-term",
            json={"user_id": uid, "fact_text": "Prefers concise Python answers."},
        )
        bulk = client.delete("/api/memory/long-term", params={"user_id": uid})
        assert bulk.status_code == 200
        assert bulk.json()["deleted_count"] == 1
    finally:
        app.dependency_overrides.clear()
