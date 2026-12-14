"""Integration tests for Phase 5 conversation history and LangGraph PostgresSaver memory."""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.api import get_llm_dependency
from app.database import get_db
from app.main import app
from app.memory import checkpointer as checkpointer_module
from app.memory import get_conninfo_from_session, postgres_checkpointer


class RecordingFakeGemini:
    """Fake chat model that records the exact message list sent on every turn."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = replies or ["Noted.", "Your name is Kishore."]
        self.calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self.replies) - 1)
        return AIMessage(
            content=self.replies[idx],
            usage_metadata={"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
        )


def test_conversation_crud_lifecycle(db_session) -> None:
    """Create, list, fetch, and delete a conversation via /api/conversations."""
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)

        created = client.post("/api/conversations", json={"title": "Python Memory Study"})
        assert created.status_code == 201
        conv = created.json()
        assert conv["title"] == "Python Memory Study"
        assert conv["memory_strategy"] == "buffer"

        listed = client.get("/api/conversations")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        detail = client.get(f"/api/conversations/{conv['id']}")
        assert detail.status_code == 200
        assert detail.json()["messages"] == []

        deleted = client.delete(f"/api/conversations/{conv['id']}")
        assert deleted.status_code == 204

        missing = client.get(f"/api/conversations/{conv['id']}")
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_short_term_memory_persists_across_turns(db_session) -> None:
    """Turn 2 receives Turn 1 history from LangGraph PostgresSaver and DB stores all 4 msgs."""
    fake_llm = RecordingFakeGemini(replies=["Nice to meet you, Kishore!", "Your name is Kishore."])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)

        conv_id = client.post("/api/conversations", json={}).json()["id"]

        turn1 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "My name is Kishore."},
        )
        assert turn1.status_code == 200
        assert turn1.json()["conversation_id"] == conv_id
        assert turn1.json()["message_count"] == 2
        assert turn1.json()["memory_strategy"] == "buffer"

        turn2 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "What is my name?"},
        )
        assert turn2.status_code == 200
        assert turn2.json()["reply"] == "Your name is Kishore."
        assert turn2.json()["message_count"] == 4

        # Verify the exact context supplied to Gemini on turn 2:
        turn2_messages = fake_llm.calls[1]
        assert isinstance(turn2_messages[0], SystemMessage)
        assert isinstance(turn2_messages[1], HumanMessage)
        assert turn2_messages[1].content == "My name is Kishore."
        assert isinstance(turn2_messages[2], AIMessage)
        assert turn2_messages[2].content == "Nice to meet you, Kishore!"
        assert isinstance(turn2_messages[3], HumanMessage)
        assert turn2_messages[3].content == "What is my name?"

        # Verify persisted UI history ordering & auto-title update.
        detail = client.get(f"/api/conversations/{conv_id}").json()
        assert detail["title"] == "My name is Kishore."
        assert [m["sequence_number"] for m in detail["messages"]] == [1, 2, 3, 4]
        assert [m["role"] for m in detail["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
    finally:
        app.dependency_overrides.clear()


def test_conversation_and_user_isolation(db_session) -> None:
    """Messages in Conversation A never leak to Conversation B or another user_id."""
    fake_llm = RecordingFakeGemini(replies=["Saved Python.", "No context yet."])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)

        conv_a = client.post("/api/conversations", json={"user_id": "alice"}).json()["id"]
        conv_b = client.post("/api/conversations", json={"user_id": "alice"}).json()["id"]

        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_a,
                "user_id": "alice",
                "message": "I prefer Python.",
            },
        )
        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_b,
                "user_id": "alice",
                "message": "What do I prefer?",
            },
        )

        # Conversation B must see only SystemMessage + its own HumanMessage.
        conv_b_prompt = fake_llm.calls[1]
        assert len(conv_b_prompt) == 2
        assert conv_b_prompt[1].content == "What do I prefer?"

        # Different user_id ("bob") cannot read or post to Alice's conversation.
        assert (
            client.get(f"/api/conversations/{conv_a}", params={"user_id": "bob"}).status_code
            == 404
        )
        assert (
            client.post(
                "/api/chat",
                json={
                    "conversation_id": conv_a,
                    "user_id": "bob",
                    "message": "Leak?",
                },
            ).status_code
            == 404
        )
    finally:
        app.dependency_overrides.clear()


def test_history_survives_restart_and_delete_cleans_checkpoints(db_session) -> None:
    """Checkpoints persist across process restarts and are deleted with the conversation."""
    fake_llm = RecordingFakeGemini(replies=["Stored.", "Still remembered!"])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post("/api/conversations", json={}).json()["id"]

        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Remember PostgreSQL."},
        )

        # Simulate backend restart by clearing in-memory checkpointer setup cache.
        checkpointer_module._initialized_conninfos.clear()

        res = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Do you remember?"},
        )
        assert res.status_code == 200
        assert len(fake_llm.calls[1]) == 4  # System + 3 messages from PostgreSQL checkpoint

        conninfo = get_conninfo_from_session(db_session)
        with postgres_checkpointer(conninfo) as cp:
            assert cp.get_tuple({"configurable": {"thread_id": conv_id}}) is not None

        assert client.delete(f"/api/conversations/{conv_id}").status_code == 204

        with postgres_checkpointer(conninfo) as cp:
            assert cp.get_tuple({"configurable": {"thread_id": conv_id}}) is None
    finally:
        app.dependency_overrides.clear()
