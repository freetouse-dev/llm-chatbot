"""Tests demonstrating Buffer Memory (full history) vs. Window Memory (latest N)."""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.api import get_llm_dependency
from app.database import get_db
from app.main import app
from app.memory import select_context_messages


class RecordingFakeGemini:
    """Fake chat model that records the exact prompt messages sent on each turn."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self.replies) - 1)
        return AIMessage(
            content=self.replies[idx],
            usage_metadata={"input_tokens": len(messages) * 10, "output_tokens": 5, "total_tokens": len(messages) * 10 + 5},
        )


def test_select_context_messages_keeps_latest_user_turn_for_window_1() -> None:
    """Window size 1 always preserves at least the current user message."""
    history = [
        HumanMessage("Turn 1"),
        AIMessage("Reply 1"),
        HumanMessage("Turn 2"),
    ]
    selected, dropped = select_context_messages(history, strategy="window", window_size=1)
    assert [m.content for m in selected] == ["Turn 2"]
    assert dropped == 2


def test_buffer_memory_grows_context_every_turn(db_session) -> None:
    """Buffer memory supplies the complete conversation history on each turn."""
    fake_llm = RecordingFakeGemini(["R1", "R2", "R3"])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"memory_strategy": "buffer"}
        ).json()["id"]

        r1 = client.post("/api/chat", json={"conversation_id": conv_id, "message": "M1"}).json()
        r2 = client.post("/api/chat", json={"conversation_id": conv_id, "message": "M2"}).json()
        r3 = client.post("/api/chat", json={"conversation_id": conv_id, "message": "M3"}).json()

        assert r1["memory_debug"]["messages_sent_to_llm"] == 2
        assert r2["memory_debug"]["messages_sent_to_llm"] == 4
        assert r3["memory_debug"]["messages_sent_to_llm"] == 6
        assert r3["memory_debug"]["dropped_messages"] == 0
    finally:
        app.dependency_overrides.clear()


def test_window_memory_excludes_older_messages_but_keeps_db_history(db_session) -> None:
    """Window memory drops older turns from the LLM prompt without deleting DB rows."""
    fake_llm = RecordingFakeGemini(["Hello Kishore!", "Great database!", "I do not see your name."])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "window", "window_size": 3},
        ).json()["id"]

        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "My name is Kishore."},
        )
        client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "I use PostgreSQL."},
        )
        turn3 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "What is my name?"},
        )

        assert turn3.status_code == 200
        debug = turn3.json()["memory_debug"]
        assert debug["strategy"] == "window"
        assert debug["window_size"] == 3
        assert debug["total_history_messages"] == 5
        assert debug["dropped_messages"] == 2
        # SystemMessage + [Human("I use PostgreSQL."), AI("Great database!"), Human("What is my name?")]
        assert debug["messages_sent_to_llm"] == 4
        sent_contents = [m.content for m in fake_llm.calls[2]]
        assert "My name is Kishore." not in sent_contents
        assert "I use PostgreSQL." in sent_contents

        # Full 6-message transcript remains intact in PostgreSQL.
        detail = client.get(f"/api/conversations/{conv_id}").json()
        assert len(detail["messages"]) == 6
    finally:
        app.dependency_overrides.clear()


def test_switching_window_back_to_buffer_restores_full_history(db_session) -> None:
    """Updating a conversation from window to buffer restores earlier turns from checkpoints."""
    fake_llm = RecordingFakeGemini(["Hello!", "Noted.", "Your name is Kishore."])
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "window", "window_size": 2},
        ).json()["id"]

        client.post("/api/chat", json={"conversation_id": conv_id, "message": "My name is Kishore."})
        client.post("/api/chat", json={"conversation_id": conv_id, "message": "Second topic."})

        patched = client.patch(
            f"/api/conversations/{conv_id}",
            json={"memory_strategy": "buffer"},
        )
        assert patched.status_code == 200
        assert patched.json()["memory_strategy"] == "buffer"

        turn3 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "What is my name?"},
        )
        debug = turn3.json()["memory_debug"]
        assert debug["dropped_messages"] == 0
        assert debug["messages_sent_to_llm"] == 6
        assert any(m.content == "My name is Kishore." for m in fake_llm.calls[2])
    finally:
        app.dependency_overrides.clear()
