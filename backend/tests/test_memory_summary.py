"""Tests for Summary Memory and Summary Buffer Memory backed by PostgreSQL."""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, SystemMessage

from app.api import get_llm_dependency
from app.database import get_db
from app.main import app


class SummaryAwareFakeGemini:
    """Fake LLM that distinguishes summarization calls from normal chat turns."""

    def __init__(self) -> None:
        self.summary_calls: list[list] = []
        self.chat_calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        system_content = str(messages[0].content)
        if "precise conversation summarizer" in system_content:
            self.summary_calls.append(messages)
            return AIMessage(content=f"Summary #{len(self.summary_calls)}: User is Kishore using FastAPI.")

        self.chat_calls.append(messages)
        return AIMessage(
            content=f"Chat reply #{len(self.chat_calls)}",
            usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
        )


def test_summary_memory_compresses_older_turns_and_persists_summary(db_session) -> None:
    """Summary mode summarizes prior turns into PostgreSQL and omits raw older messages."""
    fake_llm = SummaryAwareFakeGemini()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"memory_strategy": "summary"}
        ).json()["id"]

        # Turn 1: no prior messages exist, so no summarization call should occur.
        t1 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "My name is Kishore."}
        ).json()
        assert t1["memory_debug"]["summary_updated"] is False
        assert len(fake_llm.summary_calls) == 0

        # Turn 2: Turn 1 is summarized; only [System+Summary, Human2] is sent to chat model.
        t2 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "What is my name?"}
        ).json()
        assert t2["memory_debug"]["summary_updated"] is True
        assert t2["memory_debug"]["messages_sent_to_llm"] == 2
        assert t2["memory_debug"]["dropped_messages"] == 2
        assert "Summary #1" in t2["memory_debug"]["summary_text"]
        assert "Summary #1" in fake_llm.chat_calls[1][0].content

        # Turn 3: Turn 2 is incrementally folded into the existing summary.
        t3 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "I also use PostgreSQL."}
        ).json()
        assert t3["memory_debug"]["summary_updated"] is True
        assert len(fake_llm.summary_calls) == 2

        summary_res = client.get(f"/api/memory/{conv_id}/summary")
        assert summary_res.status_code == 200
        assert summary_res.json()["message_count_summarized"] == 4
        assert summary_res.json()["summarized_up_to_seq"] == 4
    finally:
        app.dependency_overrides.clear()


def test_summary_buffer_combines_summary_with_recent_verbatim_window(db_session) -> None:
    """Summary Buffer skips summarizing until messages exceed window_size, then combines both."""
    fake_llm = SummaryAwareFakeGemini()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "summary_buffer", "window_size": 3},
        ).json()["id"]

        # Turns 1 & 2 stay within window_size=3 -> zero summarization calls.
        r1 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "My name is Kishore."}
        ).json()
        r2 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "I build FastAPI apps."}
        ).json()
        assert r1["memory_debug"]["summary_updated"] is False
        assert r2["memory_debug"]["summary_updated"] is False
        assert len(fake_llm.summary_calls) == 0

        # Turn 3 exceeds window_size=3: Turn 1 (2 msgs) is summarized, Turn 2 + Turn 3 stay raw.
        r3 = client.post(
            "/api/chat", json={"conversation_id": conv_id, "message": "What do you know about me?"}
        ).json()
        assert r3["memory_debug"]["summary_updated"] is True
        assert r3["memory_debug"]["messages_sent_to_llm"] == 4  # System+Summary + H2 + A2 + H3
        assert r3["memory_debug"]["dropped_messages"] == 2
        assert len(fake_llm.summary_calls) == 1

        turn3_prompt = fake_llm.chat_calls[2]
        assert isinstance(turn3_prompt[0], SystemMessage)
        assert "Summary #1" in turn3_prompt[0].content
        assert turn3_prompt[1].content == "I build FastAPI apps."
        assert turn3_prompt[3].content == "What do you know about me?"

        # Raw transcript remains untouched in PostgreSQL (all 6 messages).
        detail = client.get(f"/api/conversations/{conv_id}").json()
        assert len(detail["messages"]) == 6
    finally:
        app.dependency_overrides.clear()


def test_get_summary_defaults_empty_and_enforces_user_isolation(db_session) -> None:
    """GET /api/memory/{id}/summary returns empty defaults before compression and blocks other users."""
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"user_id": "alice", "memory_strategy": "summary"}
        ).json()["id"]

        ok = client.get(f"/api/memory/{conv_id}/summary", params={"user_id": "alice"})
        assert ok.status_code == 200
        assert ok.json()["summary_text"] == ""
        assert ok.json()["message_count_summarized"] == 0

        forbidden = client.get(f"/api/memory/{conv_id}/summary", params={"user_id": "bob"})
        assert forbidden.status_code == 404
    finally:
        app.dependency_overrides.clear()
