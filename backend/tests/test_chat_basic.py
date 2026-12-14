"""Tests for the Phase 4 stateless POST /api/chat endpoint and LLM helpers."""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.api import get_llm_dependency
from app.core import settings
from app.main import app
from app.services import DEFAULT_SYSTEM_PROMPT, extract_text_content


class FakeGeminiModel:
    """Simple fake chat model that records messages passed to invoke()."""

    def __init__(self, response: AIMessage | None = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.invoked_messages: list = []

    def invoke(self, messages: list) -> AIMessage:
        self.invoked_messages = messages
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def test_post_chat_returns_reply_and_usage() -> None:
    """POST /api/chat sends [SystemMessage, HumanMessage] and returns reply + usage."""
    fake_llm = FakeGeminiModel(
        AIMessage(
            content="Hi! I am Gemini.",
            usage_metadata={"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
        )
    )
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "Hello Gemini!"})

        assert response.status_code == 200
        data = response.json()
        assert data["reply"] == "Hi! I am Gemini."
        assert data["memory_strategy"] == "none"
        assert data["usage"] == {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}
        assert len(fake_llm.invoked_messages) == 2
        assert isinstance(fake_llm.invoked_messages[0], SystemMessage)
        assert fake_llm.invoked_messages[0].content == DEFAULT_SYSTEM_PROMPT
        assert isinstance(fake_llm.invoked_messages[1], HumanMessage)
        assert fake_llm.invoked_messages[1].content == "Hello Gemini!"
    finally:
        app.dependency_overrides.clear()


def test_post_chat_uses_custom_system_prompt() -> None:
    """POST /api/chat forwards a caller-provided system_prompt when given."""
    fake_llm = FakeGeminiModel(AIMessage(content="Aye aye!"))
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        response = client.post(
            "/api/chat",
            json={"message": "Hello", "system_prompt": "Respond like a pirate."},
        )

        assert response.status_code == 200
        assert fake_llm.invoked_messages[0].content == "Respond like a pirate."
    finally:
        app.dependency_overrides.clear()


def test_post_chat_rejects_empty_message() -> None:
    """POST /api/chat returns 422 when message is empty."""
    fake_llm = FakeGeminiModel(AIMessage(content="unused"))
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": ""})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_post_chat_returns_503_when_api_key_missing(monkeypatch) -> None:
    """POST /api/chat returns 503 if GEMINI_API_KEY is not configured."""
    monkeypatch.setattr(settings, "gemini_api_key", "")
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_post_chat_returns_502_when_gemini_fails() -> None:
    """POST /api/chat returns 502 if the upstream Gemini call raises an error."""
    fake_llm = FakeGeminiModel(error=RuntimeError("upstream timeout"))
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        response = client.post("/api/chat", json={"message": "Hello"})

        assert response.status_code == 502
        assert "upstream timeout" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_extract_text_content_handles_string_and_blocks() -> None:
    """extract_text_content normalizes both plain strings and structured block lists."""
    assert extract_text_content("Plain reply") == "Plain reply"
    blocks = [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]
    assert extract_text_content(blocks) == "Part 1\nPart 2"
