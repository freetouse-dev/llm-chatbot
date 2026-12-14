"""Tests for Entity Memory extraction, PostgreSQL upsert, update, and recall."""

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api import get_llm_dependency
from app.database import get_db
from app.main import app
from app.memory import parse_extracted_entities


class EntityAwareFakeGemini:
    """Fake LLM that handles both chat turns and JSON entity extraction calls."""

    def __init__(self) -> None:
        self.chat_calls: list[list] = []
        self.extraction_calls: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        system_text = str(messages[0].content)
        if "entity memory extractor" in system_text:
            self.extraction_calls.append(messages)
            turn_text = str(messages[1].content)
            if "Project Nova" in turn_text:
                payload = [
                    {
                        "entity_name": "Alice",
                        "entity_type": "person",
                        "facts": ["Leads Project Nova"],
                        "description": "Backend engineer now leading Project Nova.",
                    }
                ]
            elif "Alice" in turn_text:
                payload = [
                    {
                        "entity_name": "Alice",
                        "entity_type": "person",
                        "facts": ["Backend engineer", "Leads Project Orion"],
                        "description": "Backend engineer leading Project Orion.",
                    },
                    {
                        "entity_name": "Project Orion",
                        "entity_type": "project",
                        "facts": ["Led by Alice"],
                        "description": "Software project led by Alice.",
                    },
                ]
            elif "Bob" in turn_text:
                payload = [
                    {
                        "entity_name": "Bob",
                        "entity_type": "person",
                        "facts": ["Joined marketing team in Pune"],
                        "description": "Marketing team member based in Pune.",
                    }
                ]
            else:
                payload = []
            return AIMessage(content=f"```json\n{json.dumps(payload)}\n```")

        self.chat_calls.append(messages)
        return AIMessage(
            content=f"Reply #{len(self.chat_calls)}",
            usage_metadata={"input_tokens": 25, "output_tokens": 8, "total_tokens": 33},
        )


def test_parse_extracted_entities_handles_fences_and_bad_json() -> None:
    """Parser strips markdown code fences and returns [] cleanly on malformed JSON."""
    fenced = '```json\n[{"entity_name": "FastAPI", "entity_type": "tool", "facts": ["Python web framework"]}]\n```'
    parsed = parse_extracted_entities(fenced)
    assert len(parsed) == 1
    assert parsed[0]["entity_name"] == "FastAPI"
    assert parse_extracted_entities("not valid json") == []


def test_trivial_greeting_skips_entity_extraction_call(db_session) -> None:
    """Short greetings like 'hi' must not trigger an extra Gemini extraction call."""
    fake_llm = EntityAwareFakeGemini()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"memory_strategy": "entity"}
        ).json()["id"]

        res = client.post("/api/chat", json={"conversation_id": conv_id, "message": "hi"})
        assert res.status_code == 200
        assert res.json()["memory_debug"]["extracted_entity_count"] == 0
        assert len(fake_llm.extraction_calls) == 0
    finally:
        app.dependency_overrides.clear()


def test_entity_extraction_upsert_and_recall(db_session) -> None:
    """Entities are extracted, updated without duplication, and recalled across turns."""
    fake_llm = EntityAwareFakeGemini()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_dependency] = lambda: fake_llm
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations",
            json={"memory_strategy": "entity", "window_size": 2},
        ).json()["id"]

        # Turn 1: introduce Alice and Project Orion.
        t1 = client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "Alice is a backend engineer leading Project Orion.",
            },
        ).json()
        assert t1["memory_debug"]["extracted_entity_count"] == 2

        # Turn 2: introduce Bob (Turn 1 drops out of window_size=2).
        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "Bob joined the marketing team in Pune.",
            },
        )

        # Turn 3: update Alice's project without duplicating Alice's row.
        client.post(
            "/api/chat",
            json={
                "conversation_id": conv_id,
                "message": "Actually Alice moved to Project Nova.",
            },
        )

        # Turn 4: ask about Alice -> retrieved_entities injects Alice's merged profile.
        t4 = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "What does Alice lead?"},
        ).json()
        retrieved_names = [e["entity_name"] for e in t4["memory_debug"]["retrieved_entities"]]
        assert retrieved_names[0] == "Alice"
        assert "Known Entity Facts:" in fake_llm.chat_calls[3][0].content
        assert "Leads Project Nova" in fake_llm.chat_calls[3][0].content

        # Verify PostgreSQL contains only one Alice record with merged facts.
        entities = client.get(f"/api/memory/{conv_id}/entities").json()
        alice_rows = [e for e in entities if e["entity_name"] == "Alice"]
        assert len(alice_rows) == 1
        assert "Backend engineer" in alice_rows[0]["facts"]
        assert "Leads Project Nova" in alice_rows[0]["facts"]
    finally:
        app.dependency_overrides.clear()


def test_get_entities_enforces_user_isolation(db_session) -> None:
    """GET /api/memory/{id}/entities restricts access to the owning user_id."""
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)
        conv_id = client.post(
            "/api/conversations", json={"user_id": "alice", "memory_strategy": "entity"}
        ).json()["id"]

        assert (
            client.get(f"/api/memory/{conv_id}/entities", params={"user_id": "alice"}).status_code
            == 200
        )
        assert (
            client.get(f"/api/memory/{conv_id}/entities", params={"user_id": "bob"}).status_code
            == 404
        )
    finally:
        app.dependency_overrides.clear()
