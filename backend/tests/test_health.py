"""Tests for application and PostgreSQL/pgvector health endpoints."""

from fastapi.testclient import TestClient

import app.api.health as health_api
from app.database import get_db
from app.main import app


def test_health_endpoint() -> None:
    """GET /api/health returns 200 with app status metadata."""
    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "app" in data
    assert "environment" in data


def test_db_health_endpoint(db_session) -> None:
    """GET /api/health/db returns 200 when PostgreSQL and pgvector are active."""
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)
        response = client.get("/api/health/db")

        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["database"] == "postgresql"
        assert payload["pgvector_version"]
    finally:
        app.dependency_overrides.clear()


def test_db_health_endpoint_returns_503_on_failure(db_session, monkeypatch) -> None:
    """GET /api/health/db returns 503 if PostgreSQL or pgvector check fails."""

    def raise_db_error(_db):
        raise RuntimeError("pgvector extension missing")

    monkeypatch.setattr(health_api, "check_database_and_pgvector", raise_db_error)
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        client = TestClient(app)
        response = client.get("/api/health/db")

        assert response.status_code == 503
        assert "pgvector extension missing" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()
