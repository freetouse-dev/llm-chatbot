"""Pytest fixtures for isolated PostgreSQL and pgvector integration tests."""

from collections.abc import Generator

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings
from app.database import Base
import app.models  # noqa: F401 - ensure all ORM tables are registered on Base.metadata


@pytest.fixture(scope="session")
def test_engine():
    """Create a PostgreSQL engine bound to test_database_url (never SQLite)."""
    engine = create_engine(settings.test_database_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
                        CREATE EXTENSION vector;
                    END IF;
                END
                $$;
                """
            )
        )
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def db_session(test_engine) -> Generator[Session, None, None]:
    """Provide an isolated PostgreSQL session and truncate tables after each test."""
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
        with test_engine.begin() as conn:
            table_names = ", ".join(
                f'"{table.name}"' for table in reversed(Base.metadata.sorted_tables)
            )
            if table_names:
                conn.execute(text(f"TRUNCATE TABLE {table_names} CASCADE"))
