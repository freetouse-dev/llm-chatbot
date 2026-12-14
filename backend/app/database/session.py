"""PostgreSQL engine, session factory, and database health utilities."""

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings

# pool_pre_ping checks each connection before reuse to avoid stale socket errors.
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    echo=False,
)

# Session factory used to open an isolated transaction per FastAPI request.
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Provide a PostgreSQL session for a FastAPI route and close it afterward.

    Yields:
        An active SQLAlchemy ``Session`` bound to PostgreSQL.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_and_pgvector(db: Session) -> dict[str, str]:
    """Verify PostgreSQL connectivity and check that pgvector is enabled.

    Args:
        db: An active SQLAlchemy session.

    Returns:
        A dictionary containing the database type and installed pgvector version.

    Raises:
        RuntimeError: If PostgreSQL responds but the ``vector`` extension is missing.
    """
    db.execute(text("SELECT 1"))
    version_row = db.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).first()

    if version_row is None:
        raise RuntimeError(
            "PostgreSQL is reachable, but the 'vector' (pgvector) extension is not enabled. "
            "Run migrations (`uv run alembic upgrade head`) or `CREATE EXTENSION vector;`."
        )

    return {
        "database": "postgresql",
        "pgvector_version": str(version_row[0]),
    }


__all__ = [
    "SessionLocal",
    "check_database_and_pgvector",
    "engine",
    "get_db",
]
