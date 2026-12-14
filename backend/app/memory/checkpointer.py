"""PostgreSQL checkpointer utilities for LangGraph thread-scoped state."""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy.orm import Session

# Track initialized connection URIs so setup() runs once per database target.
_initialized_conninfos: set[str] = set()


def to_libpq_conninfo(database_url: str) -> str:
    """Convert a SQLAlchemy PostgreSQL URL into a standard libpq connection string."""
    if database_url.startswith("postgresql+psycopg://"):
        return database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    return database_url


def get_conninfo_from_session(db: Session) -> str:
    """Extract the PostgreSQL libpq connection string from an active SQLAlchemy session."""
    bind = db.get_bind()
    return to_libpq_conninfo(bind.url.render_as_string(hide_password=False))


def ensure_checkpointer_setup(conninfo: str) -> None:
    """Create LangGraph's PostgreSQL checkpoint tables if they do not exist yet."""
    if conninfo in _initialized_conninfos:
        return
    with PostgresSaver.from_conn_string(conninfo) as checkpointer:
        checkpointer.setup()
    _initialized_conninfos.add(conninfo)


@contextmanager
def postgres_checkpointer(conninfo: str) -> Iterator[PostgresSaver]:
    """Yield a ready-to-use LangGraph PostgresSaver backed by PostgreSQL."""
    ensure_checkpointer_setup(conninfo)
    with PostgresSaver.from_conn_string(conninfo) as checkpointer:
        yield checkpointer


def delete_thread_checkpoints(conninfo: str, thread_id: str) -> None:
    """Delete all LangGraph checkpoints associated with a conversation thread_id."""
    if conninfo not in _initialized_conninfos:
        ensure_checkpointer_setup(conninfo)
    with PostgresSaver.from_conn_string(conninfo) as checkpointer:
        checkpointer.delete_thread(thread_id)


__all__ = [
    "delete_thread_checkpoints",
    "ensure_checkpointer_setup",
    "get_conninfo_from_session",
    "postgres_checkpointer",
    "to_libpq_conninfo",
]
