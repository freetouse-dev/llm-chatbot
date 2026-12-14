"""FastAPI routers and shared API dependencies."""

from app.api.chat import (
    get_embeddings_dependency,
    get_llm_dependency,
    router as chat_router,
)
from app.api.conversations import router as conversations_router
from app.api.health import router as health_router
from app.api.memory import router as memory_router

__all__ = [
    "chat_router",
    "conversations_router",
    "get_embeddings_dependency",
    "get_llm_dependency",
    "health_router",
    "memory_router",
]
