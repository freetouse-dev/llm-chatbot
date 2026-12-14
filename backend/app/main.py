from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat_router, conversations_router, health_router, memory_router
from app.core import get_logger, settings, setup_logging
from app.memory import ensure_checkpointer_setup, to_libpq_conninfo

setup_logging(debug=settings.debug)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Handle application startup and shutdown lifecycle events."""
    logger.info("Starting %s (%s)", settings.app_name, settings.app_env)
    try:
        ensure_checkpointer_setup(to_libpq_conninfo(settings.database_url))
    except Exception as exc:
        logger.warning("Skipping checkpointer startup initialization: %s", exc)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router, prefix=settings.api_v1_prefix)
    application.include_router(conversations_router, prefix=settings.api_v1_prefix)
    application.include_router(chat_router, prefix=settings.api_v1_prefix)
    application.include_router(memory_router, prefix=settings.api_v1_prefix)
    return application


app = create_app()
