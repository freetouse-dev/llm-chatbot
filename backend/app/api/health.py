"""Health-check endpoints for application and PostgreSQL/pgvector readiness."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core import settings
from app.database import check_database_and_pgvector, get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return basic application status without requiring a database call."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
    }


@router.get("/health/db")
def database_health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Verify PostgreSQL connectivity and confirm the pgvector extension is active."""
    try:
        info = check_database_and_pgvector(db)
        return {"status": "ok", **info}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database health check failed: {exc}",
        ) from exc


__all__ = ["router"]
