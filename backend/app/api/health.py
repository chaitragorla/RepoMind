"""Health check endpoint."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_request_settings
from app.config import Settings
from app.database import check_db_health
from app.models.health import HealthLimits, HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_request_settings)) -> HealthResponse:
    """Verify application and SQLite database health without exposing secrets."""
    db_ok = check_db_health(settings.sqlite_db_path)
    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SQLite database health check failed",
        )

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        database_ok=db_ok,
        gemini_configured=settings.gemini_configured,
        embedding_model=settings.embedding_model,
        limits=HealthLimits(
            max_repo_size_mb=settings.max_repo_size_mb,
            max_file_size_kb=settings.max_file_size_kb,
            max_files_indexed=settings.max_files_indexed,
            clone_timeout_seconds=settings.clone_timeout_seconds,
        ),
    )
