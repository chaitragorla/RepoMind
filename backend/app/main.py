"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.evaluation import router as evaluation_router
from app.api.health import router as health_router
from app.api.repositories import router as repositories_router
from app.api.search import router as search_router
from app.config import Settings, get_settings
from app.database import init_db, mark_stale_jobs_failed


def configure_logging(level: str) -> None:
    """Configure application logging cleanly without exposing secrets."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db(app_settings.sqlite_db_path)
        mark_stale_jobs_failed(app_settings.sqlite_db_path)
        yield

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="AI-powered GitHub Codebase Q&A Assistant",
        lifespan=lifespan,
    )
    application.state.settings = app_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router, prefix="/api")
    application.include_router(repositories_router, prefix="/api")
    application.include_router(search_router, prefix="/api")
    application.include_router(chat_router, prefix="/api")
    application.include_router(evaluation_router, prefix="/api")
    return application


app = create_app()
