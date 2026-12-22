"""Shared pytest fixtures for RepoMind tests."""

from pathlib import Path
import pytest

from app.config import Settings
from app.database import init_db


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings pointing to temporary directories."""
    return Settings(
        sqlite_db_path=tmp_path / "test.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        gemini_api_key="",
    )


@pytest.fixture()
def initialized_db(test_settings: Settings) -> Path:
    """Initialize a fresh temporary SQLite database and return its path."""
    init_db(test_settings.sqlite_db_path)
    return test_settings.sqlite_db_path
