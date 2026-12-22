"""Stage 1 tests: configuration, secret isolation, SQLite schema, and /api/health."""

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import check_db_health, get_db_connection, init_db
from app.main import create_app


def test_default_limits_and_secret_repr(tmp_path: Path) -> None:
    """Default spec limits are set and GEMINI_API_KEY is hidden from repr()."""
    settings = Settings(
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="super-secret-gemini-key",
    )
    assert settings.max_repo_size_mb == 100
    assert settings.max_file_size_kb == 500
    assert settings.max_files_indexed == 2000
    assert settings.clone_timeout_seconds == 60
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.rrf_k == 60
    assert settings.top_k_results == 5
    assert settings.gemini_configured is True
    assert "super-secret-gemini-key" not in repr(settings)


def test_dotenv_comma_separated_cors_origins_loads(tmp_path: Path) -> None:
    """Comma-separated CORS_ORIGINS in .env loads cleanly without JSONDecodeError."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.cors_origins == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_sqlite_schema_and_foreign_key_cascade(tmp_path: Path) -> None:
    """All required tables are created and ON DELETE CASCADE cleans child rows."""
    db_path = tmp_path / "repomind.db"
    init_db(db_path)
    assert check_db_health(db_path) is True

    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO repositories (id, owner, name, url, status, created_at, updated_at)
            VALUES ('repo-1', 'octocat', 'hello', 'https://github.com/octocat/hello', 'ready', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO indexing_jobs (id, repository_id, status, progress, stage, created_at)
            VALUES ('job-1', 'repo-1', 'completed', 100, 'done', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO conversations (id, repository_id, title, created_at, updated_at)
            VALUES ('conv-1', 'repo-1', 'Auth Qs', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, created_at)
            VALUES ('msg-1', 'conv-1', 'user', 'Where is auth?', '2026-01-01T00:00:00Z')
            """
        )

        # Deleting the repository must cascade to jobs, conversations, and messages
        conn.execute("DELETE FROM repositories WHERE id = 'repo-1'")
        assert conn.execute("SELECT COUNT(*) FROM indexing_jobs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_sqlite_health_fails_when_schema_missing(tmp_path: Path) -> None:
    """check_db_health returns False for an empty SQLite file without tables."""
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(str(empty_db)).close()
    assert check_db_health(empty_db) is False


def test_health_endpoint_ok_and_no_secret_leak(tmp_path: Path) -> None:
    """GET /api/health returns 200, DB health true, and never exposes API keys."""
    secret = "AIzaFakeSecretShouldNeverLeak"
    settings = Settings(
        sqlite_db_path=tmp_path / "health.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        gemini_api_key=secret,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database_ok"] is True
    assert payload["gemini_configured"] is True
    assert payload["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert payload["limits"]["max_repo_size_mb"] == 100
    assert payload["limits"]["max_file_size_kb"] == 500
    assert payload["limits"]["max_files_indexed"] == 2000
    assert payload["limits"]["clone_timeout_seconds"] == 60
    assert secret not in response.text


def test_health_endpoint_without_gemini_key(tmp_path: Path) -> None:
    """GET /api/health reports gemini_configured=False when API key is missing."""
    settings = Settings(
        sqlite_db_path=tmp_path / "health_no_key.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        gemini_api_key="",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["gemini_configured"] is False
