"""SQLite database initialization and connection management."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS repositories (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    detected_language TEXT DEFAULT 'unknown',
    file_count INTEGER NOT NULL DEFAULT 0,
    function_count INTEGER NOT NULL DEFAULT 0,
    class_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexing_jobs (
    id TEXT PRIMARY KEY,
    repository_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    progress INTEGER NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT 'queued',
    total_files INTEGER NOT NULL DEFAULT 0,
    processed_files INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    repository_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (repository_id) REFERENCES repositories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    repository_url TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    search_mode TEXT NOT NULL CHECK (search_mode IN ('vector', 'hybrid')),
    dataset_size INTEGER NOT NULL,
    recall_at_5 REAL NOT NULL,
    mrr REAL NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_repo_id ON indexing_jobs(repository_id);
CREATE INDEX IF NOT EXISTS idx_conversations_repo_id ON conversations(repository_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON evaluation_runs(created_at);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    """Create a configured SQLite connection with row factory and foreign keys."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def get_db_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection that commits on success and rolls back on error."""
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    """Ensure SQLite database directory exists, enable WAL, and create schema."""
    with get_db_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(SCHEMA_SQL)


def mark_stale_jobs_failed(db_path: Path) -> None:
    """Mark any interrupted in-flight indexing jobs from a previous process as failed."""
    msg = "Indexing was interrupted by a server restart. Please re-index the repository."
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE indexing_jobs
            SET status = 'failed', stage = 'failed', error_message = ?
            WHERE status IN ('queued', 'running')
            """,
            (msg,),
        )
        conn.execute(
            """
            UPDATE repositories
            SET status = 'failed', error_message = ?
            WHERE status IN ('queued', 'indexing')
            """,
            (msg,),
        )


def check_db_health(db_path: Path) -> bool:
    """Verify SQLite is reachable and core schema tables exist."""
    try:
        with get_db_connection(db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM sqlite_master "
                "WHERE type='table' AND name IN "
                "('repositories', 'indexing_jobs', 'conversations', 'messages', 'evaluation_runs')"
            ).fetchone()
            return row is not None and int(row["cnt"]) == 5
    except sqlite3.Error:
        return False
