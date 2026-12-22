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
    eval_kind TEXT NOT NULL DEFAULT 'retrieval',
    variant TEXT NOT NULL DEFAULT 'baseline',
    split TEXT NOT NULL DEFAULT 'dev',
    dataset_size INTEGER NOT NULL,
    recall_at_5 REAL NOT NULL,
    mrr REAL NOT NULL,
    answer_correctness REAL,
    citation_precision REAL,
    citation_recall REAL,
    citation_f1 REAL,
    abstain_accuracy REAL,
    latency_avg_ms REAL,
    latency_p95_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    estimated_cost_usd REAL,
    config_json TEXT NOT NULL DEFAULT '{}',
    judge_model TEXT,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_question_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    question TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT 'dev',
    kind TEXT NOT NULL DEFAULT 'positive' CHECK (kind IN ('positive', 'negative')),
    hit_at_5 REAL,
    reciprocal_rank REAL,
    matched_rank INTEGER,
    answer_correctness REAL,
    citation_precision REAL,
    citation_recall REAL,
    citation_f1 REAL,
    abstained INTEGER,
    max_vector_similarity REAL,
    max_bm25_score REAL,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    estimated_cost_usd REAL,
    error TEXT,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_repo_id ON indexing_jobs(repository_id);
CREATE INDEX IF NOT EXISTS idx_conversations_repo_id ON conversations(repository_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON evaluation_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_eval_question_run_id ON evaluation_question_results(run_id);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    """Create a configured SQLite connection with row factory and foreign keys."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    """Add a column to an existing table when missing (lightweight migration)."""
    existing = {
        str(row["name"])
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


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
        # Additive migrations for evaluation_runs introduced after the initial schema.
        _ensure_column(conn, "evaluation_runs", "split", "split TEXT NOT NULL DEFAULT 'dev'")
        _ensure_column(conn, "evaluation_runs", "eval_kind", "eval_kind TEXT NOT NULL DEFAULT 'retrieval'")
        _ensure_column(conn, "evaluation_runs", "variant", "variant TEXT NOT NULL DEFAULT 'baseline'")
        _ensure_column(conn, "evaluation_runs", "answer_correctness", "answer_correctness REAL")
        _ensure_column(conn, "evaluation_runs", "citation_precision", "citation_precision REAL")
        _ensure_column(conn, "evaluation_runs", "citation_recall", "citation_recall REAL")
        _ensure_column(conn, "evaluation_runs", "citation_f1", "citation_f1 REAL")
        _ensure_column(conn, "evaluation_runs", "abstain_accuracy", "abstain_accuracy REAL")
        _ensure_column(conn, "evaluation_runs", "latency_avg_ms", "latency_avg_ms REAL")
        _ensure_column(conn, "evaluation_runs", "latency_p95_ms", "latency_p95_ms REAL")
        _ensure_column(conn, "evaluation_runs", "prompt_tokens", "prompt_tokens INTEGER")
        _ensure_column(conn, "evaluation_runs", "completion_tokens", "completion_tokens INTEGER")
        _ensure_column(conn, "evaluation_runs", "total_tokens", "total_tokens INTEGER")
        _ensure_column(conn, "evaluation_runs", "estimated_cost_usd", "estimated_cost_usd REAL")
        _ensure_column(conn, "evaluation_runs", "config_json", "config_json TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "evaluation_runs", "judge_model", "judge_model TEXT")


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
                "('repositories', 'indexing_jobs', 'conversations', 'messages', "
                "'evaluation_runs', 'evaluation_question_results')"
            ).fetchone()
            return row is not None and int(row["cnt"]) == 6
    except sqlite3.Error:
        return False
