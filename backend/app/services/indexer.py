"""Background repository ingestion orchestration and lifecycle management."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Optional
import uuid

from app.config import Settings
from app.database import get_db_connection
from app.models.repository import (
    IndexingJobResponse,
    RepositoryResponse,
)
from app.services.bm25_store import BM25Store
from app.services.embedder import Embedder, get_embedder
from app.services.git_ingestor import (
    IngestionError,
    clone_repository,
    discover_python_files,
    validate_github_url,
)
from app.services.parser import CodeChunk, PythonTreeSitterParser
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _row_to_job(row: sqlite3.Row) -> IndexingJobResponse:
    return IndexingJobResponse(
        id=row["id"],
        repository_id=row["repository_id"],
        status=row["status"],
        progress=row["progress"],
        stage=row["stage"],
        total_files=row["total_files"],
        processed_files=row["processed_files"],
        error_message=row["error_message"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        created_at=row["created_at"],
    )


def _row_to_repo(
    row: sqlite3.Row,
    latest_job: Optional[IndexingJobResponse] = None,
) -> RepositoryResponse:
    return RepositoryResponse(
        id=row["id"],
        owner=row["owner"],
        name=row["name"],
        url=row["url"],
        detected_language=row["detected_language"],
        file_count=row["file_count"],
        function_count=row["function_count"],
        class_count=row["class_count"],
        chunk_count=row["chunk_count"],
        status=row["status"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        latest_job=latest_job,
    )


class RepositoryIndexer:
    """Manages repository registration, background ingestion, re-indexing, and deletion."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
    ) -> None:
        self.settings = settings
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_store = bm25_store

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(
                model_name=self.settings.embedding_model,
                device=self.settings.embedding_device,
            )
        return self._embedder

    @property
    def vector_store(self) -> ChromaVectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(self.settings.chroma_persist_dir)
        return self._vector_store

    @property
    def bm25_store(self) -> BM25Store:
        if self._bm25_store is None:
            self._bm25_store = BM25Store(self.settings.bm25_persist_dir)
        return self._bm25_store

    def cleanup_repo_artifacts(self, repo_id: str) -> None:
        """Remove persisted per-repository index artifacts (Chroma, BM25, temp dirs)."""
        self.vector_store.delete_repository_collection(repo_id)
        self.bm25_store.delete_repository_index(repo_id)

        bm25_subdir = self.settings.bm25_persist_dir / repo_id
        if bm25_subdir.exists():
            shutil.rmtree(bm25_subdir, ignore_errors=True)

        # Also sweep any orphaned temp dirs matching this repository ID.
        tmp_root = Path(tempfile.gettempdir())
        for leftover in tmp_root.glob(f"repomind_{repo_id}_*"):
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)

    def prepare_indexing(self, raw_url: str) -> tuple[RepositoryResponse, IndexingJobResponse, bool]:
        """Validate URL and create/reuse repository + queued job in SQLite."""
        parsed = validate_github_url(raw_url)
        now = utc_now_iso()

        with get_db_connection(self.settings.sqlite_db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM repositories WHERE LOWER(url) = LOWER(?)",
                (parsed.canonical_url,),
            ).fetchone()

            if existing is not None:
                repo_id = existing["id"]
                reindexed = True
                # Clean previous index artifacts before re-indexing so no stale data remains.
                self.cleanup_repo_artifacts(repo_id)
                conn.execute(
                    """
                    UPDATE repositories
                    SET owner = ?, name = ?, url = ?, detected_language = 'unknown',
                        file_count = 0, function_count = 0, class_count = 0, chunk_count = 0,
                        status = 'queued', error_message = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (parsed.owner, parsed.name, parsed.canonical_url, now, repo_id),
                )
            else:
                repo_id = str(uuid.uuid4())
                reindexed = False
                conn.execute(
                    """
                    INSERT INTO repositories (
                        id, owner, name, url, detected_language,
                        file_count, function_count, class_count, chunk_count,
                        status, error_message, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 'unknown', 0, 0, 0, 0, 'queued', NULL, ?, ?)
                    """,
                    (repo_id, parsed.owner, parsed.name, parsed.canonical_url, now, now),
                )

            job_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO indexing_jobs (
                    id, repository_id, status, progress, stage,
                    total_files, processed_files, error_message,
                    started_at, completed_at, created_at
                )
                VALUES (?, ?, 'queued', 0, 'queued', 0, 0, NULL, NULL, NULL, ?)
                """,
                (job_id, repo_id, now),
            )

            repo_row = conn.execute(
                "SELECT * FROM repositories WHERE id = ?",
                (repo_id,),
            ).fetchone()
            job_row = conn.execute(
                "SELECT * FROM indexing_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()

        assert repo_row is not None and job_row is not None
        job = _row_to_job(job_row)
        repo = _row_to_repo(repo_row, latest_job=job)
        return repo, job, reindexed

    def _update_progress(
        self,
        repo_id: str,
        job_id: str,
        *,
        job_status: str,
        repo_status: str,
        progress: int,
        stage: str,
        total_files: Optional[int] = None,
        processed_files: Optional[int] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            conn.execute(
                """
                UPDATE indexing_jobs
                SET status = ?,
                    progress = ?,
                    stage = ?,
                    total_files = COALESCE(?, total_files),
                    processed_files = COALESCE(?, processed_files),
                    started_at = COALESCE(?, started_at),
                    completed_at = COALESCE(?, completed_at),
                    error_message = ?
                WHERE id = ?
                """,
                (
                    job_status,
                    progress,
                    stage,
                    total_files,
                    processed_files,
                    started_at,
                    completed_at,
                    error_message,
                    job_id,
                ),
            )
            conn.execute(
                """
                UPDATE repositories
                SET status = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (repo_status, error_message, now, repo_id),
            )

    def run_indexing_job(
        self,
        repo_id: str,
        job_id: str,
        *,
        clone_source_override: Optional[str] = None,
    ) -> None:
        """Execute safe shallow clone and file discovery in an isolated temporary dir."""
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            repo_row = conn.execute(
                "SELECT url FROM repositories WHERE id = ?",
                (repo_id,),
            ).fetchone()
        if repo_row is None:
            logger.warning("Skipping job %s because repository %s no longer exists.", job_id, repo_id)
            return

        repo_url = repo_row["url"]
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"repomind_{repo_id}_"))
        clone_dir = tmp_dir / "repo"

        try:
            self._update_progress(
                repo_id,
                job_id,
                job_status="running",
                repo_status="indexing",
                progress=15,
                stage="cloning",
                started_at=utc_now_iso(),
            )

            clone_repository(
                repo_url,
                clone_dir,
                timeout_seconds=self.settings.clone_timeout_seconds,
                max_size_bytes=self.settings.max_repo_size_bytes,
                clone_source_override=clone_source_override,
            )

            self._update_progress(
                repo_id,
                job_id,
                job_status="running",
                repo_status="indexing",
                progress=50,
                stage="discovering",
            )

            discovery = discover_python_files(
                clone_dir,
                max_file_size_bytes=self.settings.max_file_size_bytes,
                max_files=self.settings.max_files_indexed,
            )

            file_count = len(discovery.files)
            self._update_progress(
                repo_id,
                job_id,
                job_status="running",
                repo_status="indexing",
                progress=65,
                stage="parsing",
                total_files=file_count,
                processed_files=0,
            )

            parser = PythonTreeSitterParser(
                max_chunk_lines=self.settings.chunk_max_lines,
                overlap_lines=self.settings.chunk_overlap_lines,
                max_chunk_chars=self.settings.chunk_max_chars,
            )
            all_chunks: list[CodeChunk] = []
            total_functions = 0
            total_classes = 0

            for idx, discovered_file in enumerate(discovery.files, start=1):
                if not parser.supports_file(discovered_file.relative_path):
                    continue
                try:
                    source_code = discovered_file.absolute_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    logger.warning(
                        "Skipping unreadable file %s: %s",
                        discovered_file.relative_path,
                        exc,
                    )
                    continue

                parsed = parser.parse_file(
                    repository_id=repo_id,
                    file_path=discovered_file.relative_path,
                    source_code=source_code,
                )
                all_chunks.extend(parsed.chunks)
                total_functions += parsed.function_count
                total_classes += parsed.class_count

                if idx % 25 == 0 or idx == file_count:
                    self._update_progress(
                        repo_id,
                        job_id,
                        job_status="running",
                        repo_status="indexing",
                        progress=65 + int((idx / max(file_count, 1)) * 25),
                        stage="parsing",
                        total_files=file_count,
                        processed_files=idx,
                    )

            chunk_count = len(all_chunks)
            self._update_progress(
                repo_id,
                job_id,
                job_status="running",
                repo_status="indexing",
                progress=88,
                stage="embedding",
                total_files=file_count,
                processed_files=file_count,
            )
            embeddings = self.embedder.embed_documents(
                [chunk.embedding_text for chunk in all_chunks]
            )
            self.vector_store.replace_repository_chunks(
                repo_id,
                all_chunks,
                embeddings,
            )
            self.bm25_store.replace_repository_chunks(repo_id, all_chunks)

            now = utc_now_iso()
            with get_db_connection(self.settings.sqlite_db_path) as conn:
                conn.execute(
                    """
                    UPDATE repositories
                    SET detected_language = ?,
                        file_count = ?,
                        function_count = ?,
                        class_count = ?,
                        chunk_count = ?,
                        status = 'ready',
                        error_message = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        discovery.detected_language,
                        file_count,
                        total_functions,
                        total_classes,
                        chunk_count,
                        now,
                        repo_id,
                    ),
                )
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = 'completed',
                        progress = 100,
                        stage = 'completed',
                        total_files = ?,
                        processed_files = ?,
                        error_message = NULL,
                        completed_at = ?
                    WHERE id = ?
                    """,
                    (file_count, file_count, now, job_id),
                )

        except IngestionError as exc:
            logger.info("Indexing failed for repo %s (%s): %s", repo_id, repo_url, exc)
            self._update_progress(
                repo_id,
                job_id,
                job_status="failed",
                repo_status="failed",
                progress=100,
                stage="failed",
                completed_at=utc_now_iso(),
                error_message=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error while indexing repo %s", repo_id)
            self._update_progress(
                repo_id,
                job_id,
                job_status="failed",
                repo_status="failed",
                progress=100,
                stage="failed",
                completed_at=utc_now_iso(),
                error_message=f"Unexpected indexing error: {exc}",
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def list_repositories(self) -> list[RepositoryResponse]:
        """Return all repositories ordered by most recently updated, with latest job."""
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            repo_rows = conn.execute(
                "SELECT * FROM repositories ORDER BY updated_at DESC"
            ).fetchall()
            results: list[RepositoryResponse] = []
            for repo_row in repo_rows:
                job_row = conn.execute(
                    """
                    SELECT * FROM indexing_jobs
                    WHERE repository_id = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (repo_row["id"],),
                ).fetchone()
                latest_job = _row_to_job(job_row) if job_row is not None else None
                results.append(_row_to_repo(repo_row, latest_job=latest_job))
            return results

    def get_repository(self, repo_id: str) -> Optional[RepositoryResponse]:
        """Return a single repository by ID with its latest job, or None if missing."""
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            repo_row = conn.execute(
                "SELECT * FROM repositories WHERE id = ?",
                (repo_id,),
            ).fetchone()
            if repo_row is None:
                return None
            job_row = conn.execute(
                """
                SELECT * FROM indexing_jobs
                WHERE repository_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (repo_id,),
            ).fetchone()
            latest_job = _row_to_job(job_row) if job_row is not None else None
            return _row_to_repo(repo_row, latest_job=latest_job)

    def get_job(self, job_id: str) -> Optional[IndexingJobResponse]:
        """Return an indexing job by ID, or None if not found."""
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            job_row = conn.execute(
                "SELECT * FROM indexing_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            return _row_to_job(job_row) if job_row is not None else None

    def delete_repository(self, repo_id: str) -> bool:
        """Delete a repository's SQLite records and all persisted artifacts."""
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM repositories WHERE id = ?",
                (repo_id,),
            )
            deleted = cursor.rowcount > 0

        if deleted:
            self.cleanup_repo_artifacts(repo_id)
        return deleted
