"""Repository ingestion, status polling, listing, and deletion endpoints."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from app.api.dependencies import (
    get_request_settings,
    get_shared_bm25_store,
    get_shared_embedder,
    get_shared_vector_store,
)
from app.config import Settings
from app.models.repository import (
    DeleteRepositoryResponse,
    IndexingJobResponse,
    RepositoryCreateRequest,
    RepositoryIndexAcceptedResponse,
    RepositoryResponse,
)
from app.services.bm25_store import BM25Store
from app.services.embedder import Embedder
from app.services.git_ingestor import InvalidGitHubURLError
from app.services.indexer import RepositoryIndexer
from app.services.vector_store import ChromaVectorStore

router = APIRouter(tags=["repositories"])


def get_indexer(
    settings: Settings = Depends(get_request_settings),
    embedder: Embedder = Depends(get_shared_embedder),
    vector_store: ChromaVectorStore = Depends(get_shared_vector_store),
    bm25_store: BM25Store = Depends(get_shared_bm25_store),
) -> RepositoryIndexer:
    return RepositoryIndexer(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )


@router.post(
    "/repositories",
    response_model=RepositoryIndexAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def index_repository(
    payload: RepositoryCreateRequest,
    background_tasks: BackgroundTasks,
    indexer: RepositoryIndexer = Depends(get_indexer),
) -> RepositoryIndexAcceptedResponse:
    """Validate a public GitHub URL and enqueue a background indexing job."""
    try:
        repo, job, reindexed = indexer.prepare_indexing(payload.url)
    except InvalidGitHubURLError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    background_tasks.add_task(indexer.run_indexing_job, repo.id, job.id)
    return RepositoryIndexAcceptedResponse(
        repository=repo,
        job=job,
        reindexed=reindexed,
    )


@router.get("/repositories", response_model=list[RepositoryResponse])
def list_repositories(
    indexer: RepositoryIndexer = Depends(get_indexer),
) -> list[RepositoryResponse]:
    """List all indexed and indexing repositories."""
    return indexer.list_repositories()


@router.get("/repositories/{repo_id}", response_model=RepositoryResponse)
def get_repository(
    repo_id: str,
    indexer: RepositoryIndexer = Depends(get_indexer),
) -> RepositoryResponse:
    """Get metadata, counts, and latest indexing status for a repository."""
    repo = indexer.get_repository(repo_id)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository '{repo_id}' not found.",
        )
    return repo


@router.get("/jobs/{job_id}", response_model=IndexingJobResponse)
def get_indexing_job(
    job_id: str,
    indexer: RepositoryIndexer = Depends(get_indexer),
) -> IndexingJobResponse:
    """Poll background indexing job progress and status."""
    job = indexer.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Indexing job '{job_id}' not found.",
        )
    return job


@router.delete("/repositories/{repo_id}", response_model=DeleteRepositoryResponse)
def delete_repository(
    repo_id: str,
    indexer: RepositoryIndexer = Depends(get_indexer),
) -> DeleteRepositoryResponse:
    """Delete a repository and all of its stored SQLite and index artifacts."""
    deleted = indexer.delete_repository(repo_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository '{repo_id}' not found.",
        )
    return DeleteRepositoryResponse(
        deleted=True,
        repository_id=repo_id,
        message="Repository and associated data deleted.",
    )
