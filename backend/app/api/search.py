"""Repository code retrieval endpoint supporting vector-only and hybrid modes."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_request_settings, get_retriever
from app.config import Settings
from app.models.search import SearchRequest, SearchResponse, SearchResultChunk
from app.services.indexer import RepositoryIndexer
from app.services.retriever import HybridRetriever

router = APIRouter(tags=["search"])


@router.post("/repositories/{repo_id}/search", response_model=SearchResponse)
def search_repository(
    repo_id: str,
    payload: SearchRequest,
    settings: Settings = Depends(get_request_settings),
    retriever: HybridRetriever = Depends(get_retriever),
) -> SearchResponse:
    """Retrieve top-K code chunks for a repository using vector-only or hybrid RRF."""
    repo = RepositoryIndexer(settings).get_repository(repo_id)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository '{repo_id}' not found.",
        )
    if repo.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Repository '{repo_id}' is not ready for search (status={repo.status}).",
        )

    hits = retriever.retrieve(
        repo_id,
        payload.query,
        mode=payload.mode,
        top_k=payload.top_k,
    )
    return SearchResponse(
        repository_id=repo_id,
        query=payload.query,
        mode=payload.mode,
        results=[
            SearchResultChunk(
                chunk_id=hit.chunk_id,
                repository_id=hit.repository_id,
                file_path=hit.file_path,
                symbol_name=hit.symbol_name,
                symbol_type=hit.symbol_type,
                parent_class=hit.parent_class,
                start_line=hit.start_line,
                end_line=hit.end_line,
                code=hit.code,
                retrieval_method=hit.retrieval_method,
                methods=hit.methods,
                vector_rank=hit.vector_rank,
                bm25_rank=hit.bm25_rank,
                vector_similarity=hit.vector_similarity,
                bm25_score=hit.bm25_score,
                rrf_score=hit.rrf_score,
                rank=hit.rank,
            )
            for hit in hits
        ],
    )
