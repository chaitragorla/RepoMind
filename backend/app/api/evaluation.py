"""Retrieval evaluation and benchmark history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_request_settings,
    get_shared_bm25_store,
    get_shared_embedder,
    get_shared_vector_store,
)
from app.config import Settings
from app.evaluation.runner import EvaluationRunner, StoredEvaluationRun
from app.models.evaluation import (
    DatasetSummaryResponse,
    EvaluationRunComparisonResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from app.services.bm25_store import BM25Store
from app.services.embedder import Embedder
from app.services.git_ingestor import IngestionError
from app.services.vector_store import ChromaVectorStore

router = APIRouter(tags=["evaluation"])


def get_eval_runner(
    settings: Settings = Depends(get_request_settings),
    embedder: Embedder = Depends(get_shared_embedder),
    vector_store: ChromaVectorStore = Depends(get_shared_vector_store),
    bm25_store: BM25Store = Depends(get_shared_bm25_store),
) -> EvaluationRunner:
    return EvaluationRunner(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )


def _to_response(run: StoredEvaluationRun) -> EvaluationRunResponse:
    return EvaluationRunResponse(
        id=run.id,
        dataset_name=run.dataset_name,
        repository_url=run.repository_url,
        commit_sha=run.commit_sha,
        verified=run.verified,
        search_mode=run.search_mode,
        dataset_size=run.dataset_size,
        recall_at_5=run.recall_at_5,
        mrr=run.mrr,
        details=run.details,
        created_at=run.created_at,
    )


@router.get("/evaluation/datasets", response_model=list[DatasetSummaryResponse])
def list_evaluation_datasets(
    runner: EvaluationRunner = Depends(get_eval_runner),
) -> list[DatasetSummaryResponse]:
    """List available retrieval evaluation datasets."""
    return [
        DatasetSummaryResponse(
            name=ds.name,
            repository_url=ds.repository_url,
            commit_sha=ds.commit_sha,
            verified=ds.verified,
            description=ds.description,
            question_count=ds.question_count,
            negative_question_count=ds.negative_question_count,
        )
        for ds in runner.list_datasets()
    ]


@router.post("/evaluation/run", response_model=EvaluationRunComparisonResponse)
def run_evaluation(
    payload: EvaluationRunRequest,
    runner: EvaluationRunner = Depends(get_eval_runner),
) -> EvaluationRunComparisonResponse:
    """Run vector-only and/or hybrid retrieval evaluation and store results in SQLite."""
    try:
        runs = runner.run_evaluation(
            payload.dataset_name,
            mode=payload.mode,
            force_reindex=payload.force_reindex,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except IngestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to prepare benchmark repository: {exc}",
        ) from exc

    return EvaluationRunComparisonResponse(
        dataset_name=payload.dataset_name,
        runs=[_to_response(run) for run in runs],
    )


@router.get("/evaluation/history", response_model=list[EvaluationRunResponse])
def get_evaluation_history(
    runner: EvaluationRunner = Depends(get_eval_runner),
) -> list[EvaluationRunResponse]:
    """Return past evaluation runs persisted in SQLite."""
    return [_to_response(run) for run in runner.get_history()]
