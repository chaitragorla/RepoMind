"""Retrieval evaluation and benchmark history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_llm_generator,
    get_reranker,
    get_request_settings,
    get_shared_bm25_store,
    get_shared_embedder,
    get_shared_vector_store,
)
from app.config import Settings
from app.evaluation.runner import EvaluationRunner, StoredEvaluationRun, StoredQuestionResult
from app.models.evaluation import (
    DatasetSummaryResponse,
    EvaluationQuestionResultResponse,
    EvaluationRunComparisonResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from app.services.bm25_store import BM25Store
from app.services.embedder import Embedder
from app.services.gemini_client import LLMGenerator
from app.services.git_ingestor import IngestionError
from app.services.reranker import Reranker
from app.services.vector_store import ChromaVectorStore

router = APIRouter(tags=["evaluation"])


def get_eval_runner(
    settings: Settings = Depends(get_request_settings),
    embedder: Embedder = Depends(get_shared_embedder),
    vector_store: ChromaVectorStore = Depends(get_shared_vector_store),
    bm25_store: BM25Store = Depends(get_shared_bm25_store),
    llm: LLMGenerator = Depends(get_llm_generator),
    reranker: Reranker = Depends(get_reranker),
) -> EvaluationRunner:
    return EvaluationRunner(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        llm=llm,
        reranker=reranker,
    )


def _to_response(run: StoredEvaluationRun) -> EvaluationRunResponse:
    return EvaluationRunResponse(
        id=run.id,
        dataset_name=run.dataset_name,
        repository_url=run.repository_url,
        commit_sha=run.commit_sha,
        verified=run.verified,
        search_mode=run.search_mode,
        eval_kind=run.eval_kind,
        variant=run.variant,
        split=run.split,
        dataset_size=run.dataset_size,
        recall_at_5=run.recall_at_5,
        mrr=run.mrr,
        answer_correctness=run.answer_correctness,
        citation_precision=run.citation_precision,
        citation_recall=run.citation_recall,
        citation_f1=run.citation_f1,
        abstain_accuracy=run.abstain_accuracy,
        latency_avg_ms=run.latency_avg_ms,
        latency_p95_ms=run.latency_p95_ms,
        prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens,
        total_tokens=run.total_tokens,
        estimated_cost_usd=run.estimated_cost_usd,
        config=run.config,
        judge_model=run.judge_model,
        details=run.details,
        created_at=run.created_at,
    )


def _question_to_response(row: StoredQuestionResult) -> EvaluationQuestionResultResponse:
    return EvaluationQuestionResultResponse(
        id=row.id,
        run_id=row.run_id,
        question_id=row.question_id,
        question=row.question,
        split=row.split,
        kind=row.kind,
        hit_at_5=row.hit_at_5,
        reciprocal_rank=row.reciprocal_rank,
        matched_rank=row.matched_rank,
        answer_correctness=row.answer_correctness,
        citation_precision=row.citation_precision,
        citation_recall=row.citation_recall,
        citation_f1=row.citation_f1,
        abstained=row.abstained,
        max_vector_similarity=row.max_vector_similarity,
        max_bm25_score=row.max_bm25_score,
        latency_ms=row.latency_ms,
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        total_tokens=row.total_tokens,
        estimated_cost_usd=row.estimated_cost_usd,
        error=row.error,
        details=row.details,
        created_at=row.created_at,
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
            dev_question_count=ds.dev_question_count,
            holdout_question_count=ds.holdout_question_count,
        )
        for ds in runner.list_datasets()
    ]


@router.post("/evaluation/run", response_model=EvaluationRunComparisonResponse)
def run_evaluation(
    payload: EvaluationRunRequest,
    runner: EvaluationRunner = Depends(get_eval_runner),
) -> EvaluationRunComparisonResponse:
    """Run retrieval and/or answer evaluation and store results in SQLite."""
    try:
        runs = runner.run_evaluation(
            payload.dataset_name,
            mode=payload.mode,
            split=payload.split,
            eval_kind=payload.eval_kind,
            variant=payload.variant,
            force_reindex=payload.force_reindex,
            use_rerank=payload.use_rerank,
            use_graph=payload.use_graph,
            use_agent=payload.use_agent,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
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


@router.get(
    "/evaluation/runs/{run_id}/questions",
    response_model=list[EvaluationQuestionResultResponse],
)
def get_evaluation_run_questions(
    run_id: str,
    runner: EvaluationRunner = Depends(get_eval_runner),
) -> list[EvaluationQuestionResultResponse]:
    """Return per-question results for one stored evaluation run."""
    rows = runner.get_question_results(run_id)
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation run '{run_id}' not found or has no question results.",
        )
    return [_question_to_response(row) for row in rows]
