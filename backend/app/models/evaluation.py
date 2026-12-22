"""Pydantic schemas for retrieval evaluation endpoints."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class DatasetSummaryResponse(BaseModel):
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    question_count: int
    negative_question_count: int
    dev_question_count: int = 0
    holdout_question_count: int = 0


class EvaluationRunRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=120)
    mode: Literal["vector", "hybrid", "both"] = "both"
    split: Literal["dev", "holdout", "all"] = "dev"
    eval_kind: Literal["retrieval", "answer"] = "retrieval"
    variant: str = Field(default="baseline", min_length=1, max_length=80)
    force_reindex: bool = False
    use_rerank: bool = False
    use_graph: bool = False
    use_agent: bool = False


class EvaluationRunResponse(BaseModel):
    id: str
    dataset_name: str
    repository_url: str
    commit_sha: str
    verified: bool
    search_mode: Literal["vector", "hybrid"]
    eval_kind: str = "retrieval"
    variant: str = "baseline"
    split: str = "dev"
    dataset_size: int
    recall_at_5: float
    mrr: float
    answer_correctness: Optional[float] = None
    citation_precision: Optional[float] = None
    citation_recall: Optional[float] = None
    citation_f1: Optional[float] = None
    abstain_accuracy: Optional[float] = None
    latency_avg_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    config: dict[str, object] = Field(default_factory=dict)
    judge_model: Optional[str] = None
    details: dict[str, object]
    created_at: str


class EvaluationQuestionResultResponse(BaseModel):
    id: str
    run_id: str
    question_id: str
    question: str
    split: str
    kind: str
    hit_at_5: Optional[float] = None
    reciprocal_rank: Optional[float] = None
    matched_rank: Optional[int] = None
    answer_correctness: Optional[float] = None
    citation_precision: Optional[float] = None
    citation_recall: Optional[float] = None
    citation_f1: Optional[float] = None
    abstained: Optional[int] = None
    max_vector_similarity: Optional[float] = None
    max_bm25_score: Optional[float] = None
    latency_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    error: Optional[str] = None
    details: dict[str, object] = Field(default_factory=dict)
    created_at: str


class EvaluationRunComparisonResponse(BaseModel):
    dataset_name: str
    runs: list[EvaluationRunResponse]
