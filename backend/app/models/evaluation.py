"""Pydantic schemas for retrieval evaluation endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class DatasetSummaryResponse(BaseModel):
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    question_count: int
    negative_question_count: int


class EvaluationRunRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=120)
    mode: Literal["vector", "hybrid", "both"] = "both"
    force_reindex: bool = False


class EvaluationRunResponse(BaseModel):
    id: str
    dataset_name: str
    repository_url: str
    commit_sha: str
    verified: bool
    search_mode: Literal["vector", "hybrid"]
    dataset_size: int
    recall_at_5: float
    mrr: float
    details: dict[str, object]
    created_at: str


class EvaluationRunComparisonResponse(BaseModel):
    dataset_name: str
    runs: list[EvaluationRunResponse]
