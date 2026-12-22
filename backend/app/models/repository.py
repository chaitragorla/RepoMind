"""Pydantic schemas for repository ingestion, status, and management."""

from typing import Optional

from pydantic import BaseModel, Field


class RepositoryCreateRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=500, description="Public GitHub repository URL")


class IndexingJobResponse(BaseModel):
    id: str
    repository_id: str
    status: str
    progress: int
    stage: str
    total_files: int
    processed_files: int
    error_message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    created_at: str


class RepositoryResponse(BaseModel):
    id: str
    owner: str
    name: str
    url: str
    detected_language: str
    file_count: int
    function_count: int
    class_count: int
    chunk_count: int
    status: str
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    latest_job: Optional[IndexingJobResponse] = None


class RepositoryIndexAcceptedResponse(BaseModel):
    repository: RepositoryResponse
    job: IndexingJobResponse
    reindexed: bool


class DeleteRepositoryResponse(BaseModel):
    deleted: bool
    repository_id: str
    message: str
