"""Pydantic schemas for direct vector/hybrid retrieval endpoint."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResultChunk(BaseModel):
    chunk_id: str
    repository_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    parent_class: str
    start_line: int
    end_line: int
    code: str
    retrieval_method: Literal["vector", "bm25", "hybrid"]
    methods: list[str]
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    vector_similarity: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: float
    rank: int


class SearchResponse(BaseModel):
    repository_id: str
    query: str
    mode: Literal["vector", "hybrid"]
    results: list[SearchResultChunk]
