"""Pydantic schemas for conversations, messages, citations, and Q&A endpoints."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.models.search import SearchResultChunk


class CitationSchema(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    parent_class: str
    start_line: int
    end_line: int
    retrieval_method: Literal["vector", "bm25", "hybrid"]
    vector_similarity: Optional[float] = None
    bm25_score: Optional[float] = None


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=120)


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationSchema] = Field(default_factory=list)
    retrieved_chunks: list[SearchResultChunk] = Field(default_factory=list)
    created_at: str


class ConversationSummaryResponse(BaseModel):
    id: str
    repository_id: str
    title: str
    message_count: int = 0
    created_at: str
    updated_at: str


class ConversationDetailResponse(BaseModel):
    id: str
    repository_id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[MessageResponse] = Field(default_factory=list)


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = None
    mode: Literal["vector", "hybrid"] = "hybrid"


class AskQuestionResponse(BaseModel):
    conversation_id: str
    repository_id: str
    standalone_query: str
    abstained: bool
    user_message: MessageResponse
    assistant_message: MessageResponse
    citations: list[CitationSchema]
    retrieved_chunks: list[SearchResultChunk]
