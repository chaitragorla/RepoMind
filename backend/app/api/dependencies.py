"""Shared FastAPI dependencies and cached store accessors."""

from functools import lru_cache
from pathlib import Path

from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.services.bm25_store import BM25Store
from app.services.conversation_store import ConversationStore
from app.services.embedder import Embedder, get_embedder
from app.services.gemini_client import GoogleGeminiClient, LLMGenerator
from app.services.rag_service import RAGService
from app.services.reranker import CrossEncoderReranker, Reranker
from app.services.retriever import HybridRetriever
from app.services.vector_store import ChromaVectorStore


def get_request_settings(request: Request) -> Settings:
    """Resolve Settings bound to app.state if present, else cached global Settings."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


@lru_cache(maxsize=16)
def get_vector_store_for_dir(persist_dir: str) -> ChromaVectorStore:
    """Return a cached ChromaVectorStore keyed by resolved directory path."""
    return ChromaVectorStore(Path(persist_dir))


@lru_cache(maxsize=16)
def get_bm25_store_for_dir(persist_dir: str) -> BM25Store:
    """Return a cached BM25Store keyed by resolved directory path."""
    return BM25Store(Path(persist_dir))


def get_shared_embedder(settings: Settings = Depends(get_request_settings)) -> Embedder:
    return get_embedder(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
    )


def get_shared_vector_store(
    settings: Settings = Depends(get_request_settings),
) -> ChromaVectorStore:
    return get_vector_store_for_dir(str(settings.chroma_persist_dir.resolve()))


def get_shared_bm25_store(
    settings: Settings = Depends(get_request_settings),
) -> BM25Store:
    return get_bm25_store_for_dir(str(settings.bm25_persist_dir.resolve()))


def get_retriever(
    settings: Settings = Depends(get_request_settings),
    embedder: Embedder = Depends(get_shared_embedder),
    vector_store: ChromaVectorStore = Depends(get_shared_vector_store),
    bm25_store: BM25Store = Depends(get_shared_bm25_store),
) -> HybridRetriever:
    return HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        rrf_k=settings.rrf_k,
        default_top_k=settings.top_k_results,
    )


def get_conversation_store(
    settings: Settings = Depends(get_request_settings),
) -> ConversationStore:
    return ConversationStore(settings.sqlite_db_path)


def get_llm_generator(
    settings: Settings = Depends(get_request_settings),
) -> LLMGenerator:
    return GoogleGeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )


def get_reranker(
    settings: Settings = Depends(get_request_settings),
) -> Reranker:
    """Return a lazy cross-encoder reranker; model loads only when scoring."""
    return CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)


def get_rag_service(
    settings: Settings = Depends(get_request_settings),
    retriever: HybridRetriever = Depends(get_retriever),
    llm: LLMGenerator = Depends(get_llm_generator),
) -> RAGService:
    return RAGService(
        retriever=retriever,
        llm=llm,
        vector_threshold=settings.evidence_vector_threshold,
        bm25_threshold=settings.evidence_bm25_threshold,
        max_context_chars=settings.max_context_chars,
    )
