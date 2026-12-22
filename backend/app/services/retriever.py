"""Hybrid retrieval combining ChromaDB vector search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Optional, Protocol, Sequence

from app.services.bm25_store import BM25SearchHit, BM25Store
from app.services.embedder import Embedder
from app.services.reranker import Reranker, build_rerank_passage
from app.services.vector_store import ChromaVectorStore, VectorSearchHit

SearchMode = Literal["vector", "hybrid"]


class GraphExpander(Protocol):
    """Optional graph expansion hook applied after RRF/rerank fusion."""

    def expand(
        self,
        repository_id: str,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        ...


@dataclass(frozen=True)
class RetrievedChunk:
    """Fused retrieval result carrying original code, citations, and per-method telemetry."""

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
    methods: list[str] = field(default_factory=list)
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    vector_similarity: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    rank: int = 0


def reciprocal_rank_fusion(
    vector_hits: Sequence[VectorSearchHit],
    bm25_hits: Sequence[BM25SearchHit],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse vector and BM25 ranked lists using Reciprocal Rank Fusion and deduplicate."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")

    merged: dict[str, dict[str, object]] = {}

    def _dedupe_key(
        chunk_id: str,
        file_path: str,
        symbol_name: str,
        start_line: int,
        end_line: int,
    ) -> str:
        if chunk_id:
            return chunk_id
        return f"{file_path}:{symbol_name}:{start_line}-{end_line}"

    for hit in vector_hits:
        key = _dedupe_key(
            hit.chunk_id,
            hit.file_path,
            hit.symbol_name,
            hit.start_line,
            hit.end_line,
        )
        entry = merged.setdefault(
            key,
            {
                "chunk_id": hit.chunk_id,
                "repository_id": hit.repository_id,
                "file_path": hit.file_path,
                "symbol_name": hit.symbol_name,
                "symbol_type": hit.symbol_type,
                "parent_class": hit.parent_class,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "code": hit.code,
                "methods": [],
                "vector_rank": None,
                "bm25_rank": None,
                "vector_similarity": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        if entry["vector_rank"] is None:
            entry["methods"].append("vector")  # type: ignore[attr-defined]
            entry["vector_rank"] = hit.rank
            entry["vector_similarity"] = hit.similarity
            entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (rrf_k + hit.rank))

    for hit in bm25_hits:
        key = _dedupe_key(
            hit.chunk_id,
            hit.file_path,
            hit.symbol_name,
            hit.start_line,
            hit.end_line,
        )
        entry = merged.setdefault(
            key,
            {
                "chunk_id": hit.chunk_id,
                "repository_id": hit.repository_id,
                "file_path": hit.file_path,
                "symbol_name": hit.symbol_name,
                "symbol_type": hit.symbol_type,
                "parent_class": hit.parent_class,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "code": hit.code,
                "methods": [],
                "vector_rank": None,
                "bm25_rank": None,
                "vector_similarity": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        if entry["bm25_rank"] is None:
            entry["methods"].append("bm25")  # type: ignore[attr-defined]
            entry["bm25_rank"] = hit.rank
            entry["bm25_score"] = hit.bm25_score
            entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (rrf_k + hit.rank))

    ordered = sorted(
        merged.values(),
        key=lambda item: (
            float(item["rrf_score"]),
            float(item["vector_similarity"]) if item["vector_similarity"] is not None else -1.0,
            float(item["bm25_score"]) if item["bm25_score"] is not None else -1e9,
            str(item["chunk_id"]),
        ),
        reverse=True,
    )

    results: list[RetrievedChunk] = []
    for final_rank, item in enumerate(ordered[:top_k], start=1):
        methods: list[str] = list(item["methods"])  # type: ignore[arg-type]
        if "vector" in methods and "bm25" in methods:
            method_label: Literal["vector", "bm25", "hybrid"] = "hybrid"
        elif "bm25" in methods:
            method_label = "bm25"
        else:
            method_label = "vector"

        results.append(
            RetrievedChunk(
                chunk_id=str(item["chunk_id"]),
                repository_id=str(item["repository_id"]),
                file_path=str(item["file_path"]),
                symbol_name=str(item["symbol_name"]),
                symbol_type=str(item["symbol_type"]),
                parent_class=str(item["parent_class"]),
                start_line=int(item["start_line"]),  # type: ignore[arg-type]
                end_line=int(item["end_line"]),  # type: ignore[arg-type]
                code=str(item["code"]),
                retrieval_method=method_label,
                methods=methods,
                vector_rank=item["vector_rank"],  # type: ignore[arg-type]
                bm25_rank=item["bm25_rank"],  # type: ignore[arg-type]
                vector_similarity=item["vector_similarity"],  # type: ignore[arg-type]
                bm25_score=item["bm25_score"],  # type: ignore[arg-type]
                rrf_score=float(item["rrf_score"]),
                rank=final_rank,
            )
        )

    return results


class HybridRetriever:
    """Executes vector-only or hybrid (vector + BM25 + RRF) retrieval for one repository."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: ChromaVectorStore,
        bm25_store: BM25Store,
        rrf_k: int = 60,
        default_top_k: int = 5,
        reranker: Optional[Reranker] = None,
        rerank_top_n: int = 20,
        graph_expander: Optional[GraphExpander] = None,
        graph_candidate_k: int = 20,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k
        self.default_top_k = default_top_k
        self.reranker = reranker
        self.rerank_top_n = max(rerank_top_n, default_top_k)
        self.graph_expander = graph_expander
        self.graph_candidate_k = max(graph_candidate_k, default_top_k)

    def _rerank(self, query: str, chunks: list[RetrievedChunk], *, top_k: int) -> list[RetrievedChunk]:
        """Rerank fused candidates with a cross-encoder when configured."""
        if self.reranker is None or not chunks:
            return chunks[:top_k]
        candidates = chunks[: self.rerank_top_n]
        pairs = [(query, build_rerank_passage(chunk)) for chunk in candidates]
        scores = self.reranker.score_pairs(pairs)
        scored = sorted(
            zip(candidates, scores),
            key=lambda item: (item[1], item[0].rrf_score, item[0].vector_similarity or -1.0),
            reverse=True,
        )
        return [
            replace(chunk, rerank_score=score, rank=rank)
            for rank, (chunk, score) in enumerate(scored[:top_k], start=1)
        ]

    def _finalize(
        self,
        repository_id: str,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        reranked = self._rerank(query, chunks, top_k=len(chunks))
        if self.graph_expander is not None:
            return self.graph_expander.expand(
                repository_id,
                query,
                reranked,
                top_k=top_k,
            )
        return reranked[:top_k]

    def retrieve(
        self,
        repository_id: str,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks for a repository using vector-only or hybrid RRF search."""
        cleaned = query.strip()
        if not cleaned:
            return []

        final_k = top_k if top_k is not None else self.default_top_k
        wants_extra_candidates = self.reranker is not None or self.graph_expander is not None
        candidate_k = (
            max(final_k * 4, self.rerank_top_n, self.graph_candidate_k)
            if wants_extra_candidates
            else (max(final_k * 4, 20) if mode == "hybrid" else final_k)
        )

        query_vec = self.embedder.embed_query(cleaned)
        vector_hits = self.vector_store.query_repository(
            repository_id,
            query_vec,
            top_k=candidate_k,
        )

        if mode == "vector":
            fused = reciprocal_rank_fusion(
                vector_hits,
                [],
                rrf_k=self.rrf_k,
                top_k=candidate_k,
            )
            return self._finalize(repository_id, cleaned, fused, top_k=final_k)

        bm25_hits = self.bm25_store.query_repository(
            repository_id,
            cleaned,
            top_k=candidate_k,
            fallback_chunks_loader=self.vector_store.get_repository_chunks,
        )
        fused = reciprocal_rank_fusion(
            vector_hits,
            bm25_hits,
            rrf_k=self.rrf_k,
            top_k=candidate_k,
        )
        return self._finalize(repository_id, cleaned, fused, top_k=final_k)
