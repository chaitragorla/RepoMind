"""Retrieval evaluation metrics (Recall@5, MRR with file+symbol dedupe) and threshold calibration."""

from dataclasses import dataclass
from typing import Sequence

from app.services.retriever import RetrievedChunk


@dataclass(frozen=True)
class ExpectedLabel:
    file_path: str
    symbol_name: str


@dataclass(frozen=True)
class QuestionEvalDetail:
    question_id: str
    question: str
    hit_at_5: float
    reciprocal_rank: float
    matched_rank: int | None
    max_vector_similarity: float | None
    max_bm25_score: float | None
    top_results: list[tuple[str, str]]


@dataclass(frozen=True)
class ThresholdCalibrationPoint:
    vector_threshold: float
    positive_pass_rate: float
    negative_abstain_rate: float
    balanced_accuracy: float


def dedupe_chunks_by_file_and_symbol(
    chunks: Sequence[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Deduplicate retrieved chunks by (file_path, symbol_name) preserving first-seen rank."""
    seen: set[tuple[str, str]] = set()
    deduped: list[RetrievedChunk] = []
    for chunk in chunks:
        key = (chunk.file_path, chunk.symbol_name)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(chunk)
    return deduped


def _is_relevant_chunk(chunk: RetrievedChunk, expected: Sequence[ExpectedLabel]) -> bool:
    for label in expected:
        if chunk.file_path == label.file_path and chunk.symbol_name == label.symbol_name:
            return True
    return False


def evaluate_question(
    *,
    question_id: str,
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    expected_labels: Sequence[ExpectedLabel],
    k: int = 5,
) -> QuestionEvalDetail:
    """Compute Recall@k and Reciprocal Rank for one question after file+symbol dedupe."""
    deduped = dedupe_chunks_by_file_and_symbol(retrieved_chunks)[:k]

    matched_rank: int | None = None
    for rank, chunk in enumerate(deduped, start=1):
        if _is_relevant_chunk(chunk, expected_labels):
            matched_rank = rank
            break

    hit = 1.0 if matched_rank is not None else 0.0
    rr = (1.0 / matched_rank) if matched_rank is not None else 0.0

    max_vec = max(
        (c.vector_similarity for c in retrieved_chunks if c.vector_similarity is not None),
        default=None,
    )
    max_bm25 = max(
        (c.bm25_score for c in retrieved_chunks if c.bm25_score is not None),
        default=None,
    )

    return QuestionEvalDetail(
        question_id=question_id,
        question=question,
        hit_at_5=hit,
        reciprocal_rank=rr,
        matched_rank=matched_rank,
        max_vector_similarity=max_vec,
        max_bm25_score=max_bm25,
        top_results=[(c.file_path, c.symbol_name) for c in deduped],
    )


def aggregate_metrics(details: Sequence[QuestionEvalDetail]) -> tuple[float, float]:
    """Return (mean Recall@5, MRR) across positive questions."""
    if not details:
        return 0.0, 0.0
    n = len(details)
    recall_at_5 = sum(item.hit_at_5 for item in details) / n
    mrr = sum(item.reciprocal_rank for item in details) / n
    return recall_at_5, mrr


def evaluate_threshold_sweep(
    positive_max_vectors: Sequence[float],
    negative_max_vectors: Sequence[float],
    *,
    candidates: Sequence[float] = (0.55, 0.60, 0.62, 0.65, 0.66, 0.68, 0.70),
) -> list[ThresholdCalibrationPoint]:
    """Sweep raw cosine thresholds across positive and negative questions."""
    points: list[ThresholdCalibrationPoint] = []
    for threshold in candidates:
        pos_pass = (
            sum(1 for s in positive_max_vectors if s >= threshold) / len(positive_max_vectors)
            if positive_max_vectors
            else 0.0
        )
        neg_abstain = (
            sum(1 for s in negative_max_vectors if s < threshold) / len(negative_max_vectors)
            if negative_max_vectors
            else 0.0
        )
        points.append(
            ThresholdCalibrationPoint(
                vector_threshold=threshold,
                positive_pass_rate=pos_pass,
                negative_abstain_rate=neg_abstain,
                balanced_accuracy=(pos_pass + neg_abstain) / 2.0,
            )
        )
    return points
