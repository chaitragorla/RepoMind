"""Benchmark dataset loading, evaluation runners, and SQLite persistence."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Literal, Optional, Sequence
import uuid

from app.config import Settings
from app.database import get_db_connection
from app.evaluation.judge import UsageAwareLLM, judge_answer
from app.evaluation.metrics import (
    CitationEval,
    ExpectedLabel,
    QuestionEvalDetail,
    ThresholdCalibrationPoint,
    aggregate_metrics,
    evaluate_citations,
    evaluate_question,
    evaluate_threshold_sweep,
)
from app.services.agent import AgentService
from app.services.bm25_store import BM25Store
from app.services.code_graph import GraphExpander, GraphStore, build_code_graph
from app.services.embedder import Embedder, get_embedder
from app.services.gemini_client import LLMGenerator, LLMUsage
from app.services.git_ingestor import clone_repository_at_commit, discover_python_files
from app.services.parser import CodeChunk, PythonTreeSitterParser
from app.services.rag_service import RAGService, passes_evidence_threshold
from app.services.reranker import Reranker
from app.services.retriever import HybridRetriever, RetrievedChunk, SearchMode
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

DEFAULT_DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

EvalKind = Literal["retrieval", "answer"]
DatasetSplit = Literal["dev", "holdout", "all"]


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    question: str
    expected: list[ExpectedLabel]
    split: str = "dev"
    answer_points: list[str] | None = None


@dataclass(frozen=True)
class BenchmarkNegative:
    id: str
    question: str
    split: str = "dev"


@dataclass(frozen=True)
class BenchmarkDataset:
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    positive_questions: list[BenchmarkQuestion]
    negative_questions: list[BenchmarkNegative]


@dataclass(frozen=True)
class DatasetSummary:
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    question_count: int
    negative_question_count: int
    dev_question_count: int
    holdout_question_count: int


@dataclass(frozen=True)
class StoredEvaluationRun:
    id: str
    dataset_name: str
    repository_url: str
    commit_sha: str
    verified: bool
    search_mode: SearchMode
    eval_kind: str
    variant: str
    split: str
    dataset_size: int
    recall_at_5: float
    mrr: float
    answer_correctness: Optional[float]
    citation_precision: Optional[float]
    citation_recall: Optional[float]
    citation_f1: Optional[float]
    abstain_accuracy: Optional[float]
    latency_avg_ms: Optional[float]
    latency_p95_ms: Optional[float]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    estimated_cost_usd: Optional[float]
    config: dict[str, object]
    judge_model: Optional[str]
    details: dict[str, object]
    created_at: str


@dataclass(frozen=True)
class StoredQuestionResult:
    id: str
    run_id: str
    question_id: str
    question: str
    split: str
    kind: str
    hit_at_5: Optional[float]
    reciprocal_rank: Optional[float]
    matched_rank: Optional[int]
    answer_correctness: Optional[float]
    citation_precision: Optional[float]
    citation_recall: Optional[float]
    citation_f1: Optional[float]
    abstained: Optional[int]
    max_vector_similarity: Optional[float]
    max_bm25_score: Optional[float]
    latency_ms: Optional[float]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    estimated_cost_usd: Optional[float]
    error: Optional[str]
    details: dict[str, object]
    created_at: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_mapping(row: object) -> dict[str, object]:
    return {str(key): row[key] for key in row.keys()}  # type: ignore[attr-defined]


def eval_repo_id_for_dataset(dataset: BenchmarkDataset) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", dataset.name)
    return f"eval_{safe_name}_{dataset.commit_sha[:8]}"


def _parse_expected_label(raw: object) -> ExpectedLabel:
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid expected label: {raw!r}")
    start = raw.get("start_line")
    end = raw.get("end_line")
    return ExpectedLabel(
        file_path=str(raw["file_path"]),
        symbol_name=str(raw["symbol_name"]),
        symbol_type=str(raw.get("symbol_type", "")),
        parent_class=str(raw.get("parent_class", "")),
        start_line=int(start) if isinstance(start, (int, float)) else None,
        end_line=int(end) if isinstance(end, (int, float)) else None,
    )


def load_dataset_from_path(path: Path) -> BenchmarkDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    positives = [
        BenchmarkQuestion(
            id=str(item["id"]),
            question=str(item["question"]),
            expected=[_parse_expected_label(lbl) for lbl in item.get("expected", [])],
            split=str(item.get("split", "dev")),
            answer_points=[str(p) for p in item.get("answer_points", [])] or None,
        )
        for item in raw.get("positive_questions", [])
    ]
    negatives: list[BenchmarkNegative] = []
    for item in raw.get("negative_questions", []):
        if isinstance(item, dict):
            negatives.append(
                BenchmarkNegative(
                    id=str(item["id"]),
                    question=str(item["question"]),
                    split=str(item.get("split", "dev")),
                )
            )
        else:
            negatives.append(BenchmarkNegative(id=str(item[0]), question=str(item[1])))
    return BenchmarkDataset(
        name=str(raw["name"]),
        repository_url=str(raw["repository_url"]),
        commit_sha=str(raw["commit_sha"]),
        verified=bool(raw.get("verified", False)),
        description=str(raw.get("description", "")),
        positive_questions=positives,
        negative_questions=negatives,
    )


def _filter_by_split(items: Sequence[object], split: DatasetSplit) -> list:
    if split == "all":
        return list(items)
    return [item for item in items if getattr(item, "split", "dev") == split]


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (percentile / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return float(ordered[low] * (1 - frac) + ordered[high] * frac)


def _usage_totals(usages: Sequence[LLMUsage]) -> tuple[int, int, int, int]:
    prompt = sum(u.prompt_tokens or 0 for u in usages)
    completion = sum(u.completion_tokens or 0 for u in usages)
    total = sum(u.total_tokens or 0 for u in usages)
    missing = sum(
        1
        for u in usages
        if u.prompt_tokens is None and u.completion_tokens is None and u.total_tokens is None
    )
    return prompt, completion, total, missing


def _estimate_cost_usd(
    settings: Settings,
    prompt_tokens: int,
    completion_tokens: int,
) -> Optional[float]:
    if settings.gemini_input_cost_per_1m_tokens <= 0 and settings.gemini_output_cost_per_1m_tokens <= 0:
        return None
    return (
        prompt_tokens / 1_000_000 * settings.gemini_input_cost_per_1m_tokens
        + completion_tokens / 1_000_000 * settings.gemini_output_cost_per_1m_tokens
    )


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


class EvaluationRunner:
    """Runs retrieval/answer benchmarks and persists results to SQLite."""

    def __init__(
        self,
        settings: Settings,
        *,
        datasets_dir: Path = DEFAULT_DATASETS_DIR,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
        llm: Optional[LLMGenerator] = None,
        reranker: Optional[Reranker] = None,
        graph_store: Optional[GraphStore] = None,
    ) -> None:
        self.settings = settings
        self.datasets_dir = datasets_dir
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_store = bm25_store
        self._llm = llm
        self._reranker = reranker
        self._graph_store = graph_store or GraphStore(settings.graph_persist_dir)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(
                model_name=self.settings.embedding_model,
                device=self.settings.embedding_device,
            )
        return self._embedder

    @property
    def vector_store(self) -> ChromaVectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(self.settings.chroma_persist_dir)
        return self._vector_store

    @property
    def bm25_store(self) -> BM25Store:
        if self._bm25_store is None:
            self._bm25_store = BM25Store(self.settings.bm25_persist_dir)
        return self._bm25_store

    def list_datasets(self) -> list[DatasetSummary]:
        if not self.datasets_dir.exists():
            return []
        summaries: list[DatasetSummary] = []
        for path in sorted(self.datasets_dir.glob("*.json")):
            ds = load_dataset_from_path(path)
            dev_count = sum(1 for q in ds.positive_questions if q.split == "dev")
            holdout_count = sum(1 for q in ds.positive_questions if q.split == "holdout")
            summaries.append(
                DatasetSummary(
                    name=ds.name,
                    repository_url=ds.repository_url,
                    commit_sha=ds.commit_sha,
                    verified=ds.verified,
                    description=ds.description,
                    question_count=len(ds.positive_questions),
                    negative_question_count=len(ds.negative_questions),
                    dev_question_count=dev_count,
                    holdout_question_count=holdout_count,
                )
            )
        return summaries

    def load_dataset(self, name: str) -> BenchmarkDataset:
        if not self.datasets_dir.exists():
            raise FileNotFoundError(f"Evaluation dataset '{name}' not found.")
        for path in sorted(self.datasets_dir.glob("*.json")):
            ds = load_dataset_from_path(path)
            if ds.name == name:
                return ds
        raise FileNotFoundError(f"Evaluation dataset '{name}' not found.")

    def _ensure_dataset_indexed(
        self,
        dataset: BenchmarkDataset,
        *,
        force_reindex: bool = False,
        clone_source_override: Optional[str] = None,
    ) -> str:
        """Index the dataset repository at its exact commit SHA if not already indexed."""
        eval_repo_id = eval_repo_id_for_dataset(dataset)
        if not force_reindex and self.vector_store.get_repository_chunks(eval_repo_id):
            return eval_repo_id

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"repomind_eval_{dataset.commit_sha[:8]}_"))
        clone_dir = tmp_dir / "repo"
        try:
            clone_repository_at_commit(
                dataset.repository_url,
                dataset.commit_sha,
                clone_dir,
                timeout_seconds=self.settings.clone_timeout_seconds,
                max_size_bytes=self.settings.max_repo_size_bytes,
                clone_source_override=clone_source_override,
            )
            discovery = discover_python_files(
                clone_dir,
                max_file_size_bytes=self.settings.max_file_size_bytes,
                max_files=self.settings.max_files_indexed,
            )
            parser = PythonTreeSitterParser(
                max_chunk_lines=self.settings.chunk_max_lines,
                overlap_lines=self.settings.chunk_overlap_lines,
                max_chunk_chars=self.settings.chunk_max_chars,
            )
            all_chunks: list[CodeChunk] = []
            sources: dict[str, str] = {}
            for f in discovery.files:
                if not parser.supports_file(f.relative_path):
                    continue
                try:
                    src = f.absolute_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                sources[f.relative_path] = src
                all_chunks.extend(
                    parser.parse_file(eval_repo_id, f.relative_path, src).chunks
                )

            embeddings = self.embedder.embed_documents([c.embedding_text for c in all_chunks])
            self.vector_store.replace_repository_chunks(eval_repo_id, all_chunks, embeddings)
            self.bm25_store.replace_repository_chunks(eval_repo_id, all_chunks)
            graph = build_code_graph(eval_repo_id, all_chunks, sources)
            self._graph_store.save(graph)
            return eval_repo_id
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _make_retriever(self, *, use_rerank: bool = False, use_graph: bool = False) -> HybridRetriever:
        return HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            rrf_k=self.settings.rrf_k,
            default_top_k=5,
            reranker=self._reranker if use_rerank else None,
            rerank_top_n=self.settings.reranker_top_n,
            graph_expander=(
                GraphExpander(self._graph_store)
                if use_graph
                else None
            ),
            graph_candidate_k=self.settings.graph_candidate_k,
        )

    def _persist_run(
        self,
        dataset: BenchmarkDataset,
        *,
        mode: SearchMode,
        eval_kind: EvalKind,
        variant: str,
        split: DatasetSplit,
        dataset_size: int,
        recall_at_5: float,
        mrr: float,
        answer_correctness: Optional[float],
        citation_precision: Optional[float],
        citation_recall: Optional[float],
        citation_f1: Optional[float],
        abstain_accuracy: Optional[float],
        latencies_ms: Sequence[float],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        total_tokens: Optional[int],
        estimated_cost_usd: Optional[float],
        config: dict[str, object],
        judge_model: Optional[str],
        details: dict[str, object],
        question_results: Sequence[StoredQuestionResult],
    ) -> StoredEvaluationRun:
        run_id = str(uuid.uuid4())
        created_at = _utc_now()
        latency_avg = _mean(list(latencies_ms))
        latency_p95 = _percentile(list(latencies_ms), 95)
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    id, dataset_name, repository_url, commit_sha, verified,
                    search_mode, eval_kind, variant, split, dataset_size,
                    recall_at_5, mrr, answer_correctness,
                    citation_precision, citation_recall, citation_f1,
                    abstain_accuracy, latency_avg_ms, latency_p95_ms,
                    prompt_tokens, completion_tokens, total_tokens,
                    estimated_cost_usd, config_json, judge_model,
                    details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    dataset.name,
                    dataset.repository_url,
                    dataset.commit_sha,
                    1 if dataset.verified else 0,
                    mode,
                    eval_kind,
                    variant,
                    split,
                    dataset_size,
                    recall_at_5,
                    mrr,
                    answer_correctness,
                    citation_precision,
                    citation_recall,
                    citation_f1,
                    abstain_accuracy,
                    latency_avg,
                    latency_p95,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    estimated_cost_usd,
                    json.dumps(config),
                    judge_model,
                    json.dumps(details),
                    created_at,
                ),
            )
            for qr in question_results:
                # question_results are constructed with a placeholder run_id; bind the real one.
                conn.execute(
                    """
                    INSERT INTO evaluation_question_results (
                        id, run_id, question_id, question, split, kind,
                        hit_at_5, reciprocal_rank, matched_rank, answer_correctness,
                        citation_precision, citation_recall, citation_f1, abstained,
                        max_vector_similarity, max_bm25_score, latency_ms,
                        prompt_tokens, completion_tokens, total_tokens,
                        estimated_cost_usd, error, details_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qr.id,
                        run_id,
                        qr.question_id,
                        qr.question,
                        qr.split,
                        qr.kind,
                        qr.hit_at_5,
                        qr.reciprocal_rank,
                        qr.matched_rank,
                        qr.answer_correctness,
                        qr.citation_precision,
                        qr.citation_recall,
                        qr.citation_f1,
                        qr.abstained,
                        qr.max_vector_similarity,
                        qr.max_bm25_score,
                        qr.latency_ms,
                        qr.prompt_tokens,
                        qr.completion_tokens,
                        qr.total_tokens,
                        qr.estimated_cost_usd,
                        qr.error,
                        json.dumps(qr.details),
                        created_at,
                    ),
                )

        return StoredEvaluationRun(
            id=run_id,
            dataset_name=dataset.name,
            repository_url=dataset.repository_url,
            commit_sha=dataset.commit_sha,
            verified=dataset.verified,
            search_mode=mode,
            eval_kind=eval_kind,
            variant=variant,
            split=split,
            dataset_size=dataset_size,
            recall_at_5=recall_at_5,
            mrr=mrr,
            answer_correctness=answer_correctness,
            citation_precision=citation_precision,
            citation_recall=citation_recall,
            citation_f1=citation_f1,
            abstain_accuracy=abstain_accuracy,
            latency_avg_ms=latency_avg,
            latency_p95_ms=latency_p95,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
            config=config,
            judge_model=judge_model,
            details=details,
            created_at=created_at,
        )

    def _run_retrieval_mode(
        self,
        dataset: BenchmarkDataset,
        eval_repo_id: str,
        mode: SearchMode,
        *,
        split: DatasetSplit,
        variant: str,
        use_rerank: bool = False,
        use_graph: bool = False,
    ) -> StoredEvaluationRun:
        retriever = self._make_retriever(use_rerank=use_rerank, use_graph=use_graph)
        positives = _filter_by_split(dataset.positive_questions, split)
        negatives = _filter_by_split(dataset.negative_questions, split)

        question_details: list[QuestionEvalDetail] = []
        question_results: list[StoredQuestionResult] = []
        latencies: list[float] = []
        pos_max_vectors: list[float] = []

        for q in positives:
            start = time.perf_counter()
            hits = retriever.retrieve(eval_repo_id, q.question, mode=mode, top_k=5)
            latency_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(latency_ms)
            detail = evaluate_question(
                question_id=q.id,
                question=q.question,
                retrieved_chunks=hits,
                expected_labels=q.expected,
                k=5,
            )
            question_details.append(detail)
            if detail.max_vector_similarity is not None:
                pos_max_vectors.append(detail.max_vector_similarity)
            question_results.append(
                StoredQuestionResult(
                    id=str(uuid.uuid4()),
                    run_id="",
                    question_id=q.id,
                    question=q.question,
                    split=q.split,
                    kind="positive",
                    hit_at_5=detail.hit_at_5,
                    reciprocal_rank=detail.reciprocal_rank,
                    matched_rank=detail.matched_rank,
                    answer_correctness=None,
                    citation_precision=None,
                    citation_recall=None,
                    citation_f1=None,
                    abstained=None,
                    max_vector_similarity=detail.max_vector_similarity,
                    max_bm25_score=detail.max_bm25_score,
                    latency_ms=latency_ms,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    estimated_cost_usd=None,
                    error=None,
                    details={"top_results": detail.top_results},
                    created_at="",
                )
            )

        recall_at_5, mrr = aggregate_metrics(question_details)

        neg_max_vectors: list[float] = []
        neg_details: list[dict[str, object]] = []
        for neg in negatives:
            start = time.perf_counter()
            neg_hits = retriever.retrieve(eval_repo_id, neg.question, mode=mode, top_k=5)
            latency_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(latency_ms)
            max_vec = max(
                (h.vector_similarity for h in neg_hits if h.vector_similarity is not None),
                default=None,
            )
            max_bm25 = max(
                (h.bm25_score for h in neg_hits if h.bm25_score is not None),
                default=None,
            )
            would_abstain = not passes_evidence_threshold(
                neg_hits,
                vector_threshold=self.settings.evidence_vector_threshold,
                bm25_threshold=self.settings.evidence_bm25_threshold,
            )
            if max_vec is not None:
                neg_max_vectors.append(max_vec)
            neg_details.append(
                {
                    "id": neg.id,
                    "question": neg.question,
                    "max_vector_similarity": max_vec,
                    "max_bm25_score": max_bm25,
                    "would_abstain": would_abstain,
                }
            )
            question_results.append(
                StoredQuestionResult(
                    id=str(uuid.uuid4()),
                    run_id="",
                    question_id=neg.id,
                    question=neg.question,
                    split=neg.split,
                    kind="negative",
                    hit_at_5=None,
                    reciprocal_rank=None,
                    matched_rank=None,
                    answer_correctness=None,
                    citation_precision=None,
                    citation_recall=None,
                    citation_f1=None,
                    abstained=1 if would_abstain else 0,
                    max_vector_similarity=max_vec,
                    max_bm25_score=max_bm25,
                    latency_ms=latency_ms,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    estimated_cost_usd=None,
                    error=None,
                    details={"would_abstain": would_abstain},
                    created_at="",
                )
            )

        calibration_points: list[ThresholdCalibrationPoint] = []
        if pos_max_vectors and neg_max_vectors:
            calibration_points = evaluate_threshold_sweep(pos_max_vectors, neg_max_vectors)

        details_payload: dict[str, object] = {
            "split": split,
            "eval_kind": "retrieval",
            "variant": variant,
            "misses": [
                {
                    "id": d.question_id,
                    "question": d.question,
                    "top_results": d.top_results,
                }
                for d in question_details
                if d.hit_at_5 == 0.0
            ],
            "calibration": [
                {
                    "vector_threshold": p.vector_threshold,
                    "positive_pass_rate": round(p.positive_pass_rate, 4),
                    "negative_abstain_rate": round(p.negative_abstain_rate, 4),
                    "balanced_accuracy": round(p.balanced_accuracy, 4),
                }
                for p in calibration_points
            ],
            "negative_samples": neg_details,
        }
        config = {
            "rrf_k": self.settings.rrf_k,
            "top_k": 5,
            "embedding_model": self.settings.embedding_model,
            "evidence_vector_threshold": self.settings.evidence_vector_threshold,
            "evidence_bm25_threshold": self.settings.evidence_bm25_threshold,
        }
        return self._persist_run(
            dataset,
            mode=mode,
            eval_kind="retrieval",
            variant=variant,
            split=split,
            dataset_size=len(positives),
            recall_at_5=recall_at_5,
            mrr=mrr,
            answer_correctness=None,
            citation_precision=None,
            citation_recall=None,
            citation_f1=None,
            abstain_accuracy=None,
            latencies_ms=latencies,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            estimated_cost_usd=None,
            config=config,
            judge_model=None,
            details=details_payload,
            question_results=question_results,
        )

    def _run_answer_mode(
        self,
        dataset: BenchmarkDataset,
        eval_repo_id: str,
        mode: SearchMode,
        *,
        split: DatasetSplit,
        variant: str,
        use_rerank: bool = False,
        use_graph: bool = False,
        use_agent: bool = False,
    ) -> StoredEvaluationRun:
        if self._llm is None:
            raise ValueError("An LLM is required for answer evaluation.")
        llm = self._llm
        judge_llm: UsageAwareLLM = llm  # type: ignore[assignment]

        retriever = self._make_retriever(use_rerank=use_rerank, use_graph=use_graph)
        rag = RAGService(
            retriever=retriever,
            llm=llm,
            vector_threshold=self.settings.evidence_vector_threshold,
            bm25_threshold=self.settings.evidence_bm25_threshold,
            max_context_chars=self.settings.max_context_chars,
        )
        agent = (
            AgentService(
                llm=llm,
                retriever=retriever,
                vector_store=self.vector_store,
                bm25_store=self.bm25_store,
                graph_store=self._graph_store,
                max_steps=self.settings.agent_max_steps,
            )
            if use_agent
            else None
        )

        def _ask(question: str, usage: list[LLMUsage]):
            if agent is not None:
                result = agent.answer_question(
                    eval_repo_id,
                    question,
                    mode=mode,
                    usage_out=usage,
                )
                result.standalone_query = question  # type: ignore[attr-defined]
                return result
            return rag.answer_question(
                eval_repo_id,
                question,
                mode=mode,
                usage_out=usage,
            )

        positives = _filter_by_split(dataset.positive_questions, split)
        negatives = _filter_by_split(dataset.negative_questions, split)

        question_results: list[StoredQuestionResult] = []
        latencies: list[float] = []
        all_usages: list[LLMUsage] = []
        question_details: list[QuestionEvalDetail] = []
        answer_scores: list[float] = []
        citation_precisions: list[float] = []
        citation_recalls: list[float] = []
        citation_f1s: list[float] = []
        judge_errors: list[str] = []
        positive_abstentions = 0

        for q in positives:
            start = time.perf_counter()
            usage: list[LLMUsage] = []
            answer_start = time.perf_counter()
            try:
                rag_answer = _ask(q.question, usage)
            except Exception as exc:  # noqa: BLE001 - record per-question failures
                latency_ms = (time.perf_counter() - start) * 1000.0
                latencies.append(latency_ms)
                question_results.append(
                    StoredQuestionResult(
                        id=str(uuid.uuid4()),
                        run_id="",
                        question_id=q.id,
                        question=q.question,
                        split=q.split,
                        kind="positive",
                        hit_at_5=None,
                        reciprocal_rank=None,
                        matched_rank=None,
                        answer_correctness=None,
                        citation_precision=None,
                        citation_recall=None,
                        citation_f1=None,
                        abstained=None,
                        max_vector_similarity=None,
                        max_bm25_score=None,
                        latency_ms=latency_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        estimated_cost_usd=None,
                        error=f"{type(exc).__name__}: {exc}",
                        details={},
                        created_at="",
                    )
                )
                continue
            answer_ms = (time.perf_counter() - answer_start) * 1000.0

            retrieval_detail = evaluate_question(
                question_id=q.id,
                question=q.question,
                retrieved_chunks=rag_answer.retrieved_chunks,
                expected_labels=q.expected,
                k=5,
            )
            question_details.append(retrieval_detail)

            citation_eval = evaluate_citations(rag_answer.citations, q.expected)
            citation_precisions.append(citation_eval.citation_precision)
            citation_recalls.append(citation_eval.citation_recall)
            citation_f1s.append(citation_eval.citation_f1)

            judge_ms = 0.0
            judge_error: Optional[str] = None
            correctness: Optional[float] = None
            rationale = ""
            if rag_answer.abstained:
                correctness = 0.0
                rationale = "Assistant abstained on an answerable question."
                positive_abstentions += 1
            else:
                judge_start = time.perf_counter()
                judged = judge_answer(
                    judge_llm,
                    question=q.question,
                    answer_text=rag_answer.answer,
                    expected_labels=q.expected,
                    answer_points=q.answer_points or (),
                    abstained=False,
                )
                judge_ms = (time.perf_counter() - judge_start) * 1000.0
                correctness = judged.score
                rationale = judged.rationale
                judge_error = judged.error
                if judged.usage != LLMUsage():
                    usage.append(judged.usage)
                if judged.error:
                    judge_errors.append(f"{q.id}: {judged.error}")

            if correctness is not None:
                answer_scores.append(correctness)
            latency_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(latency_ms)
            all_usages.extend(usage)
            prompt, completion, total, _missing = _usage_totals(usage)
            question_results.append(
                StoredQuestionResult(
                    id=str(uuid.uuid4()),
                    run_id="",
                    question_id=q.id,
                    question=q.question,
                    split=q.split,
                    kind="positive",
                    hit_at_5=retrieval_detail.hit_at_5,
                    reciprocal_rank=retrieval_detail.reciprocal_rank,
                    matched_rank=retrieval_detail.matched_rank,
                    answer_correctness=correctness,
                    citation_precision=citation_eval.citation_precision,
                    citation_recall=citation_eval.citation_recall,
                    citation_f1=citation_eval.citation_f1,
                    abstained=1 if rag_answer.abstained else 0,
                    max_vector_similarity=retrieval_detail.max_vector_similarity,
                    max_bm25_score=retrieval_detail.max_bm25_score,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt or None,
                    completion_tokens=completion or None,
                    total_tokens=total or None,
                    estimated_cost_usd=None,
                    error=judge_error,
                    details={
                        "answer_ms": answer_ms,
                        "judge_ms": judge_ms,
                        "standalone_query": rag_answer.standalone_query,
                        "judge_rationale": rationale,
                        "citation_eval": {
                            "correct_citations": citation_eval.correct_citations,
                            "total_citations": citation_eval.total_citations,
                            "matched_label_count": citation_eval.matched_label_count,
                            "total_label_count": citation_eval.total_label_count,
                            "incorrect_citations": citation_eval.incorrect_citations,
                            "missed_labels": citation_eval.missed_labels,
                        },
                    },
                    created_at="",
                )
            )

        neg_abstain_correct = 0
        neg_count = 0
        for neg in negatives:
            start = time.perf_counter()
            usage: list[LLMUsage] = []
            try:
                rag_answer = _ask(neg.question, usage)
            except Exception as exc:  # noqa: BLE001
                latency_ms = (time.perf_counter() - start) * 1000.0
                latencies.append(latency_ms)
                question_results.append(
                    StoredQuestionResult(
                        id=str(uuid.uuid4()),
                        run_id="",
                        question_id=neg.id,
                        question=neg.question,
                        split=neg.split,
                        kind="negative",
                        hit_at_5=None,
                        reciprocal_rank=None,
                        matched_rank=None,
                        answer_correctness=None,
                        citation_precision=None,
                        citation_recall=None,
                        citation_f1=None,
                        abstained=None,
                        max_vector_similarity=None,
                        max_bm25_score=None,
                        latency_ms=latency_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        estimated_cost_usd=None,
                        error=f"{type(exc).__name__}: {exc}",
                        details={},
                        created_at="",
                    )
                )
                continue
            latency_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(latency_ms)
            all_usages.extend(usage)
            neg_count += 1
            if rag_answer.abstained:
                neg_abstain_correct += 1
            prompt, completion, total, _missing = _usage_totals(usage)
            question_results.append(
                StoredQuestionResult(
                    id=str(uuid.uuid4()),
                    run_id="",
                    question_id=neg.id,
                    question=neg.question,
                    split=neg.split,
                    kind="negative",
                    hit_at_5=None,
                    reciprocal_rank=None,
                    matched_rank=None,
                    answer_correctness=None,
                    citation_precision=None,
                    citation_recall=None,
                    citation_f1=None,
                    abstained=1 if rag_answer.abstained else 0,
                    max_vector_similarity=None,
                    max_bm25_score=None,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt or None,
                    completion_tokens=completion or None,
                    total_tokens=total or None,
                    estimated_cost_usd=None,
                    error=None,
                    details={
                        "correct_abstention": rag_answer.abstained,
                        "standalone_query": rag_answer.standalone_query,
                    },
                    created_at="",
                )
            )

        recall_at_5, mrr = aggregate_metrics(question_details)
        prompt_tokens, completion_tokens, total_tokens, missing_usage = _usage_totals(all_usages)
        cost = _estimate_cost_usd(self.settings, prompt_tokens, completion_tokens)
        judge_model = getattr(llm, "model", None) or self.settings.eval_judge_model or self.settings.gemini_model
        abstain_accuracy = (neg_abstain_correct / neg_count) if neg_count else None

        details_payload: dict[str, object] = {
            "split": split,
            "eval_kind": "answer",
            "variant": variant,
            "positive_abstentions": positive_abstentions,
            "positive_count": len(positives),
            "negative_count": neg_count,
            "judged_count": len(answer_scores),
            "judge_errors": judge_errors,
            "usage_missing_calls": missing_usage,
            "misses": [
                {
                    "id": d.question_id,
                    "question": d.question,
                    "top_results": d.top_results,
                }
                for d in question_details
                if d.hit_at_5 == 0.0
            ],
        }
        config = {
            "rrf_k": self.settings.rrf_k,
            "top_k": 5,
            "embedding_model": self.settings.embedding_model,
            "gemini_model": self.settings.gemini_model,
            "judge_model": judge_model,
            "max_context_chars": self.settings.max_context_chars,
            "evidence_vector_threshold": self.settings.evidence_vector_threshold,
            "evidence_bm25_threshold": self.settings.evidence_bm25_threshold,
            "gemini_input_cost_per_1m_tokens": self.settings.gemini_input_cost_per_1m_tokens,
            "gemini_output_cost_per_1m_tokens": self.settings.gemini_output_cost_per_1m_tokens,
        }
        return self._persist_run(
            dataset,
            mode=mode,
            eval_kind="answer",
            variant=variant,
            split=split,
            dataset_size=len(positives),
            recall_at_5=recall_at_5,
            mrr=mrr,
            answer_correctness=_mean(answer_scores),
            citation_precision=_mean(citation_precisions),
            citation_recall=_mean(citation_recalls),
            citation_f1=_mean(citation_f1s),
            abstain_accuracy=abstain_accuracy,
            latencies_ms=latencies,
            prompt_tokens=prompt_tokens or None,
            completion_tokens=completion_tokens or None,
            total_tokens=total_tokens or None,
            estimated_cost_usd=cost,
            config=config,
            judge_model=judge_model,
            details=details_payload,
            question_results=question_results,
        )

    def run_evaluation(
        self,
        dataset_name: str,
        *,
        mode: Literal["vector", "hybrid", "both"] = "both",
        split: DatasetSplit = "dev",
        eval_kind: EvalKind = "retrieval",
        variant: str = "baseline",
        force_reindex: bool = False,
        clone_source_override: Optional[str] = None,
        use_rerank: bool = False,
        use_graph: bool = False,
        use_agent: bool = False,
    ) -> list[StoredEvaluationRun]:
        """Run evaluation for a dataset/split/kind and store results in SQLite."""
        dataset = self.load_dataset(dataset_name)
        eval_repo_id = self._ensure_dataset_indexed(
            dataset,
            force_reindex=force_reindex,
            clone_source_override=clone_source_override,
        )

        if eval_kind == "answer":
            modes: list[SearchMode] = [mode] if mode in ("vector", "hybrid") else ["hybrid"]
            return [
                self._run_answer_mode(
                    dataset,
                    eval_repo_id,
                    m,
                    split=split,
                    variant=variant,
                    use_rerank=use_rerank,
                    use_graph=use_graph,
                    use_agent=use_agent,
                )
                for m in modes
            ]

        modes = ["vector", "hybrid"] if mode == "both" else [mode]
        return [
            self._run_retrieval_mode(
                dataset,
                eval_repo_id,
                m,
                split=split,
                variant=variant,
                use_rerank=use_rerank,
                use_graph=use_graph,
            )
            for m in modes
        ]

    def get_history(self, limit: int = 50) -> list[StoredEvaluationRun]:
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM evaluation_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def get_question_results(self, run_id: str) -> list[StoredQuestionResult]:
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM evaluation_question_results
                WHERE run_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (run_id,),
            ).fetchall()
        return [self._row_to_question_result(row) for row in rows]

    @staticmethod
    def _row_to_run(row: object) -> StoredEvaluationRun:
        mapping = _row_mapping(row)
        return StoredEvaluationRun(
            id=str(mapping["id"]),
            dataset_name=str(mapping["dataset_name"]),
            repository_url=str(mapping["repository_url"]),
            commit_sha=str(mapping["commit_sha"]),
            verified=bool(mapping["verified"]),
            search_mode=str(mapping["search_mode"]),  # type: ignore[arg-type]
            eval_kind=str(mapping.get("eval_kind", "retrieval")),
            variant=str(mapping.get("variant", "baseline")),
            split=str(mapping.get("split", "dev")),
            dataset_size=int(mapping["dataset_size"]),
            recall_at_5=float(mapping["recall_at_5"]),
            mrr=float(mapping["mrr"]),
            answer_correctness=mapping.get("answer_correctness"),
            citation_precision=mapping.get("citation_precision"),
            citation_recall=mapping.get("citation_recall"),
            citation_f1=mapping.get("citation_f1"),
            abstain_accuracy=mapping.get("abstain_accuracy"),
            latency_avg_ms=mapping.get("latency_avg_ms"),
            latency_p95_ms=mapping.get("latency_p95_ms"),
            prompt_tokens=mapping.get("prompt_tokens"),
            completion_tokens=mapping.get("completion_tokens"),
            total_tokens=mapping.get("total_tokens"),
            estimated_cost_usd=mapping.get("estimated_cost_usd"),
            config=json.loads(mapping.get("config_json") or "{}"),
            judge_model=mapping.get("judge_model"),
            details=json.loads(mapping.get("details_json") or "{}"),
            created_at=str(mapping["created_at"]),
        )

    @staticmethod
    def _row_to_question_result(row: object) -> StoredQuestionResult:
        mapping = _row_mapping(row)
        return StoredQuestionResult(
            id=str(mapping["id"]),
            run_id=str(mapping["run_id"]),
            question_id=str(mapping["question_id"]),
            question=str(mapping["question"]),
            split=str(mapping.get("split", "dev")),
            kind=str(mapping.get("kind", "positive")),
            hit_at_5=mapping.get("hit_at_5"),
            reciprocal_rank=mapping.get("reciprocal_rank"),
            matched_rank=mapping.get("matched_rank"),
            answer_correctness=mapping.get("answer_correctness"),
            citation_precision=mapping.get("citation_precision"),
            citation_recall=mapping.get("citation_recall"),
            citation_f1=mapping.get("citation_f1"),
            abstained=mapping.get("abstained"),
            max_vector_similarity=mapping.get("max_vector_similarity"),
            max_bm25_score=mapping.get("max_bm25_score"),
            latency_ms=mapping.get("latency_ms"),
            prompt_tokens=mapping.get("prompt_tokens"),
            completion_tokens=mapping.get("completion_tokens"),
            total_tokens=mapping.get("total_tokens"),
            estimated_cost_usd=mapping.get("estimated_cost_usd"),
            error=mapping.get("error"),
            details=json.loads(mapping.get("details_json") or "{}"),
            created_at=str(mapping["created_at"]),
        )
