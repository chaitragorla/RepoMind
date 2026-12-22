"""Benchmark dataset loader, retrieval evaluation runner, and SQLite persistence."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import tempfile
from typing import Literal, Optional
import uuid

from app.config import Settings
from app.database import get_db_connection
from app.evaluation.metrics import (
    ExpectedLabel,
    QuestionEvalDetail,
    ThresholdCalibrationPoint,
    aggregate_metrics,
    evaluate_question,
    evaluate_threshold_sweep,
)
from app.services.bm25_store import BM25Store
from app.services.embedder import Embedder, get_embedder
from app.services.git_ingestor import clone_repository_at_commit, discover_python_files
from app.services.parser import CodeChunk, PythonTreeSitterParser
from app.services.retriever import HybridRetriever, SearchMode
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

DEFAULT_DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    question: str
    expected: list[ExpectedLabel]


@dataclass(frozen=True)
class BenchmarkDataset:
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    positive_questions: list[BenchmarkQuestion]
    negative_questions: list[tuple[str, str]]


@dataclass(frozen=True)
class DatasetSummary:
    name: str
    repository_url: str
    commit_sha: str
    verified: bool
    description: str
    question_count: int
    negative_question_count: int


@dataclass(frozen=True)
class StoredEvaluationRun:
    id: str
    dataset_name: str
    repository_url: str
    commit_sha: str
    verified: bool
    search_mode: SearchMode
    dataset_size: int
    recall_at_5: float
    mrr: float
    details: dict[str, object]
    created_at: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def eval_repo_id_for_dataset(dataset: BenchmarkDataset) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", dataset.name)
    return f"eval_{safe_name}_{dataset.commit_sha[:8]}"


def load_dataset_from_path(path: Path) -> BenchmarkDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    positives = [
        BenchmarkQuestion(
            id=str(item["id"]),
            question=str(item["question"]),
            expected=[
                ExpectedLabel(
                    file_path=str(lbl["file_path"]),
                    symbol_name=str(lbl["symbol_name"]),
                )
                for lbl in item["expected"]
            ],
        )
        for item in raw.get("positive_questions", [])
    ]
    negatives = [
        (str(item["id"]), str(item["question"]))
        for item in raw.get("negative_questions", [])
    ]
    return BenchmarkDataset(
        name=str(raw["name"]),
        repository_url=str(raw["repository_url"]),
        commit_sha=str(raw["commit_sha"]),
        verified=bool(raw.get("verified", False)),
        description=str(raw.get("description", "")),
        positive_questions=positives,
        negative_questions=negatives,
    )


class EvaluationRunner:
    """Runs vector-only vs hybrid retrieval benchmarks and persists results to SQLite."""

    def __init__(
        self,
        settings: Settings,
        *,
        datasets_dir: Path = DEFAULT_DATASETS_DIR,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
    ) -> None:
        self.settings = settings
        self.datasets_dir = datasets_dir
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_store = bm25_store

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
            summaries.append(
                DatasetSummary(
                    name=ds.name,
                    repository_url=ds.repository_url,
                    commit_sha=ds.commit_sha,
                    verified=ds.verified,
                    description=ds.description,
                    question_count=len(ds.positive_questions),
                    negative_question_count=len(ds.negative_questions),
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
            for f in discovery.files:
                if not parser.supports_file(f.relative_path):
                    continue
                try:
                    src = f.absolute_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                all_chunks.extend(
                    parser.parse_file(eval_repo_id, f.relative_path, src).chunks
                )

            embeddings = self.embedder.embed_documents([c.embedding_text for c in all_chunks])
            self.vector_store.replace_repository_chunks(eval_repo_id, all_chunks, embeddings)
            self.bm25_store.replace_repository_chunks(eval_repo_id, all_chunks)
            return eval_repo_id
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _run_single_mode(
        self,
        dataset: BenchmarkDataset,
        eval_repo_id: str,
        mode: SearchMode,
    ) -> tuple[StoredEvaluationRun, list[float], list[float]]:
        retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            rrf_k=self.settings.rrf_k,
            default_top_k=5,
        )

        question_details: list[QuestionEvalDetail] = []
        pos_max_vectors: list[float] = []
        for q in dataset.positive_questions:
            hits = retriever.retrieve(eval_repo_id, q.question, mode=mode, top_k=5)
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

        recall_at_5, mrr = aggregate_metrics(question_details)

        # Negative questions are kept strictly out of Recall@5 and MRR; used for calibration only.
        neg_max_vectors: list[float] = []
        neg_details: list[dict[str, object]] = []
        for neg_id, neg_q in dataset.negative_questions:
            neg_hits = retriever.retrieve(eval_repo_id, neg_q, mode=mode, top_k=5)
            max_vec = max(
                (h.vector_similarity for h in neg_hits if h.vector_similarity is not None),
                default=None,
            )
            max_bm25 = max(
                (h.bm25_score for h in neg_hits if h.bm25_score is not None),
                default=None,
            )
            if max_vec is not None:
                neg_max_vectors.append(max_vec)
            neg_details.append(
                {
                    "id": neg_id,
                    "question": neg_q,
                    "max_vector_similarity": max_vec,
                    "max_bm25_score": max_bm25,
                }
            )

        calibration_points: list[ThresholdCalibrationPoint] = []
        if pos_max_vectors and neg_max_vectors:
            calibration_points = evaluate_threshold_sweep(pos_max_vectors, neg_max_vectors)

        details_payload: dict[str, object] = {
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

        run_id = str(uuid.uuid4())
        created_at = _utc_now()
        with get_db_connection(self.settings.sqlite_db_path) as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    id, dataset_name, repository_url, commit_sha, verified,
                    search_mode, dataset_size, recall_at_5, mrr, details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    dataset.name,
                    dataset.repository_url,
                    dataset.commit_sha,
                    1 if dataset.verified else 0,
                    mode,
                    len(dataset.positive_questions),
                    recall_at_5,
                    mrr,
                    json.dumps(details_payload),
                    created_at,
                ),
            )

        stored = StoredEvaluationRun(
            id=run_id,
            dataset_name=dataset.name,
            repository_url=dataset.repository_url,
            commit_sha=dataset.commit_sha,
            verified=dataset.verified,
            search_mode=mode,
            dataset_size=len(dataset.positive_questions),
            recall_at_5=recall_at_5,
            mrr=mrr,
            details=details_payload,
            created_at=created_at,
        )
        return stored, pos_max_vectors, neg_max_vectors

    def run_evaluation(
        self,
        dataset_name: str,
        *,
        mode: Literal["vector", "hybrid", "both"] = "both",
        force_reindex: bool = False,
        clone_source_override: Optional[str] = None,
    ) -> list[StoredEvaluationRun]:
        """Run retrieval evaluation for vector, hybrid, or both modes and store in SQLite."""
        dataset = self.load_dataset(dataset_name)
        eval_repo_id = self._ensure_dataset_indexed(
            dataset,
            force_reindex=force_reindex,
            clone_source_override=clone_source_override,
        )

        modes: list[SearchMode] = ["vector", "hybrid"] if mode == "both" else [mode]
        runs: list[StoredEvaluationRun] = []
        for m in modes:
            run_record, _, _ = self._run_single_mode(dataset, eval_repo_id, m)
            runs.append(run_record)
        return runs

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
        return [
            StoredEvaluationRun(
                id=row["id"],
                dataset_name=row["dataset_name"],
                repository_url=row["repository_url"],
                commit_sha=row["commit_sha"],
                verified=bool(row["verified"]),
                search_mode=row["search_mode"],
                dataset_size=int(row["dataset_size"]),
                recall_at_5=float(row["recall_at_5"]),
                mrr=float(row["mrr"]),
                details=json.loads(row["details_json"] or "{}"),
                created_at=row["created_at"],
            )
            for row in rows
        ]
