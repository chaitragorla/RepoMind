"""Command-line evaluation runner: python -m app.evaluation.cli ..."""

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.database import init_db
from app.evaluation.runner import EvaluationRunner
from app.services.bm25_store import BM25Store
from app.services.embedder import get_embedder
from app.services.gemini_client import GoogleGeminiClient
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import ChromaVectorStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RepoMind evaluation benchmarks.")
    parser.add_argument("--dataset", required=True, help="Dataset name from app/evaluation/datasets")
    parser.add_argument("--mode", choices=["vector", "hybrid", "both"], default="both")
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--eval-kind", choices=["retrieval", "answer"], default="retrieval")
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--force-reindex", action="store_true")
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking")
    parser.add_argument("--graph", action="store_true", help="Enable graph-expanded retrieval")
    parser.add_argument("--agent", action="store_true", help="Use Gemini function-calling agent for answer eval")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    init_db(settings.sqlite_db_path)

    embedder = get_embedder(settings.embedding_model, settings.embedding_device)
    vector_store = ChromaVectorStore(settings.chroma_persist_dir)
    bm25_store = BM25Store(settings.bm25_persist_dir)
    llm = None
    if args.eval_kind == "answer":
        llm = GoogleGeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_seconds=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
        )

    runner = EvaluationRunner(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        llm=llm,
        reranker=(
            CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
            if args.rerank
            else None
        ),
    )
    runs = runner.run_evaluation(
        args.dataset,
        mode=args.mode,
        split=args.split,
        eval_kind=args.eval_kind,
        variant=args.variant,
        force_reindex=args.force_reindex,
        use_rerank=args.rerank,
        use_graph=args.graph,
        use_agent=args.agent,
    )
    payload = [
        {
            "id": run.id,
            "dataset": run.dataset_name,
            "mode": run.search_mode,
            "eval_kind": run.eval_kind,
            "variant": run.variant,
            "split": run.split,
            "dataset_size": run.dataset_size,
            "recall_at_5": run.recall_at_5,
            "mrr": run.mrr,
            "answer_correctness": run.answer_correctness,
            "citation_precision": run.citation_precision,
            "citation_recall": run.citation_recall,
            "citation_f1": run.citation_f1,
            "abstain_accuracy": run.abstain_accuracy,
            "latency_avg_ms": run.latency_avg_ms,
            "latency_p95_ms": run.latency_p95_ms,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "total_tokens": run.total_tokens,
            "estimated_cost_usd": run.estimated_cost_usd,
            "judge_model": run.judge_model,
        }
        for run in runs
    ]
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
