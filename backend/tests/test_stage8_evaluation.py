"""Stage 8 tests: Recall@5, MRR with dedupe, pinned SHA checkout, calibration, and eval API."""

import json
import math
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import init_db
from app.evaluation.metrics import (
    ExpectedLabel,
    aggregate_metrics,
    dedupe_chunks_by_file_and_symbol,
    evaluate_question,
    evaluate_threshold_sweep,
)
from app.evaluation.runner import EvaluationRunner, load_dataset_from_path
from app.main import create_app
from app.services.git_ingestor import clone_repository_at_commit
from app.services.retriever import RetrievedChunk


def _chunk(
    cid: str,
    file_path: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
    rank: int,
    vec_sim: float = 0.8,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        repository_id="eval-repo",
        file_path=file_path,
        symbol_name=symbol_name,
        symbol_type="function",
        parent_class="",
        start_line=start_line,
        end_line=end_line,
        code="pass",
        retrieval_method="hybrid",
        methods=["vector", "bm25"],
        vector_rank=rank,
        bm25_rank=rank,
        vector_similarity=vec_sim,
        bm25_score=3.0,
        rrf_score=0.03 / rank,
        rank=rank,
    )


def test_recall_and_mrr_dedupe_by_file_and_symbol() -> None:
    # A large function occupies slots 1, 2, 3; expected target is at raw slot 4 -> deduped rank 2.
    chunks = [
        _chunk("c1", "big.py", "giant_fn", 1, 80, rank=1),
        _chunk("c2", "big.py", "giant_fn", 65, 145, rank=2),
        _chunk("c3", "big.py", "giant_fn", 130, 210, rank=3),
        _chunk("c4", "auth.py", "verify_token", 10, 25, rank=4),
        _chunk("c5", "other.py", "helper", 1, 10, rank=5),
    ]
    deduped = dedupe_chunks_by_file_and_symbol(chunks)
    assert [(c.file_path, c.symbol_name) for c in deduped] == [
        ("big.py", "giant_fn"),
        ("auth.py", "verify_token"),
        ("other.py", "helper"),
    ]

    # Wrong file with matching symbol name must NOT count as relevant
    wrong_file = evaluate_question(
        question_id="q_wrong_file",
        question="where is verify_token?",
        retrieved_chunks=chunks,
        expected_labels=[ExpectedLabel(file_path="routes.py", symbol_name="verify_token")],
    )
    assert wrong_file.hit_at_5 == 0.0
    assert wrong_file.reciprocal_rank == 0.0

    # Matching file + symbol at deduped rank 2 gives MRR = 0.5 (not 0.25)
    matched = evaluate_question(
        question_id="q_ok",
        question="where is verify_token?",
        retrieved_chunks=chunks,
        expected_labels=[
            ExpectedLabel(file_path="auth.py", symbol_name="verify_token"),
            ExpectedLabel(file_path="auth.py", symbol_name="decode_token"),
        ],
    )
    assert matched.hit_at_5 == 1.0
    assert matched.matched_rank == 2
    assert math.isclose(matched.reciprocal_rank, 0.5)

    recall, mrr = aggregate_metrics([wrong_file, matched])
    assert math.isclose(recall, 0.5)
    assert math.isclose(mrr, 0.25)


def test_threshold_sweep_metrics() -> None:
    points = evaluate_threshold_sweep(
        positive_max_vectors=[0.78, 0.72, 0.64],
        negative_max_vectors=[0.48, 0.53, 0.57],
        candidates=(0.55, 0.60, 0.75),
    )
    by_t = {p.vector_threshold: p for p in points}
    assert math.isclose(by_t[0.60].positive_pass_rate, 1.0)
    assert math.isclose(by_t[0.60].negative_abstain_rate, 1.0)
    assert math.isclose(by_t[0.60].balanced_accuracy, 1.0)


def test_clone_repository_at_pinned_commit_sha(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init"], cwd=upstream, check=True, capture_output=True, env=env)
    (upstream / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=upstream, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=upstream, check=True, capture_output=True, env=env)
    sha_v1 = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=upstream,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    (upstream / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=upstream, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "v2"], cwd=upstream, check=True, capture_output=True, env=env)

    checked_out = tmp_path / "checked_out"
    clone_repository_at_commit(
        "https://github.com/example/pinned",
        sha_v1,
        checked_out,
        timeout_seconds=20,
        max_size_bytes=5 * 1024 * 1024,
        clone_source_override=upstream.as_uri(),
    )
    assert (checked_out / "app.py").read_text(encoding="utf-8") == "VERSION = 1\n"


def test_shipped_pyjwt_benchmark_dataset_structure() -> None:
    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "app"
        / "evaluation"
        / "datasets"
        / "pyjwt_benchmark.json"
    )
    ds = load_dataset_from_path(dataset_path)
    assert ds.name == "pyjwt-pinned-v1"
    assert ds.repository_url == "https://github.com/jpadilla/pyjwt"
    assert len(ds.commit_sha) == 40
    assert ds.verified is False  # Must stay unverified until manual developer review
    assert len(ds.positive_questions) == 40
    assert len(ds.negative_questions) == 10


def test_evaluation_runner_and_api_endpoints_with_local_fixture(tmp_path: Path) -> None:
    repo_dir = tmp_path / "fixture_repo"
    repo_dir.mkdir()
    (repo_dir / "auth.py").write_text(
        "def verify_jwt_token(token: str) -> bool:\n"
        "    return token.startswith('Bearer ')\n\n"
        "def hash_password(pw: str) -> str:\n"
        "    return pw\n",
        encoding="utf-8",
    )
    (repo_dir / "routes.py").write_text(
        "def login_user(username: str) -> dict:\n"
        "    return {'user': username}\n\n"
        "def logout_user() -> bool:\n"
        "    return True\n",
        encoding="utf-8",
    )
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True, env=env)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True, env=env)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    dataset_json = {
        "name": "fixture-eval",
        "repository_url": "https://github.com/demo/fixture",
        "commit_sha": sha,
        "verified": False,
        "description": "Local fixture eval dataset",
        "positive_questions": [
            {
                "id": "p1",
                "question": "Which function verifies a JWT token?",
                "expected": [{"file_path": "auth.py", "symbol_name": "verify_jwt_token"}],
            },
            {
                "id": "p2",
                "question": "Where is user login handled?",
                "expected": [{"file_path": "routes.py", "symbol_name": "login_user"}],
            },
        ],
        "negative_questions": [
            {"id": "n1", "question": "How are Kubernetes Helm charts deployed?"}
        ],
    }
    (datasets_dir / "fixture.json").write_text(json.dumps(dataset_json), encoding="utf-8")

    settings = Settings(
        sqlite_db_path=tmp_path / "eval.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        embedding_device="cpu",
    )
    init_db(settings.sqlite_db_path)

    runner = EvaluationRunner(settings, datasets_dir=datasets_dir)
    runs = runner.run_evaluation(
        "fixture-eval",
        mode="both",
        clone_source_override=repo_dir.as_uri(),
    )
    assert len(runs) == 2
    assert {r.search_mode for r in runs} == {"vector", "hybrid"}
    # Negative question must NOT be included in dataset_size
    assert all(r.dataset_size == 2 for r in runs)
    assert all(0.0 <= r.recall_at_5 <= 1.0 for r in runs)
    assert all(0.0 <= r.mrr <= 1.0 for r in runs)

    # Verify API endpoints against the seeded dataset & SQLite history
    app = create_app(settings=settings)
    from app.api.evaluation import get_eval_runner

    app.dependency_overrides[get_eval_runner] = lambda: runner
    with TestClient(app) as client:
        ds_resp = client.get("/api/evaluation/datasets")
        assert ds_resp.status_code == 200
        assert ds_resp.json()[0]["name"] == "fixture-eval"
        assert ds_resp.json()[0]["question_count"] == 2
        assert ds_resp.json()[0]["negative_question_count"] == 1

        run_resp = client.post(
            "/api/evaluation/run",
            json={"dataset_name": "fixture-eval", "mode": "both"},
        )
        assert run_resp.status_code == 200
        assert len(run_resp.json()["runs"]) == 2

        hist_resp = client.get("/api/evaluation/history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) == 4
