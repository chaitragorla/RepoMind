"""Stage 5 tests: code-aware BM25 tokenization, RRF fusion, hybrid retrieval, and search API."""

import math
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.database import init_db
from app.main import create_app
from app.services import git_ingestor
from app.services.bm25_store import BM25SearchHit, BM25Store, tokenize_code
from app.services.embedder import get_embedder
from app.services.indexer import RepositoryIndexer
from app.services.parser.base import CodeChunk
from app.services.retriever import HybridRetriever, reciprocal_rank_fusion
from app.services.vector_store import ChromaVectorStore, VectorSearchHit


def _make_chunk(
    *,
    chunk_id: str,
    repo_id: str,
    file_path: str,
    symbol_name: str,
    code: str,
    start_line: int = 1,
    end_line: int = 4,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        repository_id=repo_id,
        file_path=file_path,
        symbol_name=symbol_name,
        symbol_type="function",
        parent_class="",
        start_line=start_line,
        end_line=end_line,
        code=code,
        embedding_text=f"File: {file_path}\nSymbol: {symbol_name}\n\n{code}",
    )


def test_tokenize_code_splits_snake_and_camel_while_keeping_full_identifier() -> None:
    snake_tokens = tokenize_code("get_current_user")
    assert "get_current_user" in snake_tokens
    assert all(part in snake_tokens for part in ("get", "current", "user"))

    camel_tokens = tokenize_code("getCurrentUser")
    assert "getcurrentuser" in camel_tokens
    assert all(part in camel_tokens for part in ("get", "current", "user"))

    acronym_tokens = tokenize_code("JWTAuthHandler")
    assert "jwtauthhandler" in acronym_tokens
    assert all(part in acronym_tokens for part in ("jwt", "auth", "handler"))

    path_tokens = tokenize_code("auth/jwt_tokens.py")
    assert all(part in path_tokens for part in ("auth", "jwt_tokens", "jwt", "tokens", "py"))


def test_bm25_store_persistence_isolation_rebuild_and_delete(tmp_path: Path) -> None:
    bm25_dir = tmp_path / "bm25"
    store = BM25Store(bm25_dir)

    chunks_a = [
        _make_chunk(
            chunk_id="a1",
            repo_id="repo-a",
            file_path="auth/users.py",
            symbol_name="get_current_user",
            code="def get_current_user(req):\n    return req.user",
        ),
        _make_chunk(
            chunk_id="a2",
            repo_id="repo-a",
            file_path="auth/tokens.py",
            symbol_name="issue_token",
            code="def issue_token(uid):\n    return f'tok-{uid}'",
        ),
        _make_chunk(
            chunk_id="a3",
            repo_id="repo-a",
            file_path="routes/login.py",
            symbol_name="login",
            code="def login():\n    return 'ok'",
        ),
        _make_chunk(
            chunk_id="a4",
            repo_id="repo-a",
            file_path="utils/hash.py",
            symbol_name="hash_pw",
            code="def hash_pw(pw):\n    return pw",
        ),
    ]
    chunks_b = [
        _make_chunk(
            chunk_id="b1",
            repo_id="repo-b",
            file_path="billing/charge.py",
            symbol_name="get_current_user_balance",
            code="def get_current_user_balance():\n    return 0",
        ),
    ]

    store.replace_repository_chunks("repo-a", chunks_a)
    store.replace_repository_chunks("repo-b", chunks_b)

    # Cold reload from disk
    reloaded = BM25Store(bm25_dir)
    hits_a = reloaded.query_repository("repo-a", "getCurrentUser", top_k=5)
    assert len(hits_a) >= 1
    assert hits_a[0].symbol_name == "get_current_user"
    assert all(hit.repository_id == "repo-a" for hit in hits_a)
    assert hits_a[0].bm25_score > 0.0

    # Delete disk file and verify fallback rebuild from stored chunks
    (bm25_dir / "repo-a.json").unlink()
    reloaded2 = BM25Store(bm25_dir)
    rebuilt_hits = reloaded2.query_repository(
        "repo-a",
        "issue_token",
        top_k=5,
        fallback_chunks_loader=lambda rid: chunks_a if rid == "repo-a" else [],
    )
    assert len(rebuilt_hits) >= 1
    assert rebuilt_hits[0].symbol_name == "issue_token"
    assert (bm25_dir / "repo-a.json").exists()

    # Delete removes persisted index and leaves repo-b untouched
    reloaded2.delete_repository_index("repo-a")
    assert not (bm25_dir / "repo-a.json").exists()
    assert reloaded2.query_repository("repo-a", "get_current_user") == []
    assert len(reloaded2.query_repository("repo-b", "balance")) == 1


def test_reciprocal_rank_fusion_dedupes_tracks_methods_and_scores() -> None:
    vec_hits = [
        VectorSearchHit("c1", "r1", "a.py", "fn1", "function", "", 1, 5, "code1", 0.88, rank=1),
        VectorSearchHit("c2", "r1", "b.py", "fn2", "function", "", 1, 5, "code2", 0.72, rank=2),
    ]
    bm25_hits = [
        BM25SearchHit("c2", "r1", "b.py", "fn2", "function", "", 1, 5, "code2", 4.5, rank=1),
        BM25SearchHit("c3", "r1", "c.py", "fn3", "function", "", 1, 5, "code3", 3.1, rank=2),
    ]

    fused = reciprocal_rank_fusion(vec_hits, bm25_hits, rrf_k=60, top_k=5)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]

    top = fused[0]
    assert top.retrieval_method == "hybrid"
    assert top.methods == ["vector", "bm25"]
    assert top.vector_rank == 2
    assert top.bm25_rank == 1
    assert math.isclose(top.vector_similarity or 0.0, 0.72)
    assert math.isclose(top.bm25_score or 0.0, 4.5)
    assert math.isclose(top.rrf_score, (1 / 62) + (1 / 61), rel_tol=1e-9)

    assert fused[1].retrieval_method == "vector"
    assert fused[1].bm25_rank is None
    assert fused[2].retrieval_method == "bm25"
    assert fused[2].vector_rank is None


def test_hybrid_and_vector_modes_and_search_api_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_dir = tmp_path / "fixture_repo"
    repo_dir.mkdir()
    (repo_dir / "auth.py").write_text(
        "def verify_jwt_signature(token: str) -> bool:\n"
        "    '''Validate JWT token signature.'''\n"
        "    return token.startswith('jwt.')\n\n"
        "def get_current_user(session_id: str) -> str:\n"
        "    return f'user:{session_id}'\n",
        encoding="utf-8",
    )
    (repo_dir / "routes.py").write_text(
        "def login_endpoint(username: str) -> dict:\n"
        "    return {'ok': True, 'user': username}\n\n"
        "def health_check() -> str:\n"
        "    return 'healthy'\n",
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

    real_clone = git_ingestor.clone_repository

    def mock_clone(
        canonical_url: str,
        target_dir: Path,
        timeout_seconds: int,
        max_size_bytes: int,
        *,
        clone_source_override: str | None = None,
    ) -> int:
        return real_clone(
            canonical_url,
            target_dir,
            timeout_seconds,
            max_size_bytes,
            clone_source_override=repo_dir.as_uri(),
        )

    monkeypatch.setattr("app.services.indexer.clone_repository", mock_clone)

    settings = Settings(
        sqlite_db_path=tmp_path / "repomind.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        embedding_device="cpu",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        created = client.post(
            "/api/repositories",
            json={"url": "https://github.com/demo/hybrid-test"},
        )
        assert created.status_code == 202
        repo_id = created.json()["repository"]["id"]

        hybrid_resp = client.post(
            f"/api/repositories/{repo_id}/search",
            json={"query": "getCurrentUser session", "mode": "hybrid", "top_k": 5},
        )
        assert hybrid_resp.status_code == 200
        hybrid_results = hybrid_resp.json()["results"]
        assert len(hybrid_results) >= 1
        assert len(hybrid_results) <= 5
        assert hybrid_results[0]["symbol_name"] == "get_current_user"
        assert hybrid_results[0]["retrieval_method"] == "hybrid"
        assert hybrid_results[0]["vector_rank"] is not None
        assert hybrid_results[0]["bm25_rank"] is not None

        vector_resp = client.post(
            f"/api/repositories/{repo_id}/search",
            json={"query": "validate JWT token signature", "mode": "vector", "top_k": 5},
        )
        assert vector_resp.status_code == 200
        vec_results = vector_resp.json()["results"]
        assert vec_results[0]["symbol_name"] == "verify_jwt_signature"
        assert all(item["retrieval_method"] == "vector" for item in vec_results)
        assert all(item["bm25_rank"] is None for item in vec_results)

        # Delete cleans up BM25 index too
        deleted = client.delete(f"/api/repositories/{repo_id}")
        assert deleted.status_code == 200
        assert not (settings.bm25_persist_dir / f"{repo_id}.json").exists()
