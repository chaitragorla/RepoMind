"""Stage 4 tests: BAAI/bge-small-en-v1.5 embeddings, ChromaDB persistence, isolation, and retrieval."""

import math
from pathlib import Path
import subprocess

from app.config import Settings
from app.database import init_db
from app.services.embedder import BGE_QUERY_PREFIX, BGEEmbedder, get_embedder, resolve_torch_device
from app.services.indexer import RepositoryIndexer
from app.services.parser.base import CodeChunk
from app.services.vector_store import ChromaVectorStore, collection_name_for_repo


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _create_git_repo(repo_dir: Path, files: dict[str, str]) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        fpath = repo_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(text, encoding="utf-8")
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
    return repo_dir


def test_device_resolution_and_query_prefix() -> None:
    device = resolve_torch_device("auto")
    assert device in {"cpu", "mps"}
    assert resolve_torch_device("cpu") == "cpu"

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[object] = []

        def encode(self, payload: object, **_kwargs: object):
            import numpy as np

            self.calls.append(payload)
            if isinstance(payload, list):
                return np.array([[0.6, 0.8] for _ in payload], dtype=float)
            return np.array([0.6, 0.8], dtype=float)

    embedder = BGEEmbedder(device="cpu")
    fake_model = FakeModel()
    embedder._model = fake_model  # type: ignore[assignment]

    doc_vecs = embedder.embed_documents(["def foo(): pass"])
    q_vec = embedder.embed_query("where is foo?")

    assert fake_model.calls[0] == ["def foo(): pass"]
    assert fake_model.calls[1] == f"{BGE_QUERY_PREFIX}where is foo?"
    assert math.isclose(_l2_norm(doc_vecs[0]), 1.0, rel_tol=1e-5)
    assert math.isclose(_l2_norm(q_vec), 1.0, rel_tol=1e-5)


def test_chroma_store_persistence_isolation_replace_and_delete(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma"
    store = ChromaVectorStore(persist_dir)

    chunk_a = CodeChunk(
        chunk_id="a1",
        repository_id="repo-a",
        file_path="auth/jwt.py",
        symbol_name="validate_jwt",
        symbol_type="function",
        parent_class="",
        start_line=10,
        end_line=16,
        code="def validate_jwt(token):\n    return True",
        embedding_text="File: auth/jwt.py\nSymbol: validate_jwt\n\ndef validate_jwt(token):\n    return True",
    )
    chunk_b = CodeChunk(
        chunk_id="b1",
        repository_id="repo-b",
        file_path="billing/invoice.py",
        symbol_name="create_invoice",
        symbol_type="function",
        parent_class="",
        start_line=1,
        end_line=4,
        code="def create_invoice(amount):\n    return amount",
        embedding_text="File: billing/invoice.py\nSymbol: create_invoice",
    )

    store.replace_repository_chunks("repo-a", [chunk_a], [[1.0, 0.0, 0.0]])
    store.replace_repository_chunks("repo-b", [chunk_b], [[0.0, 1.0, 0.0]])

    # Re-open from disk to confirm persistence
    reopened = ChromaVectorStore(persist_dir)
    assert set(reopened.list_collection_names()) == {
        collection_name_for_repo("repo-a"),
        collection_name_for_repo("repo-b"),
    }

    hits_a = reopened.query_repository("repo-a", [1.0, 0.0, 0.0], top_k=5)
    assert len(hits_a) == 1
    assert hits_a[0].symbol_name == "validate_jwt"
    assert hits_a[0].file_path == "auth/jwt.py"
    assert hits_a[0].start_line == 10
    assert hits_a[0].end_line == 16
    assert hits_a[0].code == "def validate_jwt(token):\n    return True"
    assert math.isclose(hits_a[0].similarity, 1.0, abs_tol=1e-4)

    # Replacing chunks leaves no stale duplicates
    chunk_a2 = CodeChunk(
        chunk_id="a2",
        repository_id="repo-a",
        file_path="auth/jwt.py",
        symbol_name="refresh_jwt",
        symbol_type="function",
        parent_class="",
        start_line=20,
        end_line=25,
        code="def refresh_jwt(token):\n    return token",
        embedding_text="refresh",
    )
    reopened.replace_repository_chunks("repo-a", [chunk_a2], [[0.0, 0.0, 1.0]])
    stored_a = reopened.get_repository_chunks("repo-a")
    assert [c.symbol_name for c in stored_a] == ["refresh_jwt"]

    # Deleting repo-a leaves repo-b untouched
    reopened.delete_repository_collection("repo-a")
    assert reopened.query_repository("repo-a", [0.0, 0.0, 1.0]) == []
    assert len(reopened.query_repository("repo-b", [0.0, 1.0, 0.0])) == 1


def test_real_bge_embedder_and_indexer_retrieval_end_to_end(tmp_path: Path) -> None:
    """Integration test using the real BAAI/bge-small-en-v1.5 model and ChromaDB."""
    auth_repo = _create_git_repo(
        tmp_path / "auth_upstream",
        {
            "auth/tokens.py": (
                "def validate_jwt_token(token: str, secret: str) -> dict:\n"
                "    '''Verify JWT signature and expiration claims.'''\n"
                "    if not token.startswith('Bearer '):\n"
                "        raise ValueError('Invalid token format')\n"
                "    return {'sub': 'user-123'}\n"
            ),
            "utils/math_ops.py": (
                "def add_numbers(a: int, b: int) -> int:\n"
                "    return a + b\n"
            ),
        },
    )
    billing_repo = _create_git_repo(
        tmp_path / "billing_upstream",
        {
            "billing/payments.py": (
                "def charge_credit_card(card_id: str, cents: int) -> bool:\n"
                "    return cents > 0\n"
            ),
        },
    )

    settings = Settings(
        sqlite_db_path=tmp_path / "repomind.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
        embedding_device="cpu",
    )
    init_db(settings.sqlite_db_path)

    embedder = get_embedder(settings.embedding_model, settings.embedding_device)
    store = ChromaVectorStore(settings.chroma_persist_dir)
    indexer = RepositoryIndexer(settings, embedder=embedder, vector_store=store)

    r_auth, j_auth, _ = indexer.prepare_indexing("https://github.com/example/auth-app")
    indexer.run_indexing_job(r_auth.id, j_auth.id, clone_source_override=auth_repo.as_uri())

    r_bill, j_bill, _ = indexer.prepare_indexing("https://github.com/example/billing-app")
    indexer.run_indexing_job(r_bill.id, j_bill.id, clone_source_override=billing_repo.as_uri())

    query_vec = embedder.embed_query("Which function validates JWT tokens?")
    assert math.isclose(_l2_norm(query_vec), 1.0, rel_tol=1e-4)

    hits = store.query_repository(r_auth.id, query_vec, top_k=5)
    assert len(hits) > 0
    assert hits[0].symbol_name == "validate_jwt_token"
    assert hits[0].file_path == "auth/tokens.py"
    assert hits[0].start_line == 1
    assert hits[0].similarity > 0.5
    assert all(hit.repository_id == r_auth.id for hit in hits)

    # Deleting auth repo removes its Chroma collection while keeping billing intact
    assert indexer.delete_repository(r_auth.id) is True
    assert collection_name_for_repo(r_auth.id) not in store.list_collection_names()
    assert collection_name_for_repo(r_bill.id) in store.list_collection_names()
