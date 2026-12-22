"""Stage 2 tests: URL validation, safe cloning, file discovery, and repository indexing API."""

from pathlib import Path
import subprocess
import tempfile

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.database import init_db
from app.main import create_app
from app.services import git_ingestor
from app.services.git_ingestor import (
    CloneFailedError,
    InvalidGitHubURLError,
    RepositoryTooLargeError,
    UnsupportedRepositoryError,
    clone_repository,
    discover_python_files,
    validate_github_url,
)
from app.services.indexer import RepositoryIndexer


def _create_local_git_repo(repo_dir: Path, files: dict[str, str | bytes]) -> Path:
    """Create a real local git repository with an initial commit for fixture tests."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in files.items():
        fpath = repo_dir / rel_path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fpath.write_bytes(content)
        else:
            fpath.write_text(content, encoding="utf-8")

    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True, env=env)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True, env=env)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        env=env,
    )
    return repo_dir


@pytest.mark.parametrize(
    ("raw_url", "expected_owner", "expected_name", "expected_canonical"),
    [
        ("https://github.com/pallets/flask", "pallets", "flask", "https://github.com/pallets/flask"),
        ("https://github.com/pallets/flask/", "pallets", "flask", "https://github.com/pallets/flask"),
        ("https://github.com/pallets/flask.git", "pallets", "flask", "https://github.com/pallets/flask"),
        ("  https://github.com/tiangolo/fastapi  ", "tiangolo", "fastapi", "https://github.com/tiangolo/fastapi"),
    ],
)
def test_validate_github_url_accepts_public_repo_urls(
    raw_url: str,
    expected_owner: str,
    expected_name: str,
    expected_canonical: str,
) -> None:
    parsed = validate_github_url(raw_url)
    assert parsed.owner == expected_owner
    assert parsed.name == expected_name
    assert parsed.canonical_url == expected_canonical


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "http://github.com/owner/repo",
        "git@github.com:owner/repo.git",
        "ssh://git@github.com/owner/repo.git",
        "file:///tmp/repo",
        "https://gitlab.com/owner/repo",
        "https://user:token@github.com/owner/repo",
        "https://github.com:443/owner/repo",
        "https://github.com/owner/repo/tree/main",
        "https://github.com/owner",
        "https://github.com/owner/repo?tab=readme",
        "https://github.com/owner/repo#readme",
        "https://github.com/-badowner/repo",
        "https://github.com/owner/..",
        "https://github.com/owner/repo with space",
    ],
)
def test_validate_github_url_rejects_invalid_urls(bad_url: str) -> None:
    with pytest.raises(InvalidGitHubURLError):
        validate_github_url(bad_url)


def test_clone_repository_local_fixture_and_size_limit(tmp_path: Path) -> None:
    """Shallow-clone a local git fixture repo and enforce max_size_bytes."""
    fixture_repo = _create_local_git_repo(
        tmp_path / "upstream",
        {"app.py": "def hello():\n    return 'world'\n"},
    )
    clone_target = tmp_path / "cloned"
    size_bytes = clone_repository(
        "https://github.com/example/fixture",
        clone_target,
        timeout_seconds=30,
        max_size_bytes=5 * 1024 * 1024,
        clone_source_override=fixture_repo.as_uri(),
    )
    assert size_bytes > 0
    assert (clone_target / "app.py").exists()

    oversized_target = tmp_path / "cloned_too_big"
    with pytest.raises(RepositoryTooLargeError):
        clone_repository(
            "https://github.com/example/fixture",
            oversized_target,
            timeout_seconds=30,
            max_size_bytes=10,
            clone_source_override=fixture_repo.as_uri(),
        )


def test_clone_repository_failure_raises_clean_error(tmp_path: Path) -> None:
    missing_source = (tmp_path / "does_not_exist").as_uri()
    with pytest.raises(CloneFailedError):
        clone_repository(
            "https://github.com/example/missing",
            tmp_path / "target",
            timeout_seconds=10,
            max_size_bytes=1024 * 1024,
            clone_source_override=missing_source,
        )


def test_discover_python_files_ignores_junk_binaries_oversized_and_symlink_escapes(
    tmp_path: Path,
) -> None:
    outside_secret = tmp_path / "outside_secret.py"
    outside_secret.write_text("SECRET = 'do-not-read'\n", encoding="utf-8")

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "src").mkdir()
    (repo_root / "src" / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (repo_root / "src" / "utils.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    # Ignored directories
    for ignored in (".git", "node_modules", "dist", "build", ".venv", "__pycache__"):
        (repo_root / ignored).mkdir()
        (repo_root / ignored / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    # Binary and oversized Python file
    (repo_root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (repo_root / "corrupt.py").write_bytes(b"def x():\n    pass\n\x00\xff\xfe")
    (repo_root / "huge.py").write_text("x = 1\n" * 500, encoding="utf-8")

    # Symlink escaping repo_root
    (repo_root / "escape.py").symlink_to(outside_secret)

    result = discover_python_files(
        repo_root,
        max_file_size_bytes=200,
        max_files=100,
    )
    rel_paths = [f.relative_path for f in result.files]
    assert result.detected_language == "Python"
    assert rel_paths == ["src/main.py", "src/utils.py"]
    assert result.skipped_oversized_files == 1
    assert result.truncated_by_max_files is False


def test_discover_python_files_enforces_max_files_and_unsupported_repo(tmp_path: Path) -> None:
    repo_root = tmp_path / "many"
    repo_root.mkdir()
    for idx in range(5):
        (repo_root / f"mod_{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")

    capped = discover_python_files(repo_root, max_file_size_bytes=50_000, max_files=3)
    assert len(capped.files) == 3
    assert capped.truncated_by_max_files is True

    js_only = tmp_path / "js_only"
    js_only.mkdir()
    (js_only / "index.js").write_text("console.log('hi');\n", encoding="utf-8")
    with pytest.raises(UnsupportedRepositoryError):
        discover_python_files(js_only, max_file_size_bytes=50_000, max_files=100)


def test_indexer_temp_cleanup_reindex_and_delete(tmp_path: Path) -> None:
    """Verify temp dir cleanup on success/failure, re-indexing dedupe, and full deletion."""
    fixture_repo = _create_local_git_repo(
        tmp_path / "fixture_upstream",
        {
            "auth.py": "def verify_token(tok):\n    return tok == 'ok'\n",
            "app.py": "from auth import verify_token\n",
        },
    )
    settings = Settings(
        sqlite_db_path=tmp_path / "repomind.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
    )
    init_db(settings.sqlite_db_path)
    indexer = RepositoryIndexer(settings)

    repo1, job1, reindexed1 = indexer.prepare_indexing("https://github.com/Acme/Sample")
    assert reindexed1 is False
    indexer.run_indexing_job(repo1.id, job1.id, clone_source_override=fixture_repo.as_uri())

    # Temp directories must be cleaned up after success
    leftover_dirs = list(Path(tempfile.gettempdir()).glob(f"repomind_{repo1.id}_*"))
    assert leftover_dirs == []

    stored = indexer.get_repository(repo1.id)
    assert stored is not None
    assert stored.status == "ready"
    assert stored.detected_language == "Python"
    assert stored.file_count == 2
    assert stored.latest_job is not None
    assert stored.latest_job.progress == 100
    assert stored.latest_job.stage == "completed"

    # Re-indexing same URL with different case & .git replaces existing record without duplicates
    settings.bm25_persist_dir.mkdir(parents=True, exist_ok=True)
    stale_bm25 = settings.bm25_persist_dir / f"{repo1.id}.pkl"
    stale_bm25.write_bytes(b"stale-bm25")

    repo2, job2, reindexed2 = indexer.prepare_indexing("https://github.com/acme/sample.git")
    assert reindexed2 is True
    assert repo2.id == repo1.id
    assert not stale_bm25.exists()

    # Failure also cleans up temp directory and marks failed cleanly
    indexer.run_indexing_job(
        repo2.id,
        job2.id,
        clone_source_override=(tmp_path / "missing_repo").as_uri(),
    )
    assert list(Path(tempfile.gettempdir()).glob(f"repomind_{repo2.id}_*")) == []
    failed_repo = indexer.get_repository(repo2.id)
    assert failed_repo is not None
    assert failed_repo.status == "failed"
    assert failed_repo.error_message is not None
    assert len(indexer.list_repositories()) == 1

    # Recreate BM25 file and verify delete_repository removes SQLite + artifacts
    stale_bm25.write_bytes(b"to-be-deleted")
    assert indexer.delete_repository(repo1.id) is True
    assert not stale_bm25.exists()
    assert indexer.get_repository(repo1.id) is None
    assert indexer.get_job(job2.id) is None


def test_repositories_api_endpoints_with_local_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end API test for POST/GET/DELETE /api/repositories and GET /api/jobs/{id}."""
    fixture_repo = _create_local_git_repo(
        tmp_path / "api_fixture",
        {"service.py": "def process():\n    return True\n"},
    )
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
            clone_source_override=fixture_repo.as_uri(),
        )

    monkeypatch.setattr("app.services.indexer.clone_repository", mock_clone)

    settings = Settings(
        sqlite_db_path=tmp_path / "api.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        bad = client.post("/api/repositories", json={"url": "http://evil.com/a/b"})
        assert bad.status_code == 422

        created = client.post(
            "/api/repositories",
            json={"url": "https://github.com/demo/service"},
        )
        assert created.status_code == 202
        created_data = created.json()
        repo_id = created_data["repository"]["id"]
        job_id = created_data["job"]["id"]
        assert created_data["reindexed"] is False

        # BackgroundTasks runs before exiting TestClient response handling
        repo_resp = client.get(f"/api/repositories/{repo_id}")
        assert repo_resp.status_code == 200
        repo_json = repo_resp.json()
        assert repo_json["status"] == "ready"
        assert repo_json["file_count"] == 1
        assert repo_json["detected_language"] == "Python"

        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "completed"
        assert job_resp.json()["progress"] == 100

        listing = client.get("/api/repositories")
        assert listing.status_code == 200
        assert len(listing.json()) == 1

        deleted = client.delete(f"/api/repositories/{repo_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        missing = client.get(f"/api/repositories/{repo_id}")
        assert missing.status_code == 404
