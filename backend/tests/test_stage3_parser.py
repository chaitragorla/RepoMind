"""Stage 3 tests: Tree-sitter Python parsing, code-aware chunking, and line-number accuracy."""

import logging
from pathlib import Path
import subprocess

import pytest

from app.config import Settings
from app.database import init_db
from app.services.indexer import RepositoryIndexer
from app.services.parser import BaseCodeParser, PythonTreeSitterParser


SAMPLE_SOURCE = '''"""Authentication module."""

import hashlib
from typing import Optional

TOKEN_TTL = 3600


@dataclass_like
class AuthService:
    """Handles user login and JWT validation."""

    def __init__(self, secret: str) -> None:
        self.secret = secret

    @staticmethod
    async def verify_token(token: str) -> bool:
        return token.startswith("jwt:")


@router.post("/login")
def login_handler(username: str, password: str) -> Optional[str]:
    digest = hashlib.sha256(password.encode()).hexdigest()
    return f"{username}:{digest}"
'''


def test_parser_implements_base_interface() -> None:
    parser = PythonTreeSitterParser()
    assert isinstance(parser, BaseCodeParser)
    assert parser.language == "Python"
    assert parser.supports_file("app/auth.py") is True
    assert parser.supports_file("app/auth.js") is False


def test_extracts_module_class_methods_and_functions_with_exact_lines() -> None:
    parser = PythonTreeSitterParser()
    result = parser.parse_file(
        repository_id="repo-1",
        file_path="app/auth.py",
        source_code=SAMPLE_SOURCE,
    )
    assert result.had_syntax_errors is False
    assert result.class_count == 1
    assert result.function_count == 3  # __init__, verify_token, login_handler

    lines = SAMPLE_SOURCE.splitlines()
    by_key = {(c.symbol_type, c.parent_class, c.symbol_name): c for c in result.chunks}

    assert ("module", "", "<module>") in by_key
    assert ("class", "", "AuthService") in by_key
    assert ("method", "AuthService", "__init__") in by_key
    assert ("method", "AuthService", "verify_token") in by_key
    assert ("function", "", "login_handler") in by_key

    # Class chunk contains signature (with decorator) and docstring only
    cls_chunk = by_key[("class", "", "AuthService")]
    assert "@dataclass_like" in cls_chunk.code
    assert "class AuthService:" in cls_chunk.code
    assert "Handles user login and JWT validation." in cls_chunk.code
    assert "def __init__" not in cls_chunk.code

    # Every non-module contiguous chunk matches exact original 1-based line slices
    for chunk in result.chunks:
        if chunk.symbol_type == "module":
            continue
        expected_slice = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.code == expected_slice

    # Decorated route function includes decorator and exact lines
    login_chunk = by_key[("function", "", "login_handler")]
    assert login_chunk.code.startswith('@router.post("/login")')
    assert lines[login_chunk.start_line - 1] == '@router.post("/login")'

    # Embedding text includes metadata + code while original code remains clean
    assert "File: app/auth.py" in login_chunk.embedding_text
    assert "Symbol: login_handler" in login_chunk.embedding_text
    assert "Type: function" in login_chunk.embedding_text
    assert "File:" not in login_chunk.code

    verify_chunk = by_key[("method", "AuthService", "verify_token")]
    meta = verify_chunk.to_metadata()
    assert meta == {
        "repository_id": "repo-1",
        "file_path": "app/auth.py",
        "symbol_name": "verify_token",
        "symbol_type": "method",
        "parent_class": "AuthService",
        "start_line": verify_chunk.start_line,
        "end_line": verify_chunk.end_line,
    }


def test_large_function_splits_into_overlapping_chunks_with_exact_lines() -> None:
    body_lines = [f"    step_{i} = {i}" for i in range(1, 26)]
    source = "def huge_pipeline():\n" + "\n".join(body_lines) + "\n    return step_25\n"
    source_lines = source.splitlines()

    parser = PythonTreeSitterParser(max_chunk_lines=10, overlap_lines=3, max_chunk_chars=5000)
    result = parser.parse_file(
        repository_id="repo-big",
        file_path="pipeline.py",
        source_code=source,
    )

    func_chunks = [c for c in result.chunks if c.symbol_name == "huge_pipeline"]
    assert len(func_chunks) >= 3
    assert result.function_count == 1  # Logical function count remains 1

    for idx, chunk in enumerate(func_chunks):
        assert chunk.file_path == "pipeline.py"
        assert chunk.symbol_type == "function"
        assert chunk.code == "\n".join(source_lines[chunk.start_line - 1 : chunk.end_line])
        if idx > 0:
            prev = func_chunks[idx - 1]
            # Must overlap by <= 3 lines and advance forward
            assert chunk.start_line <= prev.end_line
            assert chunk.end_line > prev.end_line
            assert prev.end_line - chunk.start_line + 1 == 3


def test_syntax_errors_logged_and_valid_symbols_still_indexed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken_source = """import os

def healthy_before():
    return 1

def broken_func(
    x = 

class HealthyAfter:
    \"\"\"Still parseable.\"\"\"
    def ok_method(self):
        return 2
"""
    parser = PythonTreeSitterParser()
    with caplog.at_level(logging.WARNING):
        result = parser.parse_file(
            repository_id="repo-err",
            file_path="broken.py",
            source_code=broken_source,
        )

    assert result.had_syntax_errors is True
    assert any("Syntax error(s) detected in broken.py" in rec.message for rec in caplog.records)
    names = {c.symbol_name for c in result.chunks}
    assert "healthy_before" in names
    assert "HealthyAfter" in names
    assert "ok_method" in names


def test_indexer_persists_function_class_and_chunk_counts(tmp_path: Path) -> None:
    repo_dir = tmp_path / "upstream_repo"
    repo_dir.mkdir()
    (repo_dir / "main.py").write_text(SAMPLE_SOURCE, encoding="utf-8")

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

    settings = Settings(
        sqlite_db_path=tmp_path / "repomind.db",
        chroma_persist_dir=tmp_path / "chroma",
        bm25_persist_dir=tmp_path / "bm25",
    )
    init_db(settings.sqlite_db_path)
    indexer = RepositoryIndexer(settings)
    repo, job, _ = indexer.prepare_indexing("https://github.com/example/parsed")
    indexer.run_indexing_job(repo.id, job.id, clone_source_override=repo_dir.as_uri())

    updated = indexer.get_repository(repo.id)
    assert updated is not None
    assert updated.status == "ready"
    assert updated.file_count == 1
    assert updated.class_count == 1
    assert updated.function_count == 3
    assert updated.chunk_count == 5  # module + class + 2 methods + 1 function
