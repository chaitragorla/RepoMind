"""Safe GitHub URL validation, shallow cloning, and path-safe file discovery."""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_GITHUB_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "dist",
        "build",
        "venv",
        ".venv",
        "env",
        ".env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".eggs",
        ".idea",
        ".vscode",
        "site-packages",
        "target",
        "coverage",
        ".next",
        ".nuxt",
    }
)

IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".class",
        ".jar",
        ".war",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".bmp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".whl",
        ".egg",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".avi",
        ".mov",
        ".lock",
    }
)


class IngestionError(Exception):
    """Base error for repository ingestion failures."""


class InvalidGitHubURLError(IngestionError):
    """Raised when the provided URL is not a valid public GitHub repository URL."""


class CloneFailedError(IngestionError):
    """Raised when git clone fails or times out."""


class RepositoryTooLargeError(IngestionError):
    """Raised when a cloned repository exceeds the configured size limit."""


class UnsupportedRepositoryError(IngestionError):
    """Raised when a repository contains no supported indexable source files."""


@dataclass(frozen=True)
class ParsedGitHubURL:
    owner: str
    name: str
    canonical_url: str


@dataclass(frozen=True)
class DiscoveredFile:
    relative_path: str
    absolute_path: Path
    size_bytes: int


@dataclass(frozen=True)
class DiscoveryResult:
    detected_language: str
    files: list[DiscoveredFile]
    total_files_scanned: int
    skipped_oversized_files: int
    skipped_binary_files: int
    truncated_by_max_files: bool


def validate_github_url(raw_url: str) -> ParsedGitHubURL:
    """Validate and normalize a public GitHub URL (`https://github.com/owner/repo`)."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise InvalidGitHubURLError("Repository URL cannot be empty.")

    if any(ch.isspace() for ch in cleaned):
        raise InvalidGitHubURLError("Repository URL must not contain whitespace.")

    parts = urlsplit(cleaned)
    if parts.scheme.lower() != "https":
        raise InvalidGitHubURLError(
            "Only HTTPS public GitHub URLs are supported (expected https://github.com/owner/repo)."
        )

    # Reject userinfo, custom ports, or non-github.com hosts.
    if parts.username or parts.password or parts.port is not None:
        raise InvalidGitHubURLError(
            "Repository URL must not include credentials or custom ports."
        )

    if parts.netloc.lower() != "github.com":
        raise InvalidGitHubURLError(
            "Only github.com URLs are supported (expected https://github.com/owner/repo)."
        )

    if parts.query or parts.fragment:
        raise InvalidGitHubURLError(
            "Repository URL must not contain query parameters or URL fragments."
        )

    path_segments = [seg for seg in parts.path.split("/") if seg]
    if len(path_segments) != 2:
        raise InvalidGitHubURLError(
            "URL must point directly to a repository: https://github.com/owner/repo"
        )

    owner, repo = path_segments
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _GITHUB_OWNER_RE.match(owner):
        raise InvalidGitHubURLError(f"Invalid GitHub owner name: '{owner}'.")

    if repo in {".", ".."} or not _GITHUB_REPO_RE.match(repo):
        raise InvalidGitHubURLError(f"Invalid GitHub repository name: '{repo}'.")

    canonical_url = f"https://github.com/{owner}/{repo}"
    return ParsedGitHubURL(owner=owner, name=repo, canonical_url=canonical_url)


def _compute_directory_size(root: Path) -> int:
    """Compute total disk byte size of regular files inside root without following symlinks."""
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dir_path = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not (dir_path / d).is_symlink()]
        for fname in filenames:
            fpath = dir_path / fname
            if fpath.is_symlink():
                continue
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


def clone_repository(
    canonical_url: str,
    target_dir: Path,
    timeout_seconds: int,
    max_size_bytes: int,
    *,
    clone_source_override: Optional[str] = None,
) -> int:
    """Shallow-clone a repository safely into target_dir and enforce max size.

    Returns the cloned size in bytes. Never executes repository scripts or hooks.
    """
    source = clone_source_override or canonical_url
    cmd = [
        "git",
        "clone",
        "--depth",
        "1",
        "--no-recurse-submodules",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.symlinks=false",
    ]
    if clone_source_override is None:
        cmd.extend(["-c", "protocol.file.allow=never"])
    cmd.extend([source, str(target_dir)])

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    # Prevent git from reading user/global hooks or credential helpers unexpectedly.
    env["GIT_CONFIG_NOSYSTEM"] = "1"

    try:
        completed = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CloneFailedError(
            f"Repository clone timed out after {timeout_seconds} seconds."
        ) from exc
    except OSError as exc:
        raise CloneFailedError(f"Failed to invoke git clone: {exc}") from exc

    if completed.returncode != 0:
        stderr_line = (completed.stderr or "").strip().splitlines()
        reason = stderr_line[-1] if stderr_line else "unknown git error"
        raise CloneFailedError(f"Could not clone repository: {reason}")

    repo_size = _compute_directory_size(target_dir)
    if repo_size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = repo_size / (1024 * 1024)
        raise RepositoryTooLargeError(
            f"Repository size ({actual_mb:.1f} MB) exceeds the {limit_mb:.0f} MB limit."
        )

    return repo_size


def clone_repository_at_commit(
    canonical_url: str,
    commit_sha: str,
    target_dir: Path,
    timeout_seconds: int,
    max_size_bytes: int,
    *,
    clone_source_override: Optional[str] = None,
) -> int:
    """Fetch and check out an exact pinned commit SHA safely into target_dir."""
    sha = commit_sha.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        raise CloneFailedError(f"Invalid git commit SHA: '{commit_sha}'")

    target_dir.mkdir(parents=True, exist_ok=True)
    source = clone_source_override or canonical_url
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_NOSYSTEM"] = "1"

    git_cfg = [
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.symlinks=false",
    ]
    if clone_source_override is None:
        git_cfg.extend(["-c", "protocol.file.allow=never"])

    steps = [
        ["git", *git_cfg, "init"],
        ["git", *git_cfg, "fetch", "--depth", "1", source, sha],
        ["git", *git_cfg, "checkout", "FETCH_HEAD"],
    ]
    for cmd in steps:
        try:
            completed = subprocess.run(
                cmd,
                cwd=target_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CloneFailedError(
                f"Pinned commit fetch timed out after {timeout_seconds} seconds."
            ) from exc
        except OSError as exc:
            raise CloneFailedError(f"Failed to run git command: {exc}") from exc

        if completed.returncode != 0:
            stderr_line = (completed.stderr or "").strip().splitlines()
            reason = stderr_line[-1] if stderr_line else "unknown git error"
            raise CloneFailedError(f"Could not check out commit {sha[:10]}: {reason}")

    repo_size = _compute_directory_size(target_dir)
    if repo_size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = repo_size / (1024 * 1024)
        raise RepositoryTooLargeError(
            f"Repository size ({actual_mb:.1f} MB) exceeds the {limit_mb:.0f} MB limit."
        )
    return repo_size


def _is_ignored_dir(name: str) -> bool:
    return name in IGNORED_DIRS or name.endswith(".egg-info")


def _looks_binary(file_path: Path) -> bool:
    """Detect binary files by extension or NUL bytes in the leading chunk."""
    if file_path.suffix.lower() in IGNORED_EXTENSIONS:
        return True
    try:
        with file_path.open("rb") as fh:
            sample = fh.read(8192)
    except OSError:
        return True
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def is_safe_subpath(root_real: Path, candidate: Path) -> Optional[Path]:
    """Resolve candidate without allowing symlink escapes outside root_real."""
    if candidate.is_symlink():
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root_real):
        return None
    return resolved


def discover_python_files(
    repo_root: Path,
    max_file_size_bytes: int,
    max_files: int,
) -> DiscoveryResult:
    """Safely discover indexable Python files inside repo_root."""
    root_real = repo_root.resolve(strict=True)
    discovered: list[DiscoveredFile] = []
    total_scanned = 0
    skipped_oversized = 0
    skipped_binary = 0
    truncated = False
    other_extensions: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(root_real, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        # Prune ignored directories and symlinked directories before descending.
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if not _is_ignored_dir(d) and not (current_dir / d).is_symlink()
        ]

        for filename in sorted(filenames):
            candidate = current_dir / filename
            resolved = is_safe_subpath(root_real, candidate)
            if resolved is None:
                logger.warning("Skipping unsafe or symlinked path: %s", candidate)
                continue

            total_scanned += 1
            suffix = resolved.suffix.lower()

            if suffix != ".py":
                if _looks_binary(resolved):
                    skipped_binary += 1
                elif suffix:
                    other_extensions.add(suffix)
                continue

            if _looks_binary(resolved):
                skipped_binary += 1
                continue

            try:
                size_bytes = resolved.stat().st_size
            except OSError:
                continue

            if size_bytes > max_file_size_bytes:
                skipped_oversized += 1
                logger.info(
                    "Skipping oversized file %s (%d bytes > %d bytes)",
                    resolved.relative_to(root_real),
                    size_bytes,
                    max_file_size_bytes,
                )
                continue

            if len(discovered) >= max_files:
                truncated = True
                break

            rel_path = resolved.relative_to(root_real).as_posix()
            discovered.append(
                DiscoveredFile(
                    relative_path=rel_path,
                    absolute_path=resolved,
                    size_bytes=size_bytes,
                )
            )

        if truncated:
            break

    if not discovered:
        hint = ""
        if other_extensions:
            sample_exts = ", ".join(sorted(other_extensions)[:5])
            hint = f" Found non-Python extensions: {sample_exts}."
        raise UnsupportedRepositoryError(
            f"No indexable Python (.py) source files found in this repository.{hint}"
        )

    return DiscoveryResult(
        detected_language="Python",
        files=discovered,
        total_files_scanned=total_scanned,
        skipped_oversized_files=skipped_oversized,
        skipped_binary_files=skipped_binary,
        truncated_by_max_files=truncated,
    )
