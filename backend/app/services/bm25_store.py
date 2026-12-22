"""Code-aware BM25 tokenization and per-repository persisted BM25 index."""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import threading
from typing import Callable, Optional, Sequence

from rank_bm25 import BM25Okapi

from app.services.parser.base import CodeChunk

logger = logging.getLogger(__name__)

# Matches identifier-like runs including snake_case and camelCase tokens.
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_BOUNDARY_RE = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


def tokenize_code(text: str) -> list[str]:
    """Tokenize source code or queries preserving full identifiers and sub-parts.

    Examples:
        - `get_current_user` -> `["get_current_user", "get", "current", "user"]`
        - `getCurrentUser` -> `["getcurrentuser", "get", "current", "user"]`
        - `JWTAuthHandler` -> `["jwtauthhandler", "jwt", "auth", "handler"]`
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw_ident in _IDENT_RE.findall(text):
        full_lower = raw_ident.lower()
        if not full_lower:
            continue
        tokens.append(full_lower)

        # Split snake_case segments first, then camelCase/PascalCase boundaries.
        subtokens: list[str] = []
        for snake_part in raw_ident.split("_"):
            if not snake_part:
                continue
            camel_parts = _CAMEL_BOUNDARY_RE.split(snake_part)
            for part in camel_parts:
                lowered = part.lower()
                if lowered:
                    subtokens.append(lowered)

        # Avoid emitting duplicate single-part token when identifier had no splits.
        if len(subtokens) > 1 or (len(subtokens) == 1 and subtokens[0] != full_lower):
            tokens.extend(subtokens)

    return tokens


@dataclass(frozen=True)
class BM25SearchHit:
    """Single BM25 keyword search result with raw BM25 score and rank."""

    chunk_id: str
    repository_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    parent_class: str
    start_line: int
    end_line: int
    code: str
    bm25_score: float
    rank: int


@dataclass
class _RepoBM25Index:
    chunks: list[CodeChunk]
    tokenized_corpus: list[list[str]]
    token_sets: list[set[str]]
    bm25: BM25Okapi


class BM25Store:
    """Persists and queries isolated per-repository BM25 indexes on disk."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, _RepoBM25Index] = {}

    def _index_path(self, repository_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", repository_id)
        return self.persist_dir / f"{safe_id}.json"

    @staticmethod
    def _chunk_to_bm25_text(chunk: CodeChunk) -> str:
        """Build searchable text for BM25 from metadata + original source code."""
        parts = [
            chunk.file_path,
            chunk.parent_class,
            chunk.symbol_name,
            chunk.symbol_type,
            chunk.code,
        ]
        return "\n".join(p for p in parts if p)

    def _build_in_memory(self, chunks: Sequence[CodeChunk]) -> Optional[_RepoBM25Index]:
        chunk_list = list(chunks)
        if not chunk_list:
            return None
        tokenized_corpus = [
            tokenize_code(self._chunk_to_bm25_text(chunk)) or ["_empty_"]
            for chunk in chunk_list
        ]
        token_sets = [set(toks) for toks in tokenized_corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        return _RepoBM25Index(
            chunks=chunk_list,
            tokenized_corpus=tokenized_corpus,
            token_sets=token_sets,
            bm25=bm25,
        )

    def replace_repository_chunks(
        self,
        repository_id: str,
        chunks: Sequence[CodeChunk],
    ) -> None:
        """Build and persist the BM25 index for a single repository."""
        index_path = self._index_path(repository_id)
        payload = {
            "repository_id": repository_id,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "repository_id": c.repository_id,
                    "file_path": c.file_path,
                    "symbol_name": c.symbol_name,
                    "symbol_type": c.symbol_type,
                    "parent_class": c.parent_class,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "code": c.code,
                }
                for c in chunks
            ],
        }
        tmp_path = index_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(index_path)

        built = self._build_in_memory(chunks)
        with self._lock:
            if built is None:
                self._cache.pop(repository_id, None)
            else:
                self._cache[repository_id] = built

    def delete_repository_index(self, repository_id: str) -> None:
        """Delete a repository's persisted BM25 index and evict memory cache."""
        with self._lock:
            self._cache.pop(repository_id, None)
        index_path = self._index_path(repository_id)
        index_path.unlink(missing_ok=True)
        # Clean legacy .pkl path if present
        legacy_pkl = self.persist_dir / f"{repository_id}.pkl"
        legacy_pkl.unlink(missing_ok=True)

    def _load_or_rebuild(
        self,
        repository_id: str,
        fallback_chunks_loader: Optional[Callable[[str], list[CodeChunk]]] = None,
    ) -> Optional[_RepoBM25Index]:
        with self._lock:
            cached = self._cache.get(repository_id)
        if cached is not None:
            return cached

        index_path = self._index_path(repository_id)
        if index_path.exists():
            try:
                raw = json.loads(index_path.read_text(encoding="utf-8"))
                chunks = [
                    CodeChunk(
                        chunk_id=str(item["chunk_id"]),
                        repository_id=str(item["repository_id"]),
                        file_path=str(item["file_path"]),
                        symbol_name=str(item["symbol_name"]),
                        symbol_type=str(item["symbol_type"]),
                        parent_class=str(item.get("parent_class", "")),
                        start_line=int(item["start_line"]),
                        end_line=int(item["end_line"]),
                        code=str(item["code"]),
                        embedding_text="",
                    )
                    for item in raw.get("chunks", [])
                ]
                built = self._build_in_memory(chunks)
                if built is not None:
                    with self._lock:
                        self._cache[repository_id] = built
                    return built
            except (OSError, ValueError, KeyError) as exc:
                logger.warning(
                    "Corrupt BM25 index for %s (%s); attempting rebuild.",
                    repository_id,
                    exc,
                )

        if fallback_chunks_loader is not None:
            chunks = fallback_chunks_loader(repository_id)
            if chunks:
                self.replace_repository_chunks(repository_id, chunks)
                with self._lock:
                    return self._cache.get(repository_id)

        return None

    def query_repository(
        self,
        repository_id: str,
        query: str,
        *,
        top_k: int = 20,
        fallback_chunks_loader: Optional[Callable[[str], list[CodeChunk]]] = None,
    ) -> list[BM25SearchHit]:
        """Run BM25 keyword search strictly scoped to repository_id."""
        query_tokens = tokenize_code(query)
        if not query_tokens:
            return []

        repo_index = self._load_or_rebuild(repository_id, fallback_chunks_loader)
        if repo_index is None:
            return []

        raw_scores = repo_index.bm25.get_scores(query_tokens)
        query_token_set = set(query_tokens)

        scored_indices: list[tuple[float, int, int]] = []
        for idx, raw_score in enumerate(raw_scores):
            overlap = len(query_token_set & repo_index.token_sets[idx])
            if overlap == 0:
                continue
            score = float(raw_score)
            # Only return actual lexical matches; clamp negative IDF on tiny N<=2 corpora.
            scored_indices.append((score, overlap, idx))

        scored_indices.sort(key=lambda item: (item[0], item[1]), reverse=True)

        hits: list[BM25SearchHit] = []
        for rank, (score, _overlap, idx) in enumerate(scored_indices[:top_k], start=1):
            chunk = repo_index.chunks[idx]
            hits.append(
                BM25SearchHit(
                    chunk_id=chunk.chunk_id,
                    repository_id=chunk.repository_id,
                    file_path=chunk.file_path,
                    symbol_name=chunk.symbol_name,
                    symbol_type=chunk.symbol_type,
                    parent_class=chunk.parent_class,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    code=chunk.code,
                    bm25_score=score,
                    rank=rank,
                )
            )
        return hits
