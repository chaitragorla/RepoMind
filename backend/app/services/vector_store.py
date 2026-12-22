"""ChromaDB persistent vector store with strict per-repository collection isolation."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Optional, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from app.services.parser.base import CodeChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorSearchHit:
    """Single vector search result with original code, metadata, and cosine similarity."""

    chunk_id: str
    repository_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    parent_class: str
    start_line: int
    end_line: int
    code: str
    similarity: float
    rank: int


def collection_name_for_repo(repository_id: str) -> str:
    """Build a valid, isolated ChromaDB collection name for a repository ID."""
    sanitized = re.sub(r"[^a-zA-Z0-9._-]", "_", repository_id)
    return f"repo_{sanitized}"


class ChromaVectorStore:
    """Manages one ChromaDB cosine collection per repository on disk."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def delete_repository_collection(self, repository_id: str) -> None:
        """Delete a repository's Chroma collection if it exists."""
        name = collection_name_for_repo(repository_id)
        try:
            self._client.delete_collection(name=name)
            logger.info("Deleted Chroma collection %s", name)
        except (ValueError, NotFoundError):
            # Collection does not exist yet; nothing to delete.
            pass
        except Exception as exc:
            # chromadb may raise CollectionNotFound-like errors depending on backend state.
            if "does not exist" in str(exc).lower() or "not found" in str(exc).lower():
                return
            raise

    def replace_repository_chunks(
        self,
        repository_id: str,
        chunks: Sequence[CodeChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        batch_size: int = 256,
    ) -> None:
        """Replace all stored vectors and metadata for a repository atomically."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match.")

        self.delete_repository_collection(repository_id)
        name = collection_name_for_repo(repository_id)
        collection = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

        if not chunks:
            return

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeddings = [list(vec) for vec in embeddings[start : start + batch_size]]
            collection.add(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                documents=[chunk.code for chunk in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[chunk.to_metadata() for chunk in batch_chunks],
            )

    def query_repository(
        self,
        repository_id: str,
        query_embedding: Sequence[float],
        *,
        top_k: int = 5,
    ) -> list[VectorSearchHit]:
        """Query only the specified repository's Chroma collection using cosine similarity."""
        name = collection_name_for_repo(repository_id)
        try:
            collection = self._client.get_collection(name=name)
        except Exception:
            return []

        count = collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        raw = collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        hits: list[VectorSearchHit] = []
        for idx, (chunk_id, doc, meta, dist) in enumerate(
            zip(ids_list, docs_list, metas_list, dists_list),
            start=1,
        ):
            meta = meta or {}
            # In Chroma cosine space, distance = 1 - cosine_similarity.
            similarity = max(-1.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                VectorSearchHit(
                    chunk_id=chunk_id,
                    repository_id=str(meta.get("repository_id", repository_id)),
                    file_path=str(meta.get("file_path", "")),
                    symbol_name=str(meta.get("symbol_name", "")),
                    symbol_type=str(meta.get("symbol_type", "")),
                    parent_class=str(meta.get("parent_class", "")),
                    start_line=int(meta.get("start_line", 0)),
                    end_line=int(meta.get("end_line", 0)),
                    code=doc or "",
                    similarity=similarity,
                    rank=idx,
                )
            )
        return hits

    def get_repository_chunks(self, repository_id: str) -> list[CodeChunk]:
        """Load all stored code chunks and metadata for a repository."""
        name = collection_name_for_repo(repository_id)
        try:
            collection = self._client.get_collection(name=name)
        except Exception:
            return []

        raw = collection.get(include=["documents", "metadatas"])
        ids_list = raw.get("ids") or []
        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []

        chunks: list[CodeChunk] = []
        for chunk_id, doc, meta in zip(ids_list, docs_list, metas_list):
            meta = meta or {}
            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,
                    repository_id=str(meta.get("repository_id", repository_id)),
                    file_path=str(meta.get("file_path", "")),
                    symbol_name=str(meta.get("symbol_name", "")),
                    symbol_type=str(meta.get("symbol_type", "")),
                    parent_class=str(meta.get("parent_class", "")),
                    start_line=int(meta.get("start_line", 0)),
                    end_line=int(meta.get("end_line", 0)),
                    code=doc or "",
                    embedding_text="",
                )
            )
        return chunks

    def list_collection_names(self) -> list[str]:
        """Return all persisted Chroma collection names (useful for isolation/delete checks)."""
        return [col.name for col in self._client.list_collections()]
