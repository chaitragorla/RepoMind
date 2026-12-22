"""Embedding service using BAAI/bge-small-en-v1.5 on CPU or Apple Silicon MPS."""

from functools import lru_cache
import logging
import threading
from typing import Protocol, Sequence

from sentence_transformers import SentenceTransformer
import torch

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed code/document texts without query instruction prefix."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query with the model's retrieval prefix."""
        ...


def resolve_torch_device(requested: str) -> str:
    """Resolve compute device safely without GPU/MPS assumptions.

    Defaults `auto` to `cpu` so macOS versions where newer PyTorch MPS kernels
    lack OS selectors (e.g. macOS 14 + torch 2.15) never crash with SIGABRT.
    """
    norm = requested.strip().lower()
    if norm == "mps":
        if not torch.backends.mps.is_available():
            logger.warning("MPS requested but unavailable; falling back to CPU.")
            return "cpu"
        return "mps"
    return "cpu"


class BGEEmbedder:
    """Thread-safe SentenceTransformer wrapper for BAAI/bge-small-en-v1.5."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.batch_size = batch_size
        self._lock = threading.Lock()
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info(
                        "Loading embedding model %s on device=%s",
                        self.model_name,
                        self.device,
                    )
                    try:
                        # Prefer local HuggingFace cache first to avoid unnecessary network stalls.
                        self._model = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                            local_files_only=True,
                        )
                    except OSError:
                        self._model = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                        )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embeddings for document chunks (no query prefix)."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a query prefixed per BGE spec."""
        prefixed = f"{BGE_QUERY_PREFIX}{query.strip()}"
        model = self._get_model()
        vector = model.encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache(maxsize=4)
def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5", device: str = "auto") -> BGEEmbedder:
    """Return a cached BGEEmbedder instance shared across indexing and queries."""
    return BGEEmbedder(model_name=model_name, device=device)
