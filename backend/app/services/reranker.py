"""Optional Hugging Face cross-encoder reranker for retrieved chunks."""

from typing import Optional, Protocol, Sequence


class Reranker(Protocol):
    """Scores (query, passage) pairs; higher is more relevant."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Lazy-loading sentence-transformers CrossEncoder wrapper."""

    def __init__(self, model_name: str, *, device: str = "auto", max_length: int = 512) -> None:
        self.model_name = model_name
        # torch.device does not accept the sentence-transformers 'auto' alias.
        self.device = "cpu" if device in {"", "auto"} else device
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        return self._model

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        model = self._load()
        scores = model.predict(list(pairs), batch_size=32, show_progress_bar=False)
        return [float(s) for s in scores]


def build_rerank_passage(chunk) -> str:
    """Build a compact passage for cross-encoder scoring from a retrieved chunk."""
    symbol = chunk.symbol_name
    if chunk.parent_class:
        symbol = f"{chunk.parent_class}.{symbol}"
    header = f"{chunk.file_path} {chunk.symbol_type} {symbol} lines {chunk.start_line}-{chunk.end_line}\n"
    return (header + chunk.code)[:4000]
