"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings with safe defaults from the RepoMind spec."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App metadata
    app_name: str = "RepoMind"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # CORS
    cors_origins: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Storage paths
    sqlite_db_path: Path = Path("./data/repomind.db")
    chroma_persist_dir: Path = Path("./data/chroma")
    bm25_persist_dir: Path = Path("./data/bm25")

    # Ingestion limits (Section 5)
    max_repo_size_mb: int = Field(default=100, ge=1, le=2048)
    max_file_size_kb: int = Field(default=500, ge=1, le=10240)
    max_files_indexed: int = Field(default=2000, ge=1, le=50000)
    clone_timeout_seconds: int = Field(default=60, ge=5, le=600)

    # Parsing & chunking (Section 7)
    chunk_max_lines: int = Field(default=80, ge=10, le=500)
    chunk_overlap_lines: int = Field(default=15, ge=0, le=100)
    chunk_max_chars: int = Field(default=3500, ge=500, le=20000)

    # Embeddings & retrieval (Sections 8 & 9)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "auto"
    rrf_k: int = Field(default=60, ge=1)
    top_k_results: int = Field(default=5, ge=1, le=20)

    # Gemini API (Section 10) - never expose api_key to API responses or logs
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: int = Field(default=30, ge=5, le=300)
    gemini_max_retries: int = Field(default=3, ge=0, le=10)
    max_context_chars: int = Field(default=24000, ge=1000, le=200000)

    # Optional USD pricing per 1M tokens for cost estimation. When unset/zero,
    # evaluation stores token counts but leaves estimated_cost_usd NULL.
    gemini_input_cost_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    gemini_output_cost_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    eval_judge_model: str = ""

    # Retrieval enhancements (Phase 2+)
    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_top_n: int = Field(default=20, ge=5, le=100)
    graph_enabled: bool = False
    graph_persist_dir: Path = Path("./data/graphs")
    graph_candidate_k: int = Field(default=20, ge=5, le=100)
    graph_expansion_depth: int = Field(default=1, ge=1, le=3)
    graph_expansion_max_chunks: int = Field(default=20, ge=5, le=200)
    agent_enabled: bool = False
    agent_max_steps: int = Field(default=5, ge=1, le=10)

    # Evidence threshold (calibrated against raw vector cosine similarity / BM25 score)
    evidence_vector_threshold: float = Field(default=0.66, ge=0.0, le=1.0)
    evidence_bm25_threshold: float = Field(default=15.0, ge=0.0)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> List[str]:
        """Support comma-separated CORS_ORIGINS env values as well as JSON lists."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                import json

                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        return ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def max_repo_size_bytes(self) -> int:
        return self.max_repo_size_mb * 1024 * 1024

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_kb * 1024

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
