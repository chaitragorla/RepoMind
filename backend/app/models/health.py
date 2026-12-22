"""Health endpoint response schemas."""

from pydantic import BaseModel


class HealthLimits(BaseModel):
    max_repo_size_mb: int
    max_file_size_kb: int
    max_files_indexed: int
    clone_timeout_seconds: int


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database_ok: bool
    gemini_configured: bool
    embedding_model: str
    limits: HealthLimits
