"""Official Google Gemini API client wrapper with timeouts and bounded retries."""

from dataclasses import dataclass
import logging
import time
from typing import Callable, Optional, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)


class GeminiError(Exception):
    """Base error for Gemini LLM integration."""


class GeminiConfigurationError(GeminiError):
    """Raised when GEMINI_API_KEY is missing or rejected."""


class GeminiRequestError(GeminiError):
    """Raised when a Gemini request fails after bounded retries."""


@dataclass(frozen=True)
class LLMUsage:
    """Token usage reported by an LLM provider, when available."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


@dataclass(frozen=True)
class LLMResult:
    """Text completion plus optional provider usage metadata."""

    text: str
    usage: LLMUsage = LLMUsage()


class LLMGenerator(Protocol):
    """Protocol for text generation backends (real Gemini in prod, mock in tests)."""

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Generate a text completion given system instruction and user prompt."""
        ...


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for rate-limit (429), 5xx, timeout, or transient network errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in {408, 429, 500, 502, 503, 504}:
            return True
        status_str = str(getattr(exc, "status", "")).upper()
        if "RESOURCE_EXHAUSTED" in status_str or "UNAVAILABLE" in status_str:
            return True
    return False


class GoogleGeminiClient:
    """Wrapper over the official google-genai SDK with timeout and exponential backoff."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: int = 30,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client_override: Optional[object] = None,
    ) -> None:
        self._api_key = api_key.strip()
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn
        self._client = client_override

    def _get_client(self) -> object:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set GEMINI_API_KEY."
            )
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=self.timeout_seconds * 1000),
        )
        return self._client

    def generate_with_usage(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResult:
        """Call Gemini models.generate_content and return text plus token usage."""
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(  # type: ignore[attr-defined]
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise GeminiRequestError("Gemini returned an empty response.")

                usage_meta = getattr(response, "usage_metadata", None)
                usage = LLMUsage(
                    prompt_tokens=getattr(usage_meta, "prompt_token_count", None),
                    completion_tokens=getattr(usage_meta, "candidates_token_count", None),
                    total_tokens=getattr(usage_meta, "total_token_count", None),
                )
                return LLMResult(text=text, usage=usage)
            except GeminiError:
                raise
            except Exception as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code in {401, 403}:
                    raise GeminiConfigurationError(
                        "Gemini API authentication failed. Verify GEMINI_API_KEY in .env."
                    ) from exc

                if attempt < self.max_retries and _is_retryable_exception(exc):
                    delay = self.base_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Transient Gemini error (attempt %d/%d); retrying in %.1fs",
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                break

        detail = getattr(last_exc, "message", None) or type(last_exc).__name__
        if self._api_key and self._api_key in str(detail):
            detail = "API error (check Gemini configuration)"
        code = getattr(last_exc, "code", None)
        prefix = f"HTTP {code}: " if code else ""
        raise GeminiRequestError(
            f"Gemini request failed ({prefix}{detail})"
        ) from last_exc

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Generate a text completion (compatibility wrapper without usage)."""
        return self.generate_with_usage(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=temperature,
        ).text
