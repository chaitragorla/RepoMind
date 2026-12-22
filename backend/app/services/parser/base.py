"""Parser interface and normalized chunk data models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class CodeChunk:
    """Represents an extracted code chunk with separate embedding and citation text."""

    chunk_id: str
    repository_id: str
    file_path: str
    symbol_name: str
    symbol_type: str  # "function" | "method" | "class" | "module"
    parent_class: str
    start_line: int
    end_line: int
    code: str
    embedding_text: str

    def to_metadata(self) -> dict[str, str | int]:
        """Return ChromaDB-compatible flat metadata preserving all citation fields."""
        return {
            "repository_id": self.repository_id,
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "parent_class": self.parent_class,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }


@dataclass(frozen=True)
class ParseFileResult:
    """Result of parsing a single source file."""

    chunks: list[CodeChunk]
    function_count: int
    class_count: int
    had_syntax_errors: bool


class BaseCodeParser(ABC):
    """Language-agnostic interface for AST-based code parsers."""

    @property
    @abstractmethod
    def language(self) -> str:
        """Human-readable language name supported by this parser."""

    @abstractmethod
    def supports_file(self, file_path: str) -> bool:
        """Return True if this parser handles the given relative file path."""

    @abstractmethod
    def parse_file(
        self,
        repository_id: str,
        file_path: str,
        source_code: str,
    ) -> ParseFileResult:
        """Parse source_code into code-aware chunks with exact 1-based line numbers."""
