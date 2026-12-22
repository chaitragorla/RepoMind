"""Tree-sitter Python parser implementing BaseCodeParser."""

import logging
from typing import Optional

from tree_sitter import Language, Node, Parser
import tree_sitter_python as tspython

from app.services.parser.base import BaseCodeParser, CodeChunk, ParseFileResult
from app.services.parser.chunker import (
    build_chunk_id,
    build_embedding_text,
    split_lines_into_chunks,
)

logger = logging.getLogger(__name__)

_PY_LANGUAGE = Language(tspython.language())


def _node_line_span(node: Node) -> tuple[int, int]:
    """Convert Tree-sitter 0-based Points into inclusive 1-based (start_line, end_line)."""
    start_line = node.start_point.row + 1
    if node.end_point.column == 0 and node.end_point.row > node.start_point.row:
        end_line = node.end_point.row
    else:
        end_line = node.end_point.row + 1
    return start_line, max(start_line, end_line)


def _find_error_lines(node: Node) -> list[int]:
    """Collect 1-based line numbers of ERROR or MISSING nodes for logging."""
    error_lines: list[int] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == "ERROR" or current.is_missing:
            error_lines.append(current.start_point.row + 1)
            continue
        if current.has_error:
            stack.extend(reversed(current.children))
    return sorted(set(error_lines))


def _unwrap_decorated(node: Node) -> tuple[Node, Node]:
    """Return (outer_node, inner_definition_node) for decorated or plain definitions."""
    if node.type == "decorated_definition":
        definition = node.child_by_field_name("definition")
        if definition is not None:
            return node, definition
    return node, node


def _node_identifier_name(node: Node, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return "<anonymous>"
    return source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")


def _extract_class_docstring_end_line(class_node: Node) -> Optional[int]:
    """Return 1-based end line of a class's leading docstring, if present."""
    body = class_node.child_by_field_name("body")
    if body is None:
        return None
    for child in body.children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement":
            named = [c for c in child.children if c.is_named]
            if len(named) == 1 and named[0].type == "string":
                _, doc_end = _node_line_span(child)
                return doc_end
        break
    return None


def _extract_class_header_end_line(class_node: Node) -> int:
    """Return 1-based end line of the class signature line (up to ':' before body)."""
    body = class_node.child_by_field_name("body")
    if body is None:
        _, cls_end = _node_line_span(class_node)
        return cls_end

    # Header spans from class start through the ':' token immediately before body.
    for child in class_node.children:
        if child.type == ":":
            _, colon_end = _node_line_span(child)
            return colon_end

    start_line, _ = _node_line_span(class_node)
    return max(start_line, body.start_point.row + 1)


class PythonTreeSitterParser(BaseCodeParser):
    """Tree-sitter-backed Python parser extracting modules, classes, methods, and functions."""

    def __init__(
        self,
        *,
        max_chunk_lines: int = 80,
        overlap_lines: int = 15,
        max_chunk_chars: int = 3500,
    ) -> None:
        self._parser = Parser(_PY_LANGUAGE)
        self.max_chunk_lines = max_chunk_lines
        self.overlap_lines = overlap_lines
        self.max_chunk_chars = max_chunk_chars

    @property
    def language(self) -> str:
        return "Python"

    def supports_file(self, file_path: str) -> bool:
        return file_path.lower().endswith(".py")

    def _make_chunk(
        self,
        *,
        repository_id: str,
        file_path: str,
        symbol_name: str,
        symbol_type: str,
        parent_class: str,
        start_line: int,
        end_line: int,
        code: str,
    ) -> CodeChunk:
        return CodeChunk(
            chunk_id=build_chunk_id(
                repository_id,
                file_path,
                symbol_type,
                parent_class,
                symbol_name,
                start_line,
                end_line,
            ),
            repository_id=repository_id,
            file_path=file_path,
            symbol_name=symbol_name,
            symbol_type=symbol_type,
            parent_class=parent_class,
            start_line=start_line,
            end_line=end_line,
            code=code,
            embedding_text=build_embedding_text(
                file_path=file_path,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                parent_class=parent_class,
                code=code,
            ),
        )

    def _emit_function_chunks(
        self,
        *,
        repository_id: str,
        file_path: str,
        source_lines: list[str],
        outer_node: Node,
        func_node: Node,
        source_bytes: bytes,
        parent_class: str,
    ) -> list[CodeChunk]:
        symbol_name = _node_identifier_name(func_node, source_bytes)
        symbol_type = "method" if parent_class else "function"
        start_line, end_line = _node_line_span(outer_node)
        snippet_lines = source_lines[start_line - 1 : end_line]

        parts = split_lines_into_chunks(
            snippet_lines,
            start_line,
            max_lines=self.max_chunk_lines,
            overlap_lines=self.overlap_lines,
            max_chars=self.max_chunk_chars,
        )
        return [
            self._make_chunk(
                repository_id=repository_id,
                file_path=file_path,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                parent_class=parent_class,
                start_line=part_start,
                end_line=part_end,
                code=part_code,
            )
            for part_start, part_end, part_code in parts
        ]

    def _process_class(
        self,
        *,
        repository_id: str,
        file_path: str,
        source_lines: list[str],
        source_bytes: bytes,
        outer_node: Node,
        class_node: Node,
        enclosing_class: str = "",
    ) -> tuple[list[CodeChunk], int, int]:
        """Extract class summary chunk plus individual method chunks (and nested classes)."""
        raw_name = _node_identifier_name(class_node, source_bytes)
        qualified_class = f"{enclosing_class}.{raw_name}" if enclosing_class else raw_name

        cls_start, _ = _node_line_span(outer_node)
        doc_end = _extract_class_docstring_end_line(class_node)
        header_end = doc_end if doc_end is not None else _extract_class_header_end_line(class_node)
        header_end = max(cls_start, min(header_end, len(source_lines)))

        summary_code = "\n".join(source_lines[cls_start - 1 : header_end])
        chunks: list[CodeChunk] = [
            self._make_chunk(
                repository_id=repository_id,
                file_path=file_path,
                symbol_name=qualified_class,
                symbol_type="class",
                parent_class=enclosing_class,
                start_line=cls_start,
                end_line=header_end,
                code=summary_code,
            )
        ]

        func_count = 0
        cls_count = 1
        body = class_node.child_by_field_name("body")
        if body is None:
            return chunks, func_count, cls_count

        for child in body.children:
            if child.type == "ERROR":
                continue
            child_outer, child_inner = _unwrap_decorated(child)
            if child_inner.type == "function_definition":
                func_chunks = self._emit_function_chunks(
                    repository_id=repository_id,
                    file_path=file_path,
                    source_lines=source_lines,
                    outer_node=child_outer,
                    func_node=child_inner,
                    source_bytes=source_bytes,
                    parent_class=qualified_class,
                )
                chunks.extend(func_chunks)
                func_count += 1
            elif child_inner.type == "class_definition":
                nested_chunks, nested_funcs, nested_classes = self._process_class(
                    repository_id=repository_id,
                    file_path=file_path,
                    source_lines=source_lines,
                    source_bytes=source_bytes,
                    outer_node=child_outer,
                    class_node=child_inner,
                    enclosing_class=qualified_class,
                )
                chunks.extend(nested_chunks)
                func_count += nested_funcs
                cls_count += nested_classes

        return chunks, func_count, cls_count

    def _build_module_chunk(
        self,
        *,
        repository_id: str,
        file_path: str,
        source_lines: list[str],
        module_nodes: list[Node],
    ) -> Optional[CodeChunk]:
        """Build a single module-level chunk for imports and top-level statements."""
        if not module_nodes:
            return None

        line_indices: list[int] = []
        seen: set[int] = set()
        for node in module_nodes:
            s_line, e_line = _node_line_span(node)
            for line_no in range(s_line, min(e_line, len(source_lines)) + 1):
                if line_no not in seen:
                    seen.add(line_no)
                    line_indices.append(line_no)

        if not line_indices:
            return None

        line_indices.sort()
        selected_lines: list[str] = []
        selected_numbers: list[int] = []
        char_count = 0
        for line_no in line_indices:
            text = source_lines[line_no - 1]
            projected = char_count + len(text) + (1 if selected_lines else 0)
            if selected_lines and projected > self.max_chunk_chars:
                break
            selected_lines.append(text)
            selected_numbers.append(line_no)
            char_count = projected

        if not selected_lines:
            return None

        return self._make_chunk(
            repository_id=repository_id,
            file_path=file_path,
            symbol_name="<module>",
            symbol_type="module",
            parent_class="",
            start_line=selected_numbers[0],
            end_line=selected_numbers[-1],
            code="\n".join(selected_lines),
        )

    def parse_file(
        self,
        repository_id: str,
        file_path: str,
        source_code: str,
    ) -> ParseFileResult:
        """Parse a Python source file into module, class, method, and function chunks."""
        if not source_code.strip():
            return ParseFileResult(
                chunks=[],
                function_count=0,
                class_count=0,
                had_syntax_errors=False,
            )

        source_bytes = source_code.encode("utf-8")
        source_lines = source_code.splitlines()
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        had_errors = bool(root.has_error)
        if had_errors:
            err_lines = _find_error_lines(root)
            logger.warning(
                "Syntax error(s) detected in %s at lines %s; indexing valid nodes.",
                file_path,
                err_lines,
            )

        chunks: list[CodeChunk] = []
        module_nodes: list[Node] = []
        function_count = 0
        class_count = 0

        for child in root.children:
            if child.type == "ERROR":
                continue

            outer_node, inner_node = _unwrap_decorated(child)
            if inner_node.type == "function_definition":
                func_chunks = self._emit_function_chunks(
                    repository_id=repository_id,
                    file_path=file_path,
                    source_lines=source_lines,
                    outer_node=outer_node,
                    func_node=inner_node,
                    source_bytes=source_bytes,
                    parent_class="",
                )
                chunks.extend(func_chunks)
                function_count += 1
            elif inner_node.type == "class_definition":
                cls_chunks, cls_funcs, cls_classes = self._process_class(
                    repository_id=repository_id,
                    file_path=file_path,
                    source_lines=source_lines,
                    source_bytes=source_bytes,
                    outer_node=outer_node,
                    class_node=inner_node,
                )
                chunks.extend(cls_chunks)
                function_count += cls_funcs
                class_count += cls_classes
            elif child.is_named and child.type != "decorated_definition":
                module_nodes.append(child)

        module_chunk = self._build_module_chunk(
            repository_id=repository_id,
            file_path=file_path,
            source_lines=source_lines,
            module_nodes=module_nodes,
        )
        if module_chunk is not None:
            chunks.insert(0, module_chunk)

        return ParseFileResult(
            chunks=chunks,
            function_count=function_count,
            class_count=class_count,
            had_syntax_errors=had_errors,
        )
