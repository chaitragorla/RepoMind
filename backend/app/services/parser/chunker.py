"""Code-aware chunking utilities preserving exact 1-based line numbers."""

import hashlib


def build_chunk_id(
    repository_id: str,
    file_path: str,
    symbol_type: str,
    parent_class: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
) -> str:
    """Generate a deterministic, collision-free chunk identifier."""
    raw = f"{repository_id}:{file_path}:{symbol_type}:{parent_class}:{symbol_name}:{start_line}-{end_line}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{repository_id}_{digest}_{start_line}_{end_line}"


def build_embedding_text(
    *,
    file_path: str,
    symbol_name: str,
    symbol_type: str,
    parent_class: str,
    code: str,
) -> str:
    """Build enriched text for embedding while keeping original code separate."""
    class_label = parent_class if parent_class else "None"
    return (
        f"File: {file_path}\n"
        f"Class: {class_label}\n"
        f"Symbol: {symbol_name}\n"
        f"Type: {symbol_type}\n\n"
        f"{code}"
    )


def split_lines_into_chunks(
    lines: list[str],
    start_line: int,
    *,
    max_lines: int = 80,
    overlap_lines: int = 15,
    max_chars: int = 3500,
) -> list[tuple[int, int, str]]:
    """Split a block of lines into overlapping chunks while keeping exact line numbers.

    Returns a list of (part_start_line, part_end_line, part_code) tuples.
    """
    if not lines:
        return []

    full_code = "\n".join(lines)
    if len(lines) <= max_lines and len(full_code) <= max_chars:
        return [(start_line, start_line + len(lines) - 1, full_code)]

    parts: list[tuple[int, int, str]] = []
    idx = 0
    total = len(lines)
    safe_overlap = max(0, min(overlap_lines, max_lines - 1))

    while idx < total:
        end_idx = min(idx + max_lines, total)
        # Shrink end_idx if character cap is exceeded, keeping at least 1 line.
        while end_idx > idx + 1 and len("\n".join(lines[idx:end_idx])) > max_chars:
            end_idx -= 1

        part_start = start_line + idx
        part_end = start_line + end_idx - 1
        parts.append((part_start, part_end, "\n".join(lines[idx:end_idx])))

        if end_idx >= total:
            break

        next_idx = max(idx + 1, end_idx - safe_overlap)
        idx = next_idx

    return parts
