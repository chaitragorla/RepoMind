"""Lightweight code graph (files/functions/imports/calls) for graph-expanded retrieval."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

from app.services.parser import CodeChunk
from app.services.retriever import RetrievedChunk


def node_key(file_path: str, symbol_name: str, parent_class: str = "") -> tuple[str, str, str]:
    return (file_path, symbol_name, parent_class)


def file_node_key(file_path: str) -> tuple[str, str, str]:
    return (file_path, "", "")


def chunk_node_key(chunk: CodeChunk | RetrievedChunk) -> tuple[str, str, str]:
    return node_key(chunk.file_path, chunk.symbol_name, chunk.parent_class)


@dataclass
class CodeGraph:
    repo_id: str
    nodes: dict[tuple[str, str, str], dict[str, str]] = field(default_factory=dict)
    adj: dict[tuple[str, str, str], dict[tuple[str, str, str], set[str]]] = field(default_factory=dict)

    def add_node(self, key: tuple[str, str, str], *, file_path: str, symbol_name: str, symbol_type: str, parent_class: str) -> None:
        self.nodes.setdefault(key, {
            "file_path": file_path,
            "symbol_name": symbol_name,
            "symbol_type": symbol_type,
            "parent_class": parent_class,
        })

    def add_edge(self, src: tuple[str, str, str], dst: tuple[str, str, str], kind: str) -> None:
        if src == dst:
            return
        self.adj.setdefault(src, {}).setdefault(dst, set()).add(kind)
        self.adj.setdefault(dst, {}).setdefault(src, set()).add(kind)

    def neighbors(self, key: tuple[str, str, str]) -> set[tuple[str, str, str]]:
        return set(self.adj.get(key, {}).keys())

    def to_dict(self) -> dict[str, object]:
        return {
            "repo_id": self.repo_id,
            "nodes": {"|".join(k): v for k, v in self.nodes.items()},
            "edges": [
                {"src": "|".join(src), "dst": "|".join(dst), "kinds": sorted(kinds)}
                for src, dsts in self.adj.items()
                for dst, kinds in dsts.items()
                if src <= dst
            ],
        }

    @staticmethod
    def _key_from_str(value: str) -> tuple[str, str, str]:
        parts = value.split("|")
        return (parts[0], parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else "")

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "CodeGraph":
        graph = cls(repo_id=str(raw.get("repo_id", "")))
        for key_str, meta in (raw.get("nodes") or {}).items():
            key = cls._key_from_str(key_str)
            graph.nodes[key] = dict(meta)  # type: ignore[arg-type]
        for edge in raw.get("edges") or []:  # type: ignore[union-attr]
            src = cls._key_from_str(str(edge["src"]))
            dst = cls._key_from_str(str(edge["dst"]))
            for kind in edge.get("kinds", []):
                graph.add_edge(src, dst, str(kind))
        return graph


class _ImportCallVisitor(ast.NodeVisitor):
    def __init__(self, graph: CodeGraph, file_path: str, leaf_to_keys: dict[str, list[tuple[str, str, str]]]) -> None:
        self.graph = graph
        self.file_path = file_path
        self.leaf_to_keys = leaf_to_keys
        self.stack: list[tuple[str, str, str] | None] = []
        self.file_key = file_node_key(file_path)

    def _current_key(self) -> tuple[str, str, str]:
        for item in reversed(self.stack):
            if item is not None:
                return item
        return self.file_key

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        key = node_key(self.file_path, node.name, self._qualified_parent())
        self.graph.add_node(key, file_path=self.file_path, symbol_name=node.name, symbol_type="class", parent_class=self._qualified_parent())
        self.graph.add_edge(self.file_key, key, "contains")
        self.stack.append(key)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = self._qualified_parent()
        key = node_key(self.file_path, node.name, parent)
        self.graph.add_node(key, file_path=self.file_path, symbol_name=node.name, symbol_type="method" if parent else "function", parent_class=parent)
        self.graph.add_edge(self.file_key, key, "contains")
        self.stack.append(key)
        self.generic_visit(node)
        self.stack.pop()

    def _qualified_parent(self) -> str:
        names = [item[1] for item in self.stack if item is not None]
        return ".".join(names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add_import(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level:
            module = f"{self.file_path.rsplit('/', 1)[0]}/{module}".strip("/")
        self._add_import(module)
        self.generic_visit(node)

    def _add_import(self, module: str) -> None:
        if not module:
            return
        candidates = [
            module.replace(".", "/") + ".py",
            module.replace(".", "/") + "/__init__.py",
        ]
        for rel in candidates:
            rel = rel.lstrip("./")
            if rel in self.graph.nodes or any(k[0] == rel for k in self.leaf_to_keys.values() for k in k):
                pass
        # Edges are added after all files are known via module_to_file in build_code_graph.

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = ""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name:
            caller = self._current_key()
            same_file = [k for k in self.leaf_to_keys.get(name, []) if k[0] == self.file_path]
            targets = same_file or self.leaf_to_keys.get(name, [])[:3]
            for target in targets:
                self.graph.add_edge(caller, target, "calls")
        self.generic_visit(node)


def _module_to_file(module: str, known_files: set[str]) -> Optional[str]:
    base = module.replace(".", "/")
    for candidate in (base + ".py", base + "/__init__.py"):
        if candidate in known_files:
            return candidate
    return None


def build_code_graph(repo_id: str, chunks: Sequence[CodeChunk], sources: dict[str, str]) -> CodeGraph:
    graph = CodeGraph(repo_id=repo_id)
    known_files = set(sources.keys())

    # Nodes + contains edges from parsed chunks (Tree-sitter output).
    for chunk in chunks:
        if chunk.symbol_name == "<module>":
            continue
        key = chunk_node_key(chunk)
        graph.add_node(key, file_path=chunk.file_path, symbol_name=chunk.symbol_name, symbol_type=chunk.symbol_type, parent_class=chunk.parent_class)
        graph.add_edge(file_node_key(chunk.file_path), key, "contains")

    leaf_to_keys: dict[str, list[tuple[str, str, str]]] = {}
    for key, meta in graph.nodes.items():
        leaf = key[1].split(".")[-1]
        leaf_to_keys.setdefault(leaf, []).append(key)

    # Imports: file -> file edges.
    for rel, source in sources.items():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = _module_to_file(alias.name, known_files)
                    if target:
                        graph.add_edge(file_node_key(rel), file_node_key(target), "imports")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = f"{rel.rsplit('/', 1)[0]}/{module}".strip("/")
                target = _module_to_file(module, known_files)
                if target:
                    graph.add_edge(file_node_key(rel), file_node_key(target), "imports")

    # Calls: function/method -> function/method edges.
    for rel, source in sources.items():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        visitor = _ImportCallVisitor(graph, rel, leaf_to_keys)
        visitor.visit(tree)

    return graph


class GraphStore:
    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = persist_dir

    def _path(self, repo_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", repo_id)
        return self.persist_dir / f"{safe}.json"

    def save(self, graph: CodeGraph) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._path(graph.repo_id).write_text(json.dumps(graph.to_dict()), encoding="utf-8")

    def load(self, repo_id: str) -> Optional[CodeGraph]:
        path = self._path(repo_id)
        if not path.exists():
            return None
        return CodeGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def delete(self, repo_id: str) -> None:
        path = self._path(repo_id)
        if path.exists():
            path.unlink()


class GraphExpander:
    """Boosts retrieved chunks that are graph neighbors of the top seed hits."""

    def __init__(self, store: GraphStore, *, seed_count: int = 3, boost_per_edge: float = 0.005, same_file_boost: float = 0.001) -> None:
        self.store = store
        self.seed_count = seed_count
        self.boost_per_edge = boost_per_edge
        self.same_file_boost = same_file_boost

    def expand(
        self,
        repository_id: str,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        graph = self.store.load(repository_id)
        if graph is None:
            return list(chunks[:top_k])

        chunk_keys = [chunk_node_key(c) for c in chunks]
        seeds = chunk_keys[: self.seed_count]
        seed_files = {key[0] for key in seeds}
        neighbor_boost: dict[tuple[str, str, str], float] = {}
        for seed in seeds:
            for neighbor in graph.neighbors(seed):
                neighbor_boost[neighbor] = neighbor_boost.get(neighbor, 0.0) + self.boost_per_edge

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk, key in zip(chunks, chunk_keys):
            base = chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score
            boost = neighbor_boost.get(key, 0.0)
            if key[0] in seed_files:
                boost += self.same_file_boost
            scored.append((base + boost, chunk))

        # Preserve the fused head order; use graph evidence only to fill tail slots.
        head_n = max(0, min(top_k - 1, len(chunks)))
        head = [replace(chunk, rank=rank) for rank, chunk in enumerate(chunks[:head_n], start=1)]
        tail = sorted(scored[head_n:], key=lambda item: (item[0], item[1].rrf_score), reverse=True)
        result = head + [
            replace(chunk, rank=head_n + idx)
            for idx, (_score, chunk) in enumerate(tail[: max(0, top_k - head_n)], start=1)
        ]
        return result[:top_k]
