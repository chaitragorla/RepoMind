"""Phase 2-4 tests: reranker, code graph expansion, and agent read-only tools."""

from types import SimpleNamespace

from app.services.code_graph import GraphExpander, GraphStore, build_code_graph
from app.services.reranker import build_rerank_passage
from app.services.retriever import HybridRetriever, RetrievedChunk


def _chunk(cid, file_path, symbol, parent="", start=1, end=5, rrf=0.01, rank=1):
    return RetrievedChunk(
        chunk_id=cid,
        repository_id="repo",
        file_path=file_path,
        symbol_name=symbol,
        symbol_type="function",
        parent_class=parent,
        start_line=start,
        end_line=end,
        code=f"def {symbol}():\n    return '{cid}'\n",
        retrieval_method="hybrid",
        methods=["vector", "bm25"],
        rrf_score=rrf,
        rank=rank,
    )


class FakeReranker:
    def __init__(self, preferred: str):
        self.preferred = preferred

    def score_pairs(self, pairs):
        return [1.0 if self.preferred in passage else 0.0 for _q, passage in pairs]


def test_cross_encoder_reranker_reorders_candidates() -> None:
    retriever = HybridRetriever(
        embedder=None,  # type: ignore[arg-type]
        vector_store=None,  # type: ignore[arg-type]
        bm25_store=None,  # type: ignore[arg-type]
        reranker=FakeReranker("target"),
        rerank_top_n=10,
    )
    chunks = [
        _chunk("c1", "a.py", "alpha", rrf=0.05, rank=1),
        _chunk("c2", "b.py", "target", rrf=0.01, rank=2),
        _chunk("c3", "c.py", "gamma", rrf=0.02, rank=3),
    ]
    # Make the middle chunk contain the preferred token in its passage.
    chunks[1] = RetrievedChunk(**{**chunks[1].__dict__, "code": "target implementation"})
    reranked = retriever._rerank("find target", chunks, top_k=3)
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rerank_score == 1.0
    assert build_rerank_passage(chunks[0]).startswith("a.py")


def test_code_graph_builds_contains_imports_and_calls() -> None:
    sources = {
        "jwt/api.py": "import jwt.utils\n\ndef encode():\n    return utils.base64url_encode(b'x')\n",
        "jwt/utils.py": "def base64url_encode(data):\n    return data\n",
    }
    chunks = [
        SimpleNamespace(file_path="jwt/api.py", symbol_name="encode", symbol_type="function", parent_class="", chunk_id="c1"),
        SimpleNamespace(file_path="jwt/utils.py", symbol_name="base64url_encode", symbol_type="function", parent_class="", chunk_id="c2"),
    ]
    graph = build_code_graph("repo", chunks, sources)
    encode_key = ("jwt/api.py", "encode", "")
    utils_key = ("jwt/utils.py", "base64url_encode", "")
    assert encode_key in graph.nodes and utils_key in graph.nodes
    assert ("jwt/api.py", "", "") in graph.neighbors(encode_key)  # contains edge
    assert utils_key in graph.neighbors(encode_key)  # calls edge


def test_graph_expander_boosts_neighbor_chunks(tmp_path) -> None:
    sources = {
        "a.py": "def caller():\n    return helper()\n",
        "b.py": "def helper():\n    return 1\n",
    }
    chunks = [
        SimpleNamespace(file_path="a.py", symbol_name="caller", symbol_type="function", parent_class="", chunk_id="c1"),
        SimpleNamespace(file_path="b.py", symbol_name="helper", symbol_type="function", parent_class="", chunk_id="c2"),
    ]
    graph = build_code_graph("repo", chunks, sources)
    store = GraphStore(tmp_path)
    store.save(graph)

    seed = _chunk("c1", "a.py", "caller", rrf=0.03, rank=1)
    unrelated = [
        _chunk(f"u{i}", f"u{i}.py", f"other{i}", rrf=0.028 - i * 0.0001, rank=i + 2)
        for i in range(4)
    ]
    neighbor = _chunk("c2", "b.py", "helper", rrf=0.027, rank=6)
    expanded = GraphExpander(store).expand("repo", "q", [seed, *unrelated, neighbor], top_k=3)
    assert expanded[0].chunk_id == "c1"  # fused head order is preserved
    assert expanded[-1].chunk_id == "c2"  # graph neighbor fills the tail slot


def test_agent_open_file_and_search_tools_are_read_only(tmp_path) -> None:
    from app.services.agent import AgentService

    vector_store = SimpleNamespace(
        get_repository_chunks=lambda repo_id: [
            SimpleNamespace(
                chunk_id="c1",
                repository_id=repo_id,
                file_path="jwt/api.py",
                symbol_name="encode",
                symbol_type="function",
                parent_class="",
                start_line=1,
                end_line=3,
                code="def encode():\n    pass\n",
            )
        ]
    )
    agent = AgentService(
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        retriever=SimpleNamespace(),  # type: ignore[arg-type]
        vector_store=vector_store,  # type: ignore[arg-type]
        bm25_store=SimpleNamespace(),  # type: ignore[arg-type]
    )
    opened = agent._tool_open_file("repo", {"file_path": "jwt/api.py", "start_line": 1, "end_line": 3})
    assert opened["file_path"] == "jwt/api.py"
    assert opened["chunks"][0]["symbol"] == "encode"
    missing = agent._tool_open_file("repo", {"file_path": "nope.py"})
    assert "error" in missing
