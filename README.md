# RepoMind

AI-powered GitHub Codebase Q&A Assistant built with Python 3.11, FastAPI, Tree-sitter, `BAAI/bge-small-en-v1.5`, ChromaDB, `rank_bm25`, Google Gemini, and React + Tailwind CSS.

> **Deployment Status**: RepoMind is prepared for local execution (macOS Apple Silicon / Linux) and containerized deployment via Docker Compose. It is not publicly hosted or deployed.

---

## Problem Statement

Reading unfamiliar Python repositories takes significant time: standard keyword grep misses conceptual questions (*"Where is authentication handled?"*), while pure semantic search can miss exact identifier names (`_decode_base64url_segment`, `getCurrentUser`). Sending an entire codebase to an LLM is expensive, hits context limits, and increases hallucinations.

RepoMind solves this by combining **AST-aware Python parsing**, **hybrid retrieval (dense vector + code-aware BM25 fused with Reciprocal Rank Fusion)**, **raw-score evidence gating**, and **grounded Gemini generation with verified file paths and line numbers**.

---

## Features

- **Safe Public GitHub Ingestion**: Accepts only `https://github.com/owner/repo` URLs; performs shallow clones (`--depth 1`, `GIT_TERMINAL_PROMPT=0`, no submodules, hooks disabled) into temporary directories cleaned up in `finally` blocks; enforces repo size (`100 MB`), file size (`500 KB`), file count (`2,000`), and path-traversal/symlink-escape protections; never executes repository code.
- **AST-Aware Python Parsing (Tree-sitter)**: Extracts module-level code, class summary chunks (signature + docstring), individual methods, and top-level functions (including decorators and `async def`), splits large functions into overlapping chunks, and preserves exact 1-based line numbers.
- **Per-Repository Isolation**: Separate ChromaDB cosine collections, persisted per-repo BM25 JSON indexes, and repository-scoped SQLite conversations/messages. Re-indexing replaces prior data without duplicates; deletion cleans all stores.
- **Hybrid Search + RRF**: Combines `BAAI/bge-small-en-v1.5` cosine similarity with code-aware BM25 tokenization (`snake_case` + `camelCase` splitting plus full identifier retention) using Reciprocal Rank Fusion (`k=60`).
- **Grounded Gemini RAG + Prompt Injection Defense**: Wraps retrieved code inside untrusted-data delimiters, enforces strict instruction hierarchy, limits context size, retries transient errors with backoff, and abstains cleanly when raw retrieval scores fall below calibrated thresholds.
- **Multi-Turn Conversations**: Rewrites follow-up questions using chat history only (never injecting stale code chunks) and runs fresh retrieval on every turn.
- **Retrieval Evaluation Module**: Benchmarks Vector-only vs Hybrid retrieval against pinned-commit datasets using file+symbol-deduplicated `Recall@5` and `MRR`, plus negative-query threshold calibration.
- **4-Page Dark Developer UI**: Dashboard, Add Repository (live job polling), Repository Workspace (chat + clickable citations + syntax-highlighted Retrieved Code panel), and Evaluation.

---

## Architecture Diagram

```mermaid
flowchart LR
    U["Public GitHub URL"] --> V["URL Validator & Safe Shallow Clone"]
    V --> D["Path-Safe Python File Discovery"]
    D --> P["Tree-sitter Python Parser & Chunker"]
    P --> E["BAAI/bge-small-en-v1.5 Embedder"]
    P --> B["Code-Aware BM25 Indexer"]
    E --> C[("ChromaDB (Per-Repo Collection)")]
    B --> BF[("BM25 Index (Per-Repo JSON)")]
    P --> S[("SQLite (Repos, Jobs, Chats, Eval)")]

    Q["User Question"] --> RW["Follow-up Rewriter (History Only)"]
    RW --> QE["Query Prefix + BGE Embedding"]
    RW --> QB["Code-Aware BM25 Query"]
    QE --> C
    QB --> BF
    C --> RRF["Reciprocal Rank Fusion (k=60) -> Top 5"]
    BF --> RRF
    RRF --> GATE{"Raw Score >= Threshold?"}
    GATE -- "No" --> ABS["Abstain (No Gemini Call)"]
    GATE -- "Yes" --> GEM["Hardened Gemini RAG + Citations"]
```

---

## Workflows

### 1. Repository Indexing Workflow
1. Validate URL (`https://github.com/owner/repo`) and enqueue a background job in SQLite (`queued`).
2. Clone with `git clone --depth 1 --no-recurse-submodules -c core.hooksPath=/dev/null` and `GIT_TERMINAL_PROMPT=0` inside an isolated temp directory; enforce `100 MB` limit.
3. Discover `.py` files with `followlinks=False` and `is_relative_to(root_real)` containment checks; skip `.git`, `node_modules`, `dist`, `build`, virtualenvs, binaries, and files `> 500 KB` (up to `2,000` files).
4. Parse with `PythonTreeSitterParser` into module, class, method, and function chunks with exact 1-based line spans.
5. Embed `file_path + parent_class + symbol_name + symbol_type + code` using normalized `BAAI/bge-small-en-v1.5`; store original code + metadata in ChromaDB and build the per-repo BM25 index.
6. Update SQLite counts (`file_count`, `function_count`, `class_count`, `chunk_count`) and remove the temporary clone directory in `finally`.

### 2. Question Answering Workflow
1. If the conversation has prior turns, rewrite the follow-up into a standalone question using prior chat text only (no old source code).
2. Embed the standalone query prefixed with `Represent this sentence for searching relevant passages: ` and run vector search + BM25 search, fused via RRF (`k=60`) to the top 5 chunks.
3. Check raw `vector_similarity` / `bm25_score` (never RRF score) against calibrated thresholds. If below threshold, return `"I couldn't find sufficient evidence in this repository to answer that question."` without calling Gemini.
4. Otherwise wrap the retrieved chunks in `<<<UNTRUSTED_REPOSITORY_CODE_START>>>` delimiters within `MAX_CONTEXT_CHARS` and call Gemini (`google-genai`).
5. Persist user message, answer, grounded citations, and retrieved chunks in SQLite.

---

## Technology Stack & Version Pinning

### Backend (`Python 3.11`)
| Package | Version | Rationale |
| :--- | :--- | :--- |
| `fastapi` | `0.168.1` | Async/sync REST API + background tasks + Pydantic v2 integration |
| `uvicorn[standard]` | `0.55.0` | ASGI server |
| `pydantic` / `pydantic-settings` | `2.14.4` / `2.16.3` | Typed validation and `.env` loading (`pydantic-settings` separated in v2) |
| `google-genai` | `3.8.0` | Official unified Gemini Python SDK (replaces deprecated `google-generativeai`) |
| `tree-sitter` / `tree-sitter-python` | `0.25.0` / `0.25.0` | Pinned because `0.22+` removed `set_language`/`build_library` in favor of `Parser(Language(tspython.language()))`; core and grammar ABI match at `0.25.0` |
| `sentence-transformers` | `6.3.0` | Runs `BAAI/bge-small-en-v1.5` on CPU or Apple Silicon MPS without GPU requirements |
| `chromadb` | `1.5.9` | Pinned because Chroma changed persistence and Pydantic requirements significantly between `0.3`, `0.4/0.5`, and `1.x` |
| `rank-bm25` | `0.2.2` | Lightweight `BM25Okapi` lexical scoring |
| `pytest` / `httpx` | `8.3.5` / `0.28.1` | Automated test suite (`httpx` pinned explicitly since `google-genai` v3 uses `httpx2`) |

### Frontend
- `react` / `react-dom` `19.3.1`, `vite` `8.4.3`, `tailwindcss` / `@tailwindcss/vite` `4.3.5`, `lucide-react` `1.91.0`.

---

## Setup Instructions

### Option A: Local Setup on macOS Apple Silicon (No GPU Required)

**Prerequisites**: Python 3.11, Node.js >= 20, `git`, and a Google Gemini API key.

1. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=<your-real-key>
   ```

2. **Backend setup**:
   ```bash
   cd backend
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   ```
   *(If `python3.11` is not installed globally, `uv venv --python 3.11 .venv` provisions Python 3.11 cleanly.)*

3. **Frontend setup** (in a second terminal):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

4. **Run automated backend tests**:
   ```bash
   cd backend
   .venv/bin/python -m pytest -v
   ```

### Option B: Docker + Docker Compose

1. Create `.env` from `.env.example` and set `GEMINI_API_KEY`.
2. Build and start both containers with persistent volumes for SQLite, ChromaDB, BM25 indexes, and HuggingFace model weights:
   ```bash
   docker compose up --build -d
   ```
3. Open `http://localhost:3000` (Nginx serves the production React build and proxies `/api/` to `backend:8000`).
4. Stop containers (data persists in named Docker volumes):
   ```bash
   docker compose down
   ```

---

## Environment Configuration

All settings are configured via `.env` (see [.env.example](file:///Users/chaitragorla/Desktop/RepoMind/.env.example)):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (backend-only, never exposed to frontend) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Request timeout in seconds |
| `GEMINI_MAX_RETRIES` | `3` | Max exponential-backoff retries on transient errors / 429s |
| `MAX_CONTEXT_CHARS` | `24000` | Max character budget for retrieved code sent to Gemini |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `SQLITE_DB_PATH` | `./data/repomind.db` | SQLite database file path |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB persistence directory |
| `BM25_PERSIST_DIR` | `./data/bm25` | Per-repo BM25 index directory |
| `MAX_REPO_SIZE_MB` | `100` | Maximum cloned repository size |
| `MAX_FILE_SIZE_KB` | `500` | Maximum single source file size |
| `MAX_FILES_INDEXED` | `2000` | Maximum Python files indexed per repo |
| `CLONE_TIMEOUT_SECONDS` | `60` | `git clone` timeout |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformer embedding model |
| `EMBEDDING_DEVICE` | `auto` | `auto` (`mps` on Apple Silicon if available, else `cpu`), `cpu`, or `mps` |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `TOP_K_RESULTS` | `5` | Number of final chunks retrieved |
| `EVIDENCE_VECTOR_THRESHOLD` | `0.66` | Raw cosine similarity gate before calling Gemini |
| `EVIDENCE_BM25_THRESHOLD` | `15.0` | Raw BM25 fallback gate before calling Gemini |

---

## API Documentation

| Method & Path | Description |
| :--- | :--- |
| `GET /api/health` | Health status, SQLite check, `gemini_configured` boolean, active limits |
| `POST /api/repositories` | Validate `https://github.com/owner/repo` and enqueue background indexing (`202 Accepted`) |
| `GET /api/repositories` | List all repositories with file/function/class/chunk counts and latest job |
| `GET /api/repositories/{repo_id}` | Get repository details and status |
| `GET /api/jobs/{job_id}` | Poll background indexing progress (`0–100%`) and stage |
| `DELETE /api/repositories/{repo_id}` | Delete SQLite records, ChromaDB collection, BM25 index, and temp files |
| `POST /api/repositories/{repo_id}/search` | Direct `vector` or `hybrid` retrieval returning top-K chunks with ranks and scores |
| `POST /api/repositories/{repo_id}/conversations` | Create a repository-scoped conversation |
| `GET /api/repositories/{repo_id}/conversations` | List conversations for a repository |
| `GET /api/conversations/{conversation_id}` | Get conversation messages, citations, and retrieved chunks |
| `DELETE /api/conversations/{conversation_id}/messages` | Clear messages inside a conversation |
| `DELETE /api/conversations/{conversation_id}` | Delete a conversation |
| `POST /api/repositories/{repo_id}/ask` | Ask a question (or follow-up) with fresh retrieval, abstention gate, and Gemini RAG |
| `GET /api/evaluation/datasets` | List benchmark datasets |
| `POST /api/evaluation/run` | Run `vector`, `hybrid`, or `both` retrieval evaluation and persist to SQLite |
| `GET /api/evaluation/history` | List stored evaluation runs |

---

## Evaluation Methodology & Actual Results

### Methodology
- **Benchmark Repository**: [`jpadilla/pyjwt`](https://github.com/jpadilla/pyjwt) pinned at exact commit SHA `0d231bfe088fc9af9a102ad04533daa50cbb2ac5` (`git init`, `git fetch --depth 1`, `git checkout FETCH_HEAD`).
- **Dataset** ([pyjwt_benchmark.json](file:///Users/chaitragorla/Desktop/RepoMind/backend/app/evaluation/datasets/pyjwt_benchmark.json)):
  - **40 positive questions** drafted by reading the actual source code, each allowing one or more acceptable `(file_path, symbol_name)` pairs. Marked `verified: false` (**unverified**) until manual developer review.
  - **10 negative out-of-scope questions** used solely to calibrate the insufficient-evidence threshold (excluded from Recall@5 and MRR).
- **Relevance & Deduplication**: A result counts as relevant only when **both** `file_path` and `symbol_name` match an accepted label. Top-5 results are deduplicated by `(file_path, symbol_name)` before computing `Recall@5` and `MRR` so multi-chunk large functions do not distort ranks.

### Actual Observed Results (`pyjwt-pinned-v1`, 40 unverified questions)

| Search Method | Dataset Size | Label Status | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| Vector-only (`BAAI/bge-small-en-v1.5`) | 40 | unverified | `0.9750` (39/40) | `0.8508` |
| Hybrid (`Vector + BM25 + RRF k=60`) | 40 | unverified | `0.9750` (39/40) | `0.9042` |

- Hybrid search improved MRR by **`+0.0534`** over vector-only retrieval by promoting exact method/symbol matches into rank #1.
- **Threshold Calibration Sweep** (40 positive vs 10 negative questions):
  - `0.55` cosine: `100.0%` positive pass, `0.0%` negative abstain
  - `0.60` cosine: `100.0%` positive pass, `70.0%` negative abstain
  - `0.65` cosine: `100.0%` positive pass, `80.0%` negative abstain
  - `0.70` cosine: `95.0%` positive pass, `100.0%` negative abstain
  - Observed negative scores ranged `0.5696–0.6596` (cosine) and `5.15–11.43` (BM25). Based on this sweep, `EVIDENCE_VECTOR_THRESHOLD=0.66` and `EVIDENCE_BM25_THRESHOLD=15.0` were chosen to reject all 10 negative queries while keeping valid queries above the gate.

---

## Agentic & Graph-Augmented Retrieval (Phases 2–4)

Phase 1 added the rigorous eval harness (`pyjwt-agentic-v1`, 50 labeled questions, dev/holdout splits, answer correctness, citation P/R/F1, latency, tokens). Phases 2–4 add optional retrieval/agent upgrades behind flags:

- **Phase 2 — Cross-encoder reranker**: `app/services/reranker.py` wraps `sentence-transformers.CrossEncoder` (`RERANKER_MODEL`, default `BAAI/bge-reranker-base`). Enable with `--rerank` / `use_rerank=true`; it rescores the top `RERANKER_TOP_N` RRF candidates before final top-k.
- **Phase 3 — Code graph + graph-expanded retrieval**: `app/services/code_graph.py` builds a per-repo NetworkX-style adjacency graph from Tree-sitter chunks plus `ast` imports/calls, persisted by `GraphStore` under `GRAPH_PERSIST_DIR`. `GraphExpander` boosts chunks adjacent to the top seed hits. Enable with `--graph` / `use_graph=true`.
- **Phase 4 — Gemini function-calling agent**: `app/services/agent.py` exposes read-only tools `search_code`, `open_file`, and `find_callers`, capped by `AGENT_MAX_STEPS` (default 5). Enable for answer evals with `--agent` / `use_agent=true`.

### Ablation results so far (`pyjwt-agentic-v1`, retrieval only)

| Variant | Split | Mode | Recall@5 | MRR | Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| baseline | dev | hybrid | 0.9706 | 0.8578 | Phase 1 baseline |
| baseline | holdout | hybrid | 1.0000 | 1.0000 | Phase 1 baseline |
| graph-hybrid-v1 | dev | hybrid | 0.9706 | 0.6799 | aggressive boost regressed MRR |
| graph-hybrid-v1 | holdout | hybrid | 0.8125 | 0.6063 | aggressive boost regressed holdout |
| graph-hybrid-v2 | dev | hybrid | 1.0000 | 0.8637 | preserves fused head; graph fills tail slot |
| graph-hybrid-v2 | holdout | hybrid | 1.0000 | 1.0000 | matches baseline on holdout |
| rerank-hybrid | dev | hybrid | 0.9706 | 0.8603 | small MRR gain, ~2.7s/query CPU latency |
| rerank-hybrid | holdout | hybrid | 0.9375 | 0.8906 | holdout Recall@5 regressed vs baseline |

Reranker retrieval ablations are recorded above; agent answer-quality runs are implemented but were not benchmarked in this pass — run them with `--agent` once API budget allows.

---

## Design Decisions

- **Why Tree-sitter over fixed-size chunks**: Fixed-size character/token slicing cuts mid-function, drops decorators (like `@router.post("/login")`), and creates inaccurate line boundaries. Tree-sitter parses Python's concrete syntax tree to isolate whole classes, methods, functions, and module headers while keeping exact 1-based line numbers.
- **Why vector search**: Natural-language questions (*"How does PyJWT check expiration leeway?"*) often use different wording from code identifiers (`_validate_exp`, `now - leeway`). Normalized `BAAI/bge-small-en-v1.5` embeddings match intent semantically.
- **Why BM25**: Dense embeddings can struggle on exact symbol names, error codes, or acronyms (`_decode_base64url_segment`, `kid`, `jti`). Code-aware BM25 (`snake_case` + `camelCase` splitting plus full identifier tokens) gives exact lexical precision.
- **Why RRF**: Vector cosine similarity (`[-1, 1]`) and Okapi BM25 scores (`[0, inf)`) live on incompatible scales. Reciprocal Rank Fusion (`1 / (60 + rank)`) combines both rankings cleanly without fragile score normalization.
- **Why RAG**: Retrieving only the top 5 relevant chunks keeps prompts compact, enforces repository isolation, and prevents the LLM from guessing unseen codebase behavior.
- **Why citations**: Grounded file paths, symbol names, and line ranges let engineers immediately verify every claim against the real source code in the Retrieved Code panel.
- **Why an insufficient-evidence fallback**: Applying a calibrated raw-score gate (`vector_similarity >= 0.66` or `bm25_score >= 15.0`, never RRF rank scores) stops out-of-scope questions before calling Gemini, reducing hallucination risk and unnecessary API calls.

---

## Limitations

- **Python-only in V1**: `BaseCodeParser` is designed for multi-language expansion, but only `PythonTreeSitterParser` is implemented in V1.
- **Unverified Benchmark Labels**: The 40 questions in `pyjwt_benchmark.json` were drafted directly from source code and remain marked `unverified` pending human sign-off.
- **In-Process Background Jobs**: FastAPI `BackgroundTasks` runs indexing in-process; restarting the backend mid-job leaves that job marked `running` until re-indexed.
- **Optional Reranker/Graph/Agent**: Cross-encoder reranking, graph-expanded retrieval, and the Gemini function-calling agent are implemented behind flags, but only graph-expanded retrieval has been benchmarked so far (it regressed MRR/holdout recall and needs tuning).
- **Manual Answer Quality Review**: Retrieval evaluation measures `Recall@5` and `MRR` only; answer explanation quality requires manual spot checks with a live `GEMINI_API_KEY`.

---

## Future Improvements

- Add Tree-sitter parsers behind `BaseCodeParser` for TypeScript/JavaScript, Go, and Rust.
- Tune graph-expansion boost/seed counts and rerun dev/holdout ablations for reranker and agent variants.
- Support streaming Gemini responses over SSE for faster perceived latency.
- Move background indexing to a dedicated worker queue for restart resilience.
- Add automated LLM faithfulness spot-check tooling alongside retrieval benchmarks.

---

## Screenshots

*(Placeholder — replace with real captures once running the UI locally or via Docker.)*

- Dashboard: `docs/screenshots/dashboard-placeholder.png` *(placeholder)*
- Add Repository & Live Indexing Progress: `docs/screenshots/add-repository-placeholder.png` *(placeholder)*
- Repository Workspace (Chat, Clickable Citations & Retrieved Code): `docs/screenshots/workspace-placeholder.png` *(placeholder)*
- Evaluation Comparison & History: `docs/screenshots/evaluation-placeholder.png` *(placeholder)*
