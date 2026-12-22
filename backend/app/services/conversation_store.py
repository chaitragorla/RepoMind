"""SQLite persistence for repository-scoped conversations and messages."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Optional
import uuid

from app.database import get_db_connection
from app.models.chat import (
    CitationSchema,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    MessageResponse,
)
from app.models.search import SearchResultChunk
from app.services.rag_service import Citation, RagAnswer
from app.services.retriever import RetrievedChunk


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _citation_to_dict(c: Citation) -> dict[str, object]:
    return {
        "chunk_id": c.chunk_id,
        "file_path": c.file_path,
        "symbol_name": c.symbol_name,
        "symbol_type": c.symbol_type,
        "parent_class": c.parent_class,
        "start_line": c.start_line,
        "end_line": c.end_line,
        "retrieval_method": c.retrieval_method,
        "vector_similarity": c.vector_similarity,
        "bm25_score": c.bm25_score,
    }


def _chunk_to_dict(chunk: RetrievedChunk) -> dict[str, object]:
    return {
        "chunk_id": chunk.chunk_id,
        "repository_id": chunk.repository_id,
        "file_path": chunk.file_path,
        "symbol_name": chunk.symbol_name,
        "symbol_type": chunk.symbol_type,
        "parent_class": chunk.parent_class,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "code": chunk.code,
        "retrieval_method": chunk.retrieval_method,
        "methods": chunk.methods,
        "vector_rank": chunk.vector_rank,
        "bm25_rank": chunk.bm25_rank,
        "vector_similarity": chunk.vector_similarity,
        "bm25_score": chunk.bm25_score,
        "rrf_score": chunk.rrf_score,
        "rank": chunk.rank,
    }


def _row_to_message(row: sqlite3.Row) -> MessageResponse:
    raw_citations = json.loads(row["citations_json"] or "[]")
    raw_chunks = json.loads(row["retrieved_chunks_json"] or "[]")
    return MessageResponse(
        id=row["id"],
        conversation_id=row["conversation_id"],
        role=row["role"],
        content=row["content"],
        citations=[CitationSchema(**item) for item in raw_citations],
        retrieved_chunks=[SearchResultChunk(**item) for item in raw_chunks],
        created_at=row["created_at"],
    )


class ConversationStore:
    """Manages conversations and messages in SQLite with strict repository scoping."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def create_conversation(
        self,
        repository_id: str,
        title: str = "New Conversation",
    ) -> ConversationDetailResponse:
        conv_id = str(uuid.uuid4())
        now = _utc_now()
        with get_db_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, repository_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, repository_id, title.strip() or "New Conversation", now, now),
            )
        return ConversationDetailResponse(
            id=conv_id,
            repository_id=repository_id,
            title=title.strip() or "New Conversation",
            created_at=now,
            updated_at=now,
            messages=[],
        )

    def list_conversations(self, repository_id: str) -> list[ConversationSummaryResponse]:
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.repository_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """,
                (repository_id,),
            ).fetchall()
        return [
            ConversationSummaryResponse(
                id=row["id"],
                repository_id=row["repository_id"],
                title=row["title"],
                message_count=int(row["message_count"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> Optional[ConversationDetailResponse]:
        with get_db_connection(self.db_path) as conn:
            conv_row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conv_row is None:
                return None
            msg_rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        return ConversationDetailResponse(
            id=conv_row["id"],
            repository_id=conv_row["repository_id"],
            title=conv_row["title"],
            created_at=conv_row["created_at"],
            updated_at=conv_row["updated_at"],
            messages=[_row_to_message(r) for r in msg_rows],
        )

    def clear_messages(self, conversation_id: str) -> bool:
        now = _utc_now()
        with get_db_connection(self.db_path) as conn:
            exists = conn.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if exists is None:
                return False
            conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            conn.execute(
                "UPDATE conversations SET title = 'New Conversation', updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return True

    def delete_conversation(self, conversation_id: str) -> bool:
        with get_db_connection(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0

    def get_chat_history_for_rewrite(
        self,
        conversation_id: str,
        *,
        limit: int = 6,
    ) -> list[dict[str, str]]:
        """Return recent user/assistant text turns ONLY (never source code chunks)."""
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def append_turn(
        self,
        conversation_id: str,
        user_question: str,
        rag_answer: RagAnswer,
    ) -> tuple[MessageResponse, MessageResponse]:
        """Persist user question and assistant answer with citations & retrieved chunks."""
        user_msg_id = str(uuid.uuid4())
        assistant_msg_id = str(uuid.uuid4())
        user_ts = _utc_now()
        assistant_ts = _utc_now()

        citations_payload = [_citation_to_dict(c) for c in rag_answer.citations]
        chunks_payload = [_chunk_to_dict(c) for c in rag_answer.retrieved_chunks]

        with get_db_connection(self.db_path) as conn:
            conv_row = conn.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conv_row is None:
                raise ValueError(f"Conversation '{conversation_id}' does not exist.")

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, citations_json, retrieved_chunks_json, created_at
                )
                VALUES (?, ?, 'user', ?, '[]', '[]', ?)
                """,
                (user_msg_id, conversation_id, user_question, user_ts),
            )
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, citations_json, retrieved_chunks_json, created_at
                )
                VALUES (?, ?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    assistant_msg_id,
                    conversation_id,
                    rag_answer.answer,
                    json.dumps(citations_payload),
                    json.dumps(chunks_payload),
                    assistant_ts,
                ),
            )

            new_title = conv_row["title"]
            if new_title == "New Conversation":
                trimmed = user_question.strip().replace("\n", " ")
                new_title = trimmed[:60] + ("..." if len(trimmed) > 60 else "")

            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, assistant_ts, conversation_id),
            )

            u_row = conn.execute(
                "SELECT * FROM messages WHERE id = ?",
                (user_msg_id,),
            ).fetchone()
            a_row = conn.execute(
                "SELECT * FROM messages WHERE id = ?",
                (assistant_msg_id,),
            ).fetchone()

        assert u_row is not None and a_row is not None
        return _row_to_message(u_row), _row_to_message(a_row)
