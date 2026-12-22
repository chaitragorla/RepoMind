"""Conversation management and RAG Q&A endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_conversation_store,
    get_rag_service,
    get_request_settings,
)
from app.config import Settings
from app.models.chat import (
    AskQuestionRequest,
    AskQuestionResponse,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationSummaryResponse,
)
from app.services.conversation_store import ConversationStore
from app.services.gemini_client import GeminiConfigurationError, GeminiRequestError
from app.services.indexer import RepositoryIndexer
from app.services.rag_service import RAGService

router = APIRouter(tags=["chat"])


def _require_ready_repo(settings: Settings, repo_id: str) -> None:
    repo = RepositoryIndexer(settings).get_repository(repo_id)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository '{repo_id}' not found.",
        )
    if repo.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Repository '{repo_id}' is not ready for Q&A (status={repo.status}).",
        )


@router.post(
    "/repositories/{repo_id}/conversations",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    repo_id: str,
    payload: ConversationCreateRequest | None = None,
    settings: Settings = Depends(get_request_settings),
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationDetailResponse:
    """Create a new conversation belonging exclusively to repo_id."""
    _require_ready_repo(settings, repo_id)
    title = payload.title if payload is not None else "New Conversation"
    return store.create_conversation(repo_id, title=title)


@router.get(
    "/repositories/{repo_id}/conversations",
    response_model=list[ConversationSummaryResponse],
)
def list_conversations(
    repo_id: str,
    settings: Settings = Depends(get_request_settings),
    store: ConversationStore = Depends(get_conversation_store),
) -> list[ConversationSummaryResponse]:
    """List conversations for a single repository."""
    repo = RepositoryIndexer(settings).get_repository(repo_id)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository '{repo_id}' not found.",
        )
    return store.list_conversations(repo_id)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationDetailResponse:
    """Fetch a conversation and all persisted messages/citations."""
    conv = store.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return conv


@router.delete("/conversations/{conversation_id}/messages")
def clear_conversation_messages(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> dict[str, object]:
    """Clear all messages in a conversation while keeping the conversation thread."""
    cleared = store.clear_messages(conversation_id)
    if not cleared:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return {"cleared": True, "conversation_id": conversation_id}


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> dict[str, object]:
    """Delete a conversation and its messages."""
    deleted = store.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return {"deleted": True, "conversation_id": conversation_id}


@router.post("/repositories/{repo_id}/ask", response_model=AskQuestionResponse)
def ask_repository_question(
    repo_id: str,
    payload: AskQuestionRequest,
    settings: Settings = Depends(get_request_settings),
    store: ConversationStore = Depends(get_conversation_store),
    rag_service: RAGService = Depends(get_rag_service),
) -> AskQuestionResponse:
    """Answer a natural-language question grounded in freshly retrieved repository code."""
    _require_ready_repo(settings, repo_id)

    conversation_id = payload.conversation_id
    if conversation_id:
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation '{conversation_id}' not found.",
            )
        if conv.repository_id != repo_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Conversation belongs to a different repository.",
            )
    else:
        conv = store.create_conversation(repo_id)
        conversation_id = conv.id

    chat_history = store.get_chat_history_for_rewrite(conversation_id, limit=6)

    try:
        rag_answer = rag_service.answer_question(
            repo_id,
            payload.question,
            chat_history=chat_history,
            mode=payload.mode,
        )
    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiRequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    user_msg, assistant_msg = store.append_turn(
        conversation_id,
        payload.question,
        rag_answer,
    )

    return AskQuestionResponse(
        conversation_id=conversation_id,
        repository_id=repo_id,
        standalone_query=rag_answer.standalone_query,
        abstained=rag_answer.abstained,
        user_message=user_msg,
        assistant_message=assistant_msg,
        citations=assistant_msg.citations,
        retrieved_chunks=assistant_msg.retrieved_chunks,
    )
