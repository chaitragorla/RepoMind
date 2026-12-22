import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  Eraser,
  ExternalLink,
  FolderGit2,
  Loader2,
  MessageSquarePlus,
  PlusCircle,
  RefreshCw,
  Send,
  Trash2,
} from "lucide-react";
import { useRepoContext } from "../context/RepoContext";
import { api } from "../services/api";
import { EXAMPLE_QUESTIONS } from "../utils/formatters";
import { StatusBadge } from "../components/StatusBadge";
import { AnswerRenderer } from "../components/AnswerRenderer";
import { RetrievedCodePanel } from "../components/RetrievedCodePanel";

export function WorkspacePage() {
  const {
    repositories,
    selectedRepoId,
    selectedRepo,
    openWorkspace,
    navigate,
    refreshRepositories,
    pendingQuestion,
    setPendingQuestion,
  } = useRepoContext();

  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [questionInput, setQuestionInput] = useState("");
  const [searchMode, setSearchMode] = useState("hybrid");
  const [asking, setAsking] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [activeChunks, setActiveChunks] = useState([]);
  const [activeChunkId, setActiveChunkId] = useState(null);
  const [busyAction, setBusyAction] = useState(false);

  const loadConversationDetail = useCallback(async (convId) => {
    if (!convId) {
      setMessages([]);
      setActiveChunks([]);
      setActiveChunkId(null);
      return;
    }
    try {
      const detail = await api.getConversation(convId);
      setMessages(detail.messages || []);
      const lastAssistant = [...(detail.messages || [])]
        .reverse()
        .find((m) => m.role === "assistant" && m.retrieved_chunks?.length > 0);
      if (lastAssistant) {
        setActiveChunks(lastAssistant.retrieved_chunks);
        setActiveChunkId(lastAssistant.retrieved_chunks[0]?.chunk_id || null);
      } else {
        setActiveChunks([]);
        setActiveChunkId(null);
      }
    } catch (err) {
      setChatError(err.message || "Failed to load conversation.");
    }
  }, []);

  useEffect(() => {
    if (!selectedRepoId) {
      setConversations([]);
      setActiveConvId(null);
      setMessages([]);
      setActiveChunks([]);
      return;
    }

    let cancelled = false;
    setChatError(null);
    api
      .listConversations(selectedRepoId)
      .then((list) => {
        if (cancelled) return;
        setConversations(list);
        if (list.length > 0) {
          setActiveConvId(list[0].id);
          loadConversationDetail(list[0].id);
        } else {
          setActiveConvId(null);
          setMessages([]);
          setActiveChunks([]);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setChatError(err.message || "Unable to load repository conversations.");
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedRepoId, loadConversationDetail]);

  useEffect(() => {
    if (pendingQuestion) {
      setQuestionInput(pendingQuestion);
      setPendingQuestion("");
    }
  }, [pendingQuestion, setPendingQuestion]);

  const submitQuestion = async (questionText) => {
    const trimmed = questionText.trim();
    if (!trimmed || !selectedRepoId || asking) return;

    setChatError(null);
    setAsking(true);

    const optimisticUser = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: trimmed,
      citations: [],
      retrieved_chunks: [],
    };
    setMessages((prev) => [...prev, optimisticUser]);
    setQuestionInput("");

    try {
      const res = await api.askQuestion(selectedRepoId, {
        question: trimmed,
        conversationId: activeConvId,
        mode: searchMode,
      });
      setActiveConvId(res.conversation_id);
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== optimisticUser.id),
        res.user_message,
        res.assistant_message,
      ]);
      setActiveChunks(res.retrieved_chunks || []);
      setActiveChunkId(
        res.citations?.[0]?.chunk_id || res.retrieved_chunks?.[0]?.chunk_id || null
      );

      const updatedConvs = await api.listConversations(selectedRepoId);
      setConversations(updatedConvs);
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== optimisticUser.id));
      setQuestionInput(trimmed);
      setChatError(err.message || "Failed to generate answer.");
    } finally {
      setAsking(false);
    }
  };

  const handleNewConversation = async () => {
    if (!selectedRepoId || busyAction) return;
    setBusyAction(true);
    setChatError(null);
    try {
      const created = await api.createConversation(selectedRepoId);
      const updatedConvs = await api.listConversations(selectedRepoId);
      setConversations(updatedConvs);
      setActiveConvId(created.id);
      setMessages([]);
      setActiveChunks([]);
      setActiveChunkId(null);
    } catch (err) {
      setChatError(err.message || "Failed to create conversation.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleClearConversation = async () => {
    if (!activeConvId || busyAction) return;
    setBusyAction(true);
    setChatError(null);
    try {
      await api.clearConversationMessages(activeConvId);
      setMessages([]);
      setActiveChunks([]);
      setActiveChunkId(null);
      const updatedConvs = await api.listConversations(selectedRepoId);
      setConversations(updatedConvs);
    } catch (err) {
      setChatError(err.message || "Failed to clear conversation.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleReindex = async () => {
    if (!selectedRepo || busyAction) return;
    setBusyAction(true);
    try {
      const accepted = await api.indexRepository(selectedRepo.url);
      await refreshRepositories();
      navigate("add", {
        jobInfo: {
          jobId: accepted.job.id,
          repoId: accepted.repository.id,
          reindexed: accepted.reindexed,
        },
      });
    } catch (err) {
      setChatError(err.message || "Failed to re-index repository.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleDeleteRepo = async () => {
    if (!selectedRepo || busyAction) return;
    setBusyAction(true);
    try {
      await api.deleteRepository(selectedRepo.id);
      await refreshRepositories();
      navigate("dashboard");
    } catch (err) {
      setChatError(err.message || "Failed to delete repository.");
      setBusyAction(false);
    }
  };

  const handleSelectCitation = (citation, messageChunks) => {
    if (messageChunks && messageChunks.length > 0) {
      setActiveChunks(messageChunks);
    }
    setActiveChunkId(citation.chunk_id);
  };

  if (!selectedRepoId || !selectedRepo) {
    return (
      <div className="max-w-2xl mx-auto rounded-2xl border border-slate-800 bg-[#0e1424] p-8 text-center space-y-5">
        <FolderGit2 className="h-10 w-10 mx-auto text-blue-400" />
        <div className="space-y-1.5">
          <h1 className="text-xl font-semibold text-slate-100">
            No Repository Selected
          </h1>
          <p className="text-sm text-slate-400">
            Choose an indexed repository below or add a new public GitHub repository to start asking questions.
          </p>
        </div>

        {repositories.length > 0 ? (
          <div className="space-y-2 text-left">
            {repositories.map((repo) => (
              <button
                key={repo.id}
                type="button"
                onClick={() => openWorkspace(repo.id)}
                className="w-full flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/80 hover:border-blue-500/40 px-4 py-3 text-sm transition-colors cursor-pointer"
              >
                <div>
                  <span className="font-medium text-slate-100">
                    {repo.owner}/{repo.name}
                  </span>
                  <span className="ml-2 text-xs text-slate-400">
                    ({repo.file_count} files · {repo.chunk_count} chunks)
                  </span>
                </div>
                <ArrowRight className="h-4 w-4 text-blue-400" />
              </button>
            ))}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => navigate("add")}
            className="inline-flex items-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-500 px-4 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
          >
            <PlusCircle className="h-4 w-4" />
            <span>Add Repository</span>
          </button>
        )}
      </div>
    );
  }

  const isReady = selectedRepo.status === "ready";

  return (
    <div className="space-y-5">
      {/* Repository Overview Header */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] p-4 sm:p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-lg font-bold text-slate-100">
              {selectedRepo.owner}/{selectedRepo.name}
            </h1>
            <StatusBadge status={selectedRepo.status} />
            <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 text-xs text-slate-300">
              {selectedRepo.detected_language}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400">
            <a
              href={selectedRepo.url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-blue-400 hover:text-blue-300"
            >
              <span>{selectedRepo.url}</span>
              <ExternalLink className="h-3 w-3" />
            </a>
            <span>{selectedRepo.file_count} files</span>
            <span>{selectedRepo.function_count} functions/methods</span>
            <span>{selectedRepo.class_count} classes</span>
            <span>{selectedRepo.chunk_count} chunks</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleReindex}
            disabled={busyAction}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-blue-500/40 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5 text-blue-400" />
            <span>Re-index</span>
          </button>
          <button
            type="button"
            onClick={handleDeleteRepo}
            disabled={busyAction}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 hover:border-rose-500/50 hover:text-rose-300 px-3 py-1.5 text-xs font-medium text-slate-300 transition-colors cursor-pointer"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Delete</span>
          </button>
        </div>
      </div>

      {!isReady && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200 flex items-center justify-between gap-3">
          <span>
            This repository is currently <strong>{selectedRepo.status}</strong>
            {selectedRepo.error_message ? `: ${selectedRepo.error_message}` : "."}
          </span>
          <button
            type="button"
            onClick={() => refreshRepositories()}
            className="rounded-lg border border-amber-400/40 px-3 py-1 text-xs font-medium hover:bg-amber-500/20 cursor-pointer"
          >
            Refresh
          </button>
        </div>
      )}

      {/* Split Workspace: Chat + Retrieved Code */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Chat Panel */}
        <section className="lg:col-span-7 rounded-xl border border-slate-800/90 bg-[#0e1424] flex flex-col min-h-[520px] max-h-[calc(100vh-14rem)]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="flex items-center gap-2">
              <select
                value={activeConvId || ""}
                onChange={(e) => {
                  const id = e.target.value || null;
                  setActiveConvId(id);
                  loadConversationDetail(id);
                }}
                aria-label="Select conversation"
                className="rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 max-w-[200px]"
              >
                {conversations.length === 0 && (
                  <option value="">New Conversation</option>
                )}
                {conversations.map((conv) => (
                  <option key={conv.id} value={conv.id}>
                    {conv.title} ({conv.message_count})
                  </option>
                ))}
              </select>

              <select
                value={searchMode}
                onChange={(e) => setSearchMode(e.target.value)}
                aria-label="Retrieval mode"
                className="rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300"
              >
                <option value="hybrid">Hybrid (Vector + BM25)</option>
                <option value="vector">Vector Only</option>
              </select>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleNewConversation}
                disabled={!isReady || busyAction}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900 hover:border-blue-500/40 px-2.5 py-1.5 text-xs text-slate-200 disabled:opacity-50 cursor-pointer"
              >
                <MessageSquarePlus className="h-3.5 w-3.5 text-blue-400" />
                <span>New</span>
              </button>
              <button
                type="button"
                onClick={handleClearConversation}
                disabled={!activeConvId || messages.length === 0 || busyAction}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 hover:border-slate-600 px-2.5 py-1.5 text-xs text-slate-300 disabled:opacity-40 cursor-pointer"
              >
                <Eraser className="h-3.5 w-3.5" />
                <span>Clear</span>
              </button>
            </div>
          </div>

          {/* Message Feed */}
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {messages.length === 0 ? (
              <div className="py-10 px-4 text-center space-y-4">
                <p className="text-sm text-slate-300">
                  Ask a question about{" "}
                  <strong className="text-slate-100">
                    {selectedRepo.owner}/{selectedRepo.name}
                  </strong>
                </p>
                <div className="flex flex-wrap justify-center gap-2">
                  {EXAMPLE_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      disabled={!isReady || asking}
                      onClick={() => submitQuestion(q)}
                      className="rounded-lg border border-slate-800 bg-slate-900/90 hover:border-blue-500/50 hover:text-blue-200 px-3 py-1.5 text-xs text-slate-300 disabled:opacity-50 transition-colors cursor-pointer"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex ${
                    msg.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[92%] rounded-2xl px-4 py-3 ${
                      msg.role === "user"
                        ? "bg-blue-600/20 border border-blue-500/30 text-slate-100 text-sm"
                        : "bg-[#0a0f1c] border border-slate-800 w-full"
                    }`}
                  >
                    {msg.role === "user" ? (
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    ) : (
                      <AnswerRenderer
                        content={msg.content}
                        citations={msg.citations}
                        activeChunkId={activeChunkId}
                        onSelectCitation={(cit) =>
                          handleSelectCitation(cit, msg.retrieved_chunks)
                        }
                      />
                    )}
                  </div>
                </div>
              ))
            )}

            {asking && (
              <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-[#0a0f1c] px-4 py-3 text-xs text-slate-300">
                <Loader2 className="h-4 w-4 animate-spin text-blue-400" />
                <span>Retrieving code chunks and generating grounded answer...</span>
              </div>
            )}

            {chatError && (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-200">
                <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
                <span>{chatError}</span>
              </div>
            )}
          </div>

          {/* Input Bar */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitQuestion(questionInput);
            }}
            className="border-t border-slate-800 p-3 flex items-center gap-2.5"
          >
            <input
              type="text"
              value={questionInput}
              onChange={(e) => setQuestionInput(e.target.value)}
              disabled={!isReady || asking}
              placeholder={
                isReady
                  ? "Ask a question or follow-up about this codebase..."
                  : "Repository must finish indexing before asking questions"
              }
              className="flex-1 rounded-xl border border-slate-700/80 bg-[#080c16] px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={!isReady || asking || !questionInput.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
            >
              <Send className="h-4 w-4" />
              <span className="hidden sm:inline">Ask</span>
            </button>
          </form>
        </section>

        {/* Retrieved Code Panel */}
        <section className="lg:col-span-5">
          <RetrievedCodePanel
            chunks={activeChunks}
            activeChunkId={activeChunkId}
            onSelectChunk={setActiveChunkId}
          />
        </section>
      </div>
    </div>
  );
}
