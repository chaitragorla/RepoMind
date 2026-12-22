import React, { useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  FolderGit2,
  PlusCircle,
  Sparkles,
} from "lucide-react";
import { useRepoContext } from "../context/RepoContext";
import { api } from "../services/api";
import {
  EXAMPLE_QUESTIONS,
  validateGitHubUrlClient,
} from "../utils/formatters";
import { RepoCard } from "../components/RepoCard";

export function DashboardPage() {
  const {
    repositories,
    loadingRepos,
    reposError,
    refreshRepositories,
    navigate,
    openWorkspace,
  } = useRepoContext();

  const [url, setUrl] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const readyRepos = repositories.filter((r) => r.status === "ready");

  const handleQuickIndex = async (e) => {
    e.preventDefault();
    const validationErr = validateGitHubUrlClient(url);
    if (validationErr) {
      setFormError(validationErr);
      return;
    }

    setFormError(null);
    setSubmitting(true);
    try {
      const accepted = await api.indexRepository(url.trim());
      await refreshRepositories();
      navigate("add", {
        jobInfo: {
          jobId: accepted.job.id,
          repoId: accepted.repository.id,
          reindexed: accepted.reindexed,
        },
      });
    } catch (err) {
      setFormError(err.message || "Failed to start repository indexing.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (repoId) => {
    setDeletingId(repoId);
    try {
      await api.deleteRepository(repoId);
      await refreshRepositories();
    } catch (err) {
      setFormError(err.message || "Failed to delete repository.");
    } finally {
      setDeletingId(null);
    }
  };

  const handleExampleClick = (question) => {
    if (readyRepos.length > 0) {
      openWorkspace(readyRepos[0].id, question);
    } else {
      navigate("add");
    }
  };

  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-slate-800/90 bg-gradient-to-br from-[#0e1526] via-[#0d1322] to-[#13142a] p-6 sm:p-8 space-y-6">
        <div className="max-w-2xl space-y-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 text-xs font-medium text-blue-300">
            <Sparkles className="h-3.5 w-3.5" />
            <span>AST-Aware Hybrid Code Search + Grounded Gemini RAG</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50">
            Ask natural-language questions about any public Python GitHub repo
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            RepoMind shallow-clones public GitHub repositories safely, parses
            functions, methods, and classes with Tree-sitter, indexes code with
            BGE embeddings and BM25, and returns answers grounded in exact file
            paths and line numbers.
          </p>
        </div>

        <form onSubmit={handleQuickIndex} className="space-y-2.5 max-w-2xl">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <input
              type="url"
              value={url}
              onChange={(e) => {
                setUrl(e.target.value);
                if (formError) setFormError(null);
              }}
              placeholder="https://github.com/owner/repo"
              className="flex-1 rounded-xl border border-slate-700/80 bg-[#080c16] px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
            />
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-60 px-5 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
            >
              <PlusCircle className="h-4 w-4" />
              <span>{submitting ? "Starting..." : "Index Repository"}</span>
            </button>
          </div>
          {formError && (
            <div className="flex items-center gap-2 text-xs text-rose-300">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span>{formError}</span>
            </div>
          )}
        </form>

        <div className="space-y-2">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Example Questions
          </p>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_QUESTIONS.map((question) => (
              <button
                key={question}
                type="button"
                onClick={() => handleExampleClick(question)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 hover:border-blue-500/40 hover:text-blue-200 px-3 py-1.5 text-xs text-slate-300 transition-colors cursor-pointer"
              >
                <span>{question}</span>
                <ArrowRight className="h-3 w-3 text-slate-500" />
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              Indexed Repositories
            </h2>
            <p className="text-xs text-slate-400">
              Each repository has isolated vector, BM25, and conversation storage.
            </p>
          </div>
          <button
            type="button"
            onClick={() => navigate("add")}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:border-slate-600 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors cursor-pointer"
          >
            <PlusCircle className="h-3.5 w-3.5 text-blue-400" />
            <span>Add Repository</span>
          </button>
        </div>

        {reposError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
            {reposError}
          </div>
        )}

        {loadingRepos ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {[1, 2, 3].map((n) => (
              <div
                key={n}
                className="h-48 rounded-xl border border-slate-800/80 bg-[#0e1424] animate-pulse"
              />
            ))}
          </div>
        ) : repositories.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-[#0c111f] p-10 text-center space-y-3">
            <FolderGit2 className="h-9 w-9 mx-auto text-slate-600" />
            <div className="space-y-1">
              <p className="text-sm font-medium text-slate-200">
                No repositories indexed yet
              </p>
              <p className="text-xs text-slate-400">
                Paste a public GitHub Python repository URL above to index it and start asking questions.
              </p>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {repositories.map((repo) => (
              <RepoCard
                key={repo.id}
                repo={repo}
                onOpen={(id) => openWorkspace(id)}
                onDelete={handleDelete}
                deleting={deletingId === repo.id}
              />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
