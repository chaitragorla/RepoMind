import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, GitBranch, PlusCircle, RefreshCw } from "lucide-react";
import { useRepoContext } from "../context/RepoContext";
import { api } from "../services/api";
import { validateGitHubUrlClient } from "../utils/formatters";
import { useJobPolling } from "../hooks/useJobPolling";
import { ProgressPanel } from "../components/ProgressPanel";

export function AddRepositoryPage() {
  const {
    refreshRepositories,
    openWorkspace,
    activeJobInfo,
    setActiveJobInfo,
  } = useRepoContext();

  const [url, setUrl] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [reindexedNotice, setReindexedNotice] = useState(
    Boolean(activeJobInfo?.reindexed)
  );
  const [trackedJob, setTrackedJob] = useState(
    activeJobInfo
      ? { jobId: activeJobInfo.jobId, repoId: activeJobInfo.repoId }
      : null
  );

  useEffect(() => {
    if (activeJobInfo) {
      setTrackedJob({
        jobId: activeJobInfo.jobId,
        repoId: activeJobInfo.repoId,
      });
      setReindexedNotice(Boolean(activeJobInfo.reindexed));
    }
  }, [activeJobInfo]);

  const handleCompleted = useCallback(() => {
    refreshRepositories();
  }, [refreshRepositories]);

  const { job, repository, pollError } = useJobPolling(
    trackedJob?.jobId || null,
    trackedJob?.repoId || null,
    handleCompleted
  );

  const handleSubmit = async (e) => {
    e.preventDefault();
    const validationErr = validateGitHubUrlClient(url);
    if (validationErr) {
      setError(validationErr);
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      const accepted = await api.indexRepository(url.trim());
      setReindexedNotice(Boolean(accepted.reindexed));
      const nextJob = {
        jobId: accepted.job.id,
        repoId: accepted.repository.id,
        reindexed: accepted.reindexed,
      };
      setActiveJobInfo(nextJob);
      setTrackedJob({ jobId: accepted.job.id, repoId: accepted.repository.id });
      await refreshRepositories();
    } catch (err) {
      setError(err.message || "Unable to enqueue repository indexing.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="space-y-1">
        <h1 className="text-2xl font-bold text-slate-50">Add Repository</h1>
        <p className="text-sm text-slate-400">
          Enter a public GitHub repository URL (`https://github.com/owner/repo`)
          to run safe shallow cloning, Tree-sitter parsing, embedding, and BM25 indexing.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800/90 bg-[#0e1424] p-6 space-y-4"
      >
        <div className="space-y-2">
          <label
            htmlFor="github-url"
            className="block text-xs font-medium uppercase tracking-wider text-slate-300"
          >
            Public GitHub URL
          </label>
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="relative flex-1">
              <GitBranch className="h-4 w-4 text-slate-500 absolute left-3.5 top-3" />
              <input
                id="github-url"
                type="url"
                value={url}
                onChange={(e) => {
                  setUrl(e.target.value);
                  if (error) setError(null);
                }}
                placeholder="https://github.com/pallets/flask"
                className="w-full rounded-xl border border-slate-700/80 bg-[#080c16] pl-10 pr-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              />
            </div>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-60 px-5 py-2.5 text-sm font-semibold text-white transition-colors cursor-pointer"
            >
              <PlusCircle className="h-4 w-4" />
              <span>{submitting ? "Submitting..." : "Start Indexing"}</span>
            </button>
          </div>
          <p className="text-xs text-slate-500">
            Re-indexing an existing URL automatically replaces its previous index with zero duplicates.
          </p>
        </div>

        {error && (
          <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-200">
            <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </form>

      {reindexedNotice && (
        <div className="flex items-center gap-2 rounded-xl border border-blue-500/30 bg-blue-500/10 px-4 py-3 text-xs text-blue-200">
          <RefreshCw className="h-4 w-4 text-blue-400 shrink-0" />
          <span>
            Existing repository detected — replacing the previous ChromaDB, BM25, and SQLite metadata index.
          </span>
        </div>
      )}

      {pollError && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
          Polling warning: {pollError}
        </div>
      )}

      <ProgressPanel
        job={job}
        repository={repository}
        onOpenWorkspace={(repoId) => openWorkspace(repoId)}
      />
    </div>
  );
}
