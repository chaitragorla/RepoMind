import React from "react";
import { CheckCircle2, AlertTriangle, ArrowRight } from "lucide-react";
import { StatusBadge } from "./StatusBadge";

const STAGES = ["queued", "cloning", "discovering", "parsing", "embedding", "completed"];

export function ProgressPanel({ job, repository, onOpenWorkspace }) {
  if (!job) return null;

  const progress = Math.min(100, Math.max(0, job.progress ?? 0));
  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0e1424] p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-xs uppercase tracking-wider text-slate-400">
            Indexing Job
          </p>
          <h3 className="text-lg font-semibold text-slate-100">
            {repository ? `${repository.owner}/${repository.name}` : job.repository_id}
          </h3>
        </div>
        <StatusBadge status={job.status} />
      </div>

      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>
            Stage:{" "}
            <strong className="text-slate-200 capitalize">{job.stage}</strong>
          </span>
          <span className="font-mono text-slate-200">{progress}%</span>
        </div>
        <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-900 border border-slate-800">
          <div
            className={`h-full transition-all duration-300 ${
              isFailed
                ? "bg-rose-500"
                : isCompleted
                ? "bg-emerald-500"
                : "bg-gradient-to-r from-blue-500 to-violet-500"
            }`}
            style={{ width: `${progress}%` }}
          />
        </div>
      </div>

      <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 text-center text-[11px]">
        {STAGES.map((stageName) => {
          const currentIdx = STAGES.indexOf(job.stage);
          const idx = STAGES.indexOf(stageName);
          const done = isCompleted || (currentIdx > idx && !isFailed);
          const active = !isCompleted && !isFailed && job.stage === stageName;

          return (
            <div
              key={stageName}
              className={`rounded-lg border px-2 py-1.5 capitalize ${
                active
                  ? "border-blue-500/50 bg-blue-500/15 text-blue-300 font-medium"
                  : done
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-slate-800 bg-slate-900/50 text-slate-500"
              }`}
            >
              {stageName}
            </div>
          );
        })}
      </div>

      {repository && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
            <span className="text-slate-400">Source Files</span>
            <p className="mt-1 text-base font-semibold text-slate-100">
              {repository.file_count}
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
            <span className="text-slate-400">Functions &amp; Methods</span>
            <p className="mt-1 text-base font-semibold text-slate-100">
              {repository.function_count}
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
            <span className="text-slate-400">Classes</span>
            <p className="mt-1 text-base font-semibold text-slate-100">
              {repository.class_count}
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
            <span className="text-slate-400">Indexed Chunks</span>
            <p className="mt-1 text-base font-semibold text-slate-100">
              {repository.chunk_count}
            </p>
          </div>
        </div>
      )}

      {isFailed && job.error_message && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-200">
          <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{job.error_message}</span>
        </div>
      )}

      {isCompleted && repository && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3.5">
          <div className="flex items-center gap-2 text-sm text-emerald-200">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            <span>Repository indexed and ready for natural-language Q&amp;A.</span>
          </div>
          <button
            type="button"
            onClick={() => onOpenWorkspace(repository.id)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-white transition-colors cursor-pointer"
          >
            <span>Open Workspace</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      )}
    </div>
  );
}
