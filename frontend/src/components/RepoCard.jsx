import React from "react";
import {
  ArrowRight,
  Braces,
  ExternalLink,
  FileCode2,
  Layers,
  Trash2,
} from "lucide-react";
import { StatusBadge } from "./StatusBadge";
import { formatRelativeDate } from "../utils/formatters";

export function RepoCard({ repo, onOpen, onDelete, deleting }) {
  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] p-5 hover:border-slate-700 transition-colors flex flex-col justify-between gap-4">
      <div className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-xs font-medium text-slate-400 truncate">
              {repo.owner}
            </p>
            <h3 className="text-base font-semibold text-slate-100 truncate">
              {repo.name}
            </h3>
          </div>
          <StatusBadge status={repo.status} />
        </div>

        <a
          href={repo.url}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 truncate max-w-full"
        >
          <span className="truncate">{repo.url}</span>
          <ExternalLink className="h-3 w-3 shrink-0" />
        </a>

        {repo.error_message && (
          <p className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {repo.error_message}
          </p>
        )}

        <div className="grid grid-cols-3 gap-2 pt-1 text-xs">
          <div className="rounded-lg bg-slate-900/80 border border-slate-800/80 px-2.5 py-2">
            <div className="flex items-center gap-1 text-slate-400">
              <FileCode2 className="h-3.5 w-3.5 text-blue-400" />
              <span>Files</span>
            </div>
            <p className="mt-0.5 font-semibold text-slate-100">
              {repo.file_count}
            </p>
          </div>
          <div className="rounded-lg bg-slate-900/80 border border-slate-800/80 px-2.5 py-2">
            <div className="flex items-center gap-1 text-slate-400">
              <Braces className="h-3.5 w-3.5 text-violet-400" />
              <span>Funcs</span>
            </div>
            <p className="mt-0.5 font-semibold text-slate-100">
              {repo.function_count}
            </p>
          </div>
          <div className="rounded-lg bg-slate-900/80 border border-slate-800/80 px-2.5 py-2">
            <div className="flex items-center gap-1 text-slate-400">
              <Layers className="h-3.5 w-3.5 text-emerald-400" />
              <span>Classes</span>
            </div>
            <p className="mt-0.5 font-semibold text-slate-100">
              {repo.class_count}
            </p>
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between pt-2 border-t border-slate-800/70 gap-2">
        <div className="text-[11px] text-slate-500">
          {repo.detected_language !== "unknown" ? repo.detected_language : "—"} ·{" "}
          {formatRelativeDate(repo.updated_at)}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onDelete(repo.id)}
            disabled={deleting}
            title="Delete repository index"
            className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-slate-400 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-50 transition-colors cursor-pointer"
          >
            <Trash2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => onOpen(repo.id)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600/90 hover:bg-blue-500 px-3 py-1.5 text-xs font-medium text-white transition-colors cursor-pointer"
          >
            <span>Open</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
