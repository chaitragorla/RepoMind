import React, { useEffect, useRef } from "react";
import { Code2, FileCode2, Hash } from "lucide-react";
import { PythonCodeBlock } from "../utils/highlightPython";
import { formatLineRange, formatScore } from "../utils/formatters";

const METHOD_BADGE = {
  hybrid: "border-violet-500/40 bg-violet-500/15 text-violet-300",
  vector: "border-blue-500/40 bg-blue-500/15 text-blue-300",
  bm25: "border-amber-500/40 bg-amber-500/15 text-amber-300",
};

export function RetrievedCodePanel({ chunks, activeChunkId, onSelectChunk }) {
  const itemRefs = useRef({});

  useEffect(() => {
    if (activeChunkId && itemRefs.current[activeChunkId]) {
      itemRefs.current[activeChunkId].scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    }
  }, [activeChunkId]);

  return (
    <div className="rounded-xl border border-slate-800/90 bg-[#0e1424] flex flex-col h-full min-h-[420px] max-h-[calc(100vh-14rem)]">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Code2 className="h-4 w-4 text-violet-400" />
          <h3 className="text-sm font-semibold text-slate-100">
            Retrieved Code Evidence
          </h3>
        </div>
        <span className="text-xs text-slate-400">
          {chunks.length > 0 ? `${chunks.length} chunks` : "No chunks yet"}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {chunks.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center py-14 px-4 text-slate-500">
            <FileCode2 className="h-8 w-8 mb-2 text-slate-600" />
            <p className="text-sm text-slate-400">
              Ask a question to inspect retrieved source code chunks.
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Clicking any citation in an answer jumps directly to its code snippet here.
            </p>
          </div>
        ) : (
          chunks.map((chunk) => {
            const isSelected = activeChunkId === chunk.chunk_id;
            const badgeClass =
              METHOD_BADGE[chunk.retrieval_method] || METHOD_BADGE.vector;

            return (
              <div
                key={chunk.chunk_id}
                ref={(el) => {
                  itemRefs.current[chunk.chunk_id] = el;
                }}
                onClick={() => onSelectChunk && onSelectChunk(chunk.chunk_id)}
                className={`rounded-xl border p-3.5 space-y-3 transition-colors cursor-pointer ${
                  isSelected
                    ? "border-blue-500/70 bg-blue-500/5 ring-1 ring-blue-500/30"
                    : "border-slate-800 bg-[#0a0f1c] hover:border-slate-700"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex items-center gap-1.5 text-xs font-mono text-blue-300 truncate">
                      <FileCode2 className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">{chunk.file_path}</span>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
                      <span className="font-semibold text-slate-100">
                        {chunk.parent_class
                          ? `${chunk.parent_class}.${chunk.symbol_name}`
                          : chunk.symbol_name}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                        {chunk.symbol_type}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        {formatLineRange(chunk.start_line, chunk.end_line)}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="inline-flex items-center gap-0.5 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-slate-300">
                      <Hash className="h-3 w-3" />
                      {chunk.rank}
                    </span>
                    <span
                      className={`rounded-md border px-2 py-0.5 font-medium uppercase tracking-wide ${badgeClass}`}
                    >
                      {chunk.retrieval_method}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400 font-mono">
                  {chunk.vector_similarity !== null &&
                    chunk.vector_similarity !== undefined && (
                      <span>
                        cos:{" "}
                        <strong className="text-slate-200">
                          {formatScore(chunk.vector_similarity)}
                        </strong>
                      </span>
                    )}
                  {chunk.bm25_score !== null &&
                    chunk.bm25_score !== undefined && (
                      <span>
                        bm25:{" "}
                        <strong className="text-slate-200">
                          {formatScore(chunk.bm25_score, 2)}
                        </strong>
                      </span>
                    )}
                  <span>
                    rrf:{" "}
                    <strong className="text-slate-300">
                      {formatScore(chunk.rrf_score, 4)}
                    </strong>
                  </span>
                </div>

                <PythonCodeBlock code={chunk.code} startLine={chunk.start_line} />
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
