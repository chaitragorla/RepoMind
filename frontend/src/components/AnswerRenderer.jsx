import React from "react";
import { FileCode2 } from "lucide-react";
import { formatLineRange } from "../utils/formatters";

function renderInlineMarkdown(line) {
  const parts = line.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[12px] text-blue-200"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-slate-50">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export function AnswerRenderer({ content, citations, activeChunkId, onSelectCitation }) {
  const lines = (content || "").split("\n");

  return (
    <div className="space-y-3">
      <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
        {lines.map((line, idx) => {
          const trimmed = line.trim();
          if (!trimmed) {
            return <div key={idx} className="h-1" />;
          }
          if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
            return (
              <div key={idx} className="flex items-start gap-2 pl-1">
                <span className="mt-2 h-1.5 w-1.5 rounded-full bg-blue-400 shrink-0" />
                <span>{renderInlineMarkdown(trimmed.slice(2))}</span>
              </div>
            );
          }
          return <p key={idx}>{renderInlineMarkdown(line)}</p>;
        })}
      </div>

      {citations && citations.length > 0 && (
        <div className="pt-2 border-t border-slate-800/80 space-y-1.5">
          <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Citations
          </p>
          <div className="flex flex-wrap gap-1.5">
            {citations.map((cit) => {
              const isSelected = activeChunkId === cit.chunk_id;
              return (
                <button
                  key={cit.chunk_id}
                  type="button"
                  onClick={() => onSelectCitation(cit)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-mono transition-colors cursor-pointer ${
                    isSelected
                      ? "border-blue-400 bg-blue-500/20 text-blue-200"
                      : "border-slate-700/90 bg-slate-900/90 text-slate-300 hover:border-blue-500/50 hover:text-blue-200"
                  }`}
                >
                  <FileCode2 className="h-3.5 w-3.5 text-blue-400" />
                  <span>{cit.file_path}</span>
                  <span className="text-slate-500">:</span>
                  <span className="text-violet-300">
                    {formatLineRange(cit.start_line, cit.end_line)}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
