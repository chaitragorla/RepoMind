import React from "react";

const KEYWORDS = new Set([
  "False",
  "None",
  "True",
  "and",
  "as",
  "assert",
  "async",
  "await",
  "break",
  "class",
  "continue",
  "def",
  "del",
  "elif",
  "else",
  "except",
  "finally",
  "for",
  "from",
  "global",
  "if",
  "import",
  "in",
  "is",
  "lambda",
  "nonlocal",
  "not",
  "or",
  "pass",
  "raise",
  "return",
  "try",
  "while",
  "with",
  "yield",
]);

const BUILTINS = new Set([
  "self",
  "cls",
  "str",
  "int",
  "float",
  "bool",
  "list",
  "dict",
  "set",
  "tuple",
  "len",
  "print",
  "range",
  "isinstance",
  "Exception",
  "ValueError",
  "Optional",
]);

const TOKEN_RE =
  /(#.*$|"""[\s\S]*?"""|'''[\s\S]*?'''|[frbuFRBU]?"(?:\\.|[^"\\])*"|[frbuFRBU]?'(?:\\.|[^'\\])*'|@[A-Za-z_][A-Za-z0-9_.]*|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function highlightLineTokens(line) {
  const parts = [];
  let lastIndex = 0;

  TOKEN_RE.lastIndex = 0;
  let match;
  while ((match = TOKEN_RE.exec(line)) !== null) {
    if (match.index > lastIndex) {
      parts.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    let className = "";

    if (token.startsWith("#")) {
      className = "text-slate-500 italic";
    } else if (
      token.startsWith('"') ||
      token.startsWith("'") ||
      /^[frbuFRBU]["']/.test(token)
    ) {
      className = "text-emerald-300";
    } else if (token.startsWith("@")) {
      className = "text-violet-300";
    } else if (/^\d/.test(token)) {
      className = "text-amber-300";
    } else if (KEYWORDS.has(token)) {
      className = "text-blue-400 font-medium";
    } else if (BUILTINS.has(token)) {
      className = "text-cyan-300";
    }

    if (className) {
      parts.push(
        <span key={`${match.index}-${token}`} className={className}>
          {token}
        </span>
      );
    } else {
      parts.push(token);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < line.length) {
    parts.push(line.slice(lastIndex));
  }
  return parts.length > 0 ? parts : [" "];
}

export function PythonCodeBlock({ code, startLine = 1 }) {
  const lines = (code || "").split("\n");

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#070a12] font-mono text-xs leading-6">
      <table className="w-full border-collapse">
        <tbody>
          {lines.map((line, idx) => {
            const lineNumber = startLine + idx;
            return (
              <tr
                key={lineNumber}
                className="hover:bg-slate-800/40 transition-colors"
              >
                <td className="select-none border-r border-slate-800/80 px-3 py-0.5 text-right text-[11px] text-slate-600 w-12 align-top">
                  {lineNumber}
                </td>
                <td className="px-3 py-0.5 text-slate-200 whitespace-pre">
                  {highlightLineTokens(line)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
