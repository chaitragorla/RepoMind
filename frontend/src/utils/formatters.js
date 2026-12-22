export const EXAMPLE_QUESTIONS = [
  "Where is authentication handled?",
  "Which function validates JWT tokens?",
  "What happens when a request reaches /login?",
  "How is database initialization or persistence implemented?",
];

export function validateGitHubUrlClient(rawUrl) {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) {
    return "Please enter a public GitHub repository URL.";
  }
  if (/\s/.test(trimmed)) {
    return "Repository URL must not contain whitespace.";
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return "Enter a valid URL such as https://github.com/owner/repo.";
  }
  if (parsed.protocol !== "https:") {
    return "Only HTTPS public GitHub URLs are supported (https://github.com/owner/repo).";
  }
  if (parsed.hostname.toLowerCase() !== "github.com" || parsed.port) {
    return "Only github.com URLs without custom ports are supported.";
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    return "URL must not contain credentials, query parameters, or fragments.";
  }
  const segments = parsed.pathname.split("/").filter(Boolean);
  if (segments.length !== 2) {
    return "URL must point directly to a repository: https://github.com/owner/repo";
  }
  return null;
}

export function formatLineRange(startLine, endLine) {
  if (startLine === endLine) {
    return `L${startLine}`;
  }
  return `L${startLine}–L${endLine}`;
}

export function formatScore(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return Number(value).toFixed(digits);
}

export function formatRelativeDate(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
