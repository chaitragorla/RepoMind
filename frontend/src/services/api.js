const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json().catch(() => null)
    : null;

  if (!response.ok) {
    const detail =
      (data && (data.detail || data.message)) ||
      `Request failed with status ${response.status}`;
    throw new ApiError(
      typeof detail === "string" ? detail : JSON.stringify(detail),
      response.status
    );
  }
  return data;
}

export const api = {
  getHealth: () => request("/health"),

  listRepositories: () => request("/repositories"),
  getRepository: (repoId) => request(`/repositories/${encodeURIComponent(repoId)}`),
  indexRepository: (url) =>
    request("/repositories", {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  getJobStatus: (jobId) => request(`/jobs/${encodeURIComponent(jobId)}`),
  deleteRepository: (repoId) =>
    request(`/repositories/${encodeURIComponent(repoId)}`, {
      method: "DELETE",
    }),

  listConversations: (repoId) =>
    request(`/repositories/${encodeURIComponent(repoId)}/conversations`),
  createConversation: (repoId, title = "New Conversation") =>
    request(`/repositories/${encodeURIComponent(repoId)}/conversations`, {
      method: "POST",
      body: JSON.stringify({ title }),
    }),
  getConversation: (conversationId) =>
    request(`/conversations/${encodeURIComponent(conversationId)}`),
  clearConversationMessages: (conversationId) =>
    request(`/conversations/${encodeURIComponent(conversationId)}/messages`, {
      method: "DELETE",
    }),
  deleteConversation: (conversationId) =>
    request(`/conversations/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    }),
  askQuestion: (repoId, { question, conversationId = null, mode = "hybrid" }) =>
    request(`/repositories/${encodeURIComponent(repoId)}/ask`, {
      method: "POST",
      body: JSON.stringify({
        question,
        conversation_id: conversationId,
        mode,
      }),
    }),

  getEvaluationDatasets: () => request("/evaluation/datasets"),
  getEvaluationHistory: () => request("/evaluation/history"),
  runEvaluation: ({ datasetName, mode = "both" }) =>
    request("/evaluation/run", {
      method: "POST",
      body: JSON.stringify({ dataset_name: datasetName, mode }),
    }),
};
