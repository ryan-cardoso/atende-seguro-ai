/**
 * Cliente HTTP da API do AtendeSeguro AI.
 * Segredos BYOK trafegam somente no header da requisição em memória.
 */

export class ApiError extends Error {
  /**
   * @param {string} message
   * @param {number} status
   * @param {string} code
   */
  constructor(message, status = 0, code = "API_ERROR") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

function extractErrorMessage(payload, fallback) {
  if (typeof payload === "string" && payload.trim()) {
    return payload.trim();
  }
  if (payload && typeof payload === "object") {
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail.trim();
    }
    if (Array.isArray(payload.detail)) {
      const messages = payload.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item.msg === "string") {
            const location = Array.isArray(item.loc) ? item.loc.join(".") : "";
            return location ? `${location}: ${item.msg}` : item.msg;
          }
          return "";
        })
        .filter(Boolean);
      if (messages.length) return messages.join(" | ");
    }
    if (typeof payload.message === "string" && payload.message.trim()) {
      return payload.message.trim();
    }
  }
  return fallback;
}

async function request(path, options = {}) {
  const { method = "GET", body, headers = {} } = options;
  const requestHeaders = { Accept: "application/json", ...headers };
  let requestBody;

  if (body instanceof FormData) {
    requestBody = body;
  } else if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    requestBody = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(path, {
      method,
      headers: requestHeaders,
      body: requestBody,
    });
  } catch {
    throw new ApiError(
      "Não foi possível conectar ao servidor local. Verifique se o FastAPI está em execução.",
      0,
      "NETWORK_ERROR",
    );
  }

  const rawText = await response.text();
  let payload = null;
  if (rawText) {
    try {
      payload = JSON.parse(rawText);
    } catch {
      payload = rawText;
    }
  }

  if (!response.ok) {
    const message = extractErrorMessage(
      payload,
      `Falha na requisição (HTTP ${response.status}).`,
    );
    const code =
      payload && typeof payload === "object" && typeof payload.code === "string"
        ? payload.code
        : "API_ERROR";
    throw new ApiError(message, response.status, code);
  }

  return payload;
}

export const api = {
  health() {
    return request("/api/health");
  },

  listKnowledgeBases() {
    return request("/api/knowledge-bases");
  },

  getKnowledgeBase(kbId) {
    return request(`/api/knowledge-bases/${encodeURIComponent(kbId)}`);
  },

  listDocuments(kbId) {
    return request(`/api/knowledge-bases/${encodeURIComponent(kbId)}/documents`);
  },

  listChunks(kbId, limit = 500) {
    const params = new URLSearchParams({ limit: String(limit) });
    return request(
      `/api/knowledge-bases/${encodeURIComponent(kbId)}/chunks?${params.toString()}`,
    );
  },

  searchKnowledge(kbId, query, topK = 5) {
    const params = new URLSearchParams({ q: query, top_k: String(topK) });
    return request(
      `/api/knowledge-bases/${encodeURIComponent(kbId)}/search?${params.toString()}`,
    );
  },

  uploadDocument(kbId, file, title = "") {
    const form = new FormData();
    form.append("file", file);
    const cleanTitle = title.trim();
    if (cleanTitle) form.append("title", cleanTitle);
    return request(`/api/knowledge-bases/${encodeURIComponent(kbId)}/documents`, {
      method: "POST",
      body: form,
    });
  },

  deleteDocument(kbId, docId) {
    return request(
      `/api/knowledge-bases/${encodeURIComponent(kbId)}/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" },
    );
  },

  analyzeTriage(payload, inMemoryApiKey = "") {
    const headers = {};
    if (inMemoryApiKey) {
      headers["X-LLM-API-Key"] = inMemoryApiKey;
    }
    return request("/api/triage/analyze", {
      method: "POST",
      body: payload,
      headers,
    });
  },

  listTickets(filters = {}) {
    const params = new URLSearchParams();
    for (const key of ["guardrail_status", "human_decision", "urgency", "kb_id"]) {
      const value = filters[key];
      if (value) params.set(key, value);
    }
    params.set("limit", String(filters.limit || 100));
    return request(`/api/triage/tickets?${params.toString()}`);
  },

  getTicket(ticketId) {
    return request(`/api/tickets/${encodeURIComponent(ticketId)}`);
  },

  submitDecision(ticketId, payload) {
    return request(`/api/tickets/${encodeURIComponent(ticketId)}/decision`, {
      method: "POST",
      body: payload,
    });
  },

  getMetricsOverview() {
    return request("/api/metrics/overview");
  },

  runEvals(payload) {
    return request("/api/evals/run", {
      method: "POST",
      body: payload,
    });
  },

  getLatestEval() {
    return request("/api/evals/latest");
  },

  exportTickets(format = "csv") {
    const params = new URLSearchParams({ format });
    return request(`/api/triage/tickets/export?${params.toString()}`);
  },

  restoreSeed(kbId) {
    return request(
      `/api/knowledge-bases/${encodeURIComponent(kbId)}/restore-seed`,
      { method: "POST" },
    );
  },
};

export default api;
