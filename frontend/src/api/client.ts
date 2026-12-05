import type {
  ActorRole,
  ChannelType,
  CsvImportResponse,
  DocumentListResponse,
  DocumentResponse,
  DocumentState,
  DraftExportResponse,
  DraftListResponse,
  DraftResponse,
  DraftReviewRequest,
  DraftStatus,
  EventListResponse,
  HealthResponse,
  IngestResponse,
  KnowledgeAskRequest,
  KnowledgeAskResponse,
  LeadDetailResponse,
  LeadListResponse,
  LeadResponse,
  LeadStatus,
  LeadUpdatePayload,
  ProcessEventResponse,
  RunResponse,
  ValidationFieldError,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api/v1";
const ACTOR_ROLE_STORAGE_KEY = "leadops.actor_role";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly fieldErrors: ValidationFieldError[];

  constructor(
    status: number,
    code: string,
    message: string,
    fieldErrors: ValidationFieldError[] = []
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.fieldErrors = fieldErrors;
  }
}

export function getStoredActorRole(): ActorRole {
  if (typeof window === "undefined") {
    return "admin";
  }
  const saved = window.localStorage.getItem(ACTOR_ROLE_STORAGE_KEY);
  return saved === "reviewer" ? "reviewer" : "admin";
}

export function setStoredActorRole(role: ActorRole): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(ACTOR_ROLE_STORAGE_KEY, role);
  }
}

function buildQuery(
  params: Record<string, string | number | boolean | null | undefined>
): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      search.set(key, String(value));
    }
  }
  const encoded = search.toString();
  return encoded ? `?${encoded}` : "";
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  const status = response.status;
  let raw: unknown = null;
  try {
    const text = await response.text();
    raw = text ? JSON.parse(text) : null;
  } catch {
    raw = null;
  }

  if (raw && typeof raw === "object" && "detail" in raw) {
    const detail = (raw as { detail: unknown }).detail;

    // Backend DomainError envelope: {"detail": {"code": "...", "message": "..."}}
    if (
      detail &&
      typeof detail === "object" &&
      !Array.isArray(detail) &&
      "code" in detail &&
      "message" in detail
    ) {
      const typed = detail as { code: unknown; message: unknown };
      return new ApiError(
        status,
        String(typed.code || "DOMAIN_ERROR"),
        String(typed.message || "Request failed.")
      );
    }

    // FastAPI 422 validation error list
    if (Array.isArray(detail)) {
      const fieldErrors: ValidationFieldError[] = detail.map((entry) => {
        const item = entry as { loc?: unknown[]; msg?: unknown };
        const loc = Array.isArray(item.loc)
          ? item.loc
              .filter((part) => part !== "body")
              .map(String)
              .join(".")
          : "request";
        return {
          field: loc || "request",
          message: String(item.msg || "Invalid value"),
        };
      });
      const summary =
        fieldErrors.length > 0
          ? fieldErrors.map((e) => `${e.field}: ${e.message}`).join("; ")
          : "Validation failed.";
      return new ApiError(status, "VALIDATION_ERROR", summary, fieldErrors);
    }

    if (typeof detail === "string") {
      return new ApiError(status, "HTTP_ERROR", detail);
    }
  }

  return new ApiError(
    status,
    `HTTP_${status}`,
    response.statusText || `Request failed with status ${status}.`
  );
}

async function request<T>(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    formData?: FormData;
    role?: ActorRole;
    signal?: AbortSignal;
  } = {}
): Promise<T> {
  const headers = new Headers();
  headers.set("X-User-Role", options.role ?? getStoredActorRole());

  let body: BodyInit | undefined;
  if (options.formData) {
    body = options.formData;
  } else if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? "GET",
      headers,
      body,
      signal: options.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(0, "REQUEST_ABORTED", "Request was cancelled.");
    }
    throw new ApiError(
      0,
      "NETWORK_ERROR",
      "Unable to reach the LeadOps API server. Ensure the backend is running."
    );
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export function normalizeUnknownError(error: unknown): ApiError {
  if (error instanceof ApiError) {
    return error;
  }
  if (error instanceof Error) {
    return new ApiError(0, "CLIENT_ERROR", error.message);
  }
  return new ApiError(0, "UNKNOWN_ERROR", "An unexpected error occurred.");
}

export const healthApi = {
  check: () => request<HealthResponse>("/health"),
};

export const leadsApi = {
  list: (params: {
    limit?: number;
    offset?: number;
    status?: LeadStatus | "";
    channel?: ChannelType | "";
    q?: string;
    date_from?: string;
    date_to?: string;
  }) =>
    request<LeadListResponse>(
      `/leads${buildQuery({
        limit: params.limit ?? 20,
        offset: params.offset ?? 0,
        status: params.status || undefined,
        channel: params.channel || undefined,
        q: params.q?.trim() || undefined,
        date_from: params.date_from || undefined,
        date_to: params.date_to || undefined,
      })}`
    ),
  getDetail: (leadId: string) =>
    request<LeadDetailResponse>(`/leads/${leadId}`),
  update: (leadId: string, payload: LeadUpdatePayload) =>
    request<LeadResponse>(`/leads/${leadId}`, {
      method: "PATCH",
      body: payload,
    }),
};

export const ingestApi = {
  ingestChannel: (channel: ChannelType, payload: Record<string, unknown>) =>
    request<IngestResponse>(`/ingest/${channel}`, {
      method: "POST",
      body: payload,
    }),
  importCsv: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<CsvImportResponse>("/imports/csv", {
      method: "POST",
      formData,
    });
  },
  listEvents: (params: {
    limit?: number;
    offset?: number;
    identity_conflict?: boolean;
  }) =>
    request<EventListResponse>(
      `/events${buildQuery({
        limit: params.limit ?? 20,
        offset: params.offset ?? 0,
        identity_conflict: params.identity_conflict,
      })}`
    ),
};

export const runsApi = {
  processEvent: (eventId: string) =>
    request<ProcessEventResponse>(`/events/${eventId}/process`, {
      method: "POST",
    }),
  getRun: (runId: string) => request<RunResponse>(`/runs/${runId}`),
};

export const documentsApi = {
  list: (params: {
    limit?: number;
    offset?: number;
    state?: DocumentState | "";
    source?: string;
  }) =>
    request<DocumentListResponse>(
      `/documents${buildQuery({
        limit: params.limit ?? 50,
        offset: params.offset ?? 0,
        state: params.state || undefined,
        source: params.source?.trim() || undefined,
      })}`
    ),
  upload: (params: { file: File; title: string; source: string }) => {
    const formData = new FormData();
    formData.append("file", params.file);
    formData.append("title", params.title);
    formData.append("source", params.source);
    return request<DocumentResponse>("/documents", {
      method: "POST",
      formData,
    });
  },
  activate: (documentId: string) =>
    request<DocumentResponse>(`/documents/${documentId}/activate`, {
      method: "POST",
    }),
  retire: (documentId: string) =>
    request<DocumentResponse>(`/documents/${documentId}/retire`, {
      method: "POST",
    }),
};

export const knowledgeApi = {
  ask: (payload: KnowledgeAskRequest) =>
    request<KnowledgeAskResponse>("/knowledge/ask", {
      method: "POST",
      body: payload,
    }),
};

export const draftsApi = {
  list: (params: {
    limit?: number;
    offset?: number;
    status?: DraftStatus | "";
    lead_id?: string;
  }) =>
    request<DraftListResponse>(
      `/drafts${buildQuery({
        limit: params.limit ?? 50,
        offset: params.offset ?? 0,
        status: params.status || undefined,
        lead_id: params.lead_id || undefined,
      })}`
    ),
  getDetail: (draftId: string) =>
    request<DraftResponse>(`/drafts/${draftId}`),
  review: (draftId: string, payload: DraftReviewRequest) =>
    request<DraftResponse>(`/drafts/${draftId}/review`, {
      method: "POST",
      body: payload,
    }),
  exportApproved: (draftId: string) =>
    request<DraftExportResponse>(`/drafts/${draftId}/export`),
};
