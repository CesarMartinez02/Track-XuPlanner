/**
 * Typed HTTP client communicating exclusively with Track-XuPlanner FastAPI `/api/v1/*` (`RSEC-12`).
 */

import { BYOK_HEADER_NAME, readByokHeaderForRequest } from "./byokStore";
import type {
  ConfigVerificationResponse,
  CopilotResponse,
  DisruptionType,
  HealthResponse,
  LocationCreatePayload,
  MobilityPreference,
  ObservabilitySnapshot,
  Plan,
  PlanActionProposal,
  PlanCreatePayload,
  PlanUpdatePayload,
  PreferenceUpsertPayload,
  ProposalResolutionResult,
  ProposalStatus,
  RagAnswer,
  RouteEstimate,
  SavedLocation,
  TransportMode,
  VaultDocument,
  WeatherForecast,
} from "./types";

const API_BASE = "/api/v1";

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly traceId: string | null;

  constructor(message: string, status: number, traceId: string | null = null) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.traceId = traceId;
  }
}

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  formData?: FormData;
  query?: Record<string, string | number | undefined | null>;
}

function buildUrl(
  path: string,
  query?: Record<string, string | number | undefined | null>,
): string {
  const fullPath = `${API_BASE}${path}`;
  if (!query) {
    return fullPath;
  }
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && String(value).length > 0) {
      params.set(key, String(value));
    }
  }
  const qs = params.toString();
  return qs ? `${fullPath}?${qs}` : fullPath;
}

function extractErrorMessage(payload: unknown, fallbackStatus: number): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg: unknown }).msg);
          }
          return JSON.stringify(item);
        })
        .join("; ");
    }
  }
  return `Error HTTP ${fallbackStatus} al comunicarse con el servidor.`;
}

async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, formData, query } = options;
  const headers = new Headers({
    Accept: "application/json",
  });

  const byokKey = readByokHeaderForRequest();
  if (byokKey) {
    headers.set(BYOK_HEADER_NAME, byokKey);
  }

  let requestBody: BodyInit | undefined;
  if (formData) {
    requestBody = formData;
  } else if (body !== undefined) {
    headers.set("Content-Type", "application/json");
    requestBody = JSON.stringify(body);
  }

  const response = await fetch(buildUrl(path, query), {
    method,
    headers,
    body: requestBody,
  });

  const traceId = response.headers.get("X-Trace-Id");

  if (response.status === 204) {
    return undefined as T;
  }

  let parsed: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    parsed = await response.json();
  } else {
    const rawText = await response.text();
    parsed = rawText ? { detail: rawText } : null;
  }

  if (!response.ok) {
    throw new ApiClientError(
      extractErrorMessage(parsed, response.status),
      response.status,
      traceId,
    );
  }

  return parsed as T;
}

export const xuplannerApi = {
  // --- Health, Safe Config & Sanitized AI Ops Metrics ---
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/health");
  },

  verifyConfig(): Promise<ConfigVerificationResponse> {
    return requestJson<ConfigVerificationResponse>("/health/config");
  },

  getObservabilityMetrics(): Promise<ObservabilitySnapshot> {
    return requestJson<ObservabilitySnapshot>("/health/metrics");
  },

  // --- Saved Locations (`RF-02`) ---
  listLocations(): Promise<SavedLocation[]> {
    return requestJson<SavedLocation[]>("/locations");
  },

  createLocation(payload: LocationCreatePayload): Promise<SavedLocation> {
    return requestJson<SavedLocation>("/locations", {
      method: "POST",
      body: payload,
    });
  },

  deleteLocation(alias: string): Promise<void> {
    return requestJson<void>(`/locations/${encodeURIComponent(alias)}`, {
      method: "DELETE",
    });
  },

  // --- Mobility Preferences (`RF-03`) ---
  getPreferences(): Promise<MobilityPreference> {
    return requestJson<MobilityPreference>("/preferences");
  },

  savePreferences(payload: PreferenceUpsertPayload): Promise<MobilityPreference> {
    return requestJson<MobilityPreference>("/preferences", {
      method: "PUT",
      body: payload,
    });
  },

  // --- Agenda Plans (`RF-01`) ---
  listPlans(): Promise<Plan[]> {
    return requestJson<Plan[]>("/plans");
  },

  createPlan(payload: PlanCreatePayload): Promise<Plan> {
    return requestJson<Plan>("/plans", {
      method: "POST",
      body: payload,
    });
  },

  updatePlan(planId: string, payload: PlanUpdatePayload): Promise<Plan> {
    return requestJson<Plan>(`/plans/${encodeURIComponent(planId)}`, {
      method: "PATCH",
      body: payload,
    });
  },

  deletePlan(planId: string): Promise<void> {
    return requestJson<void>(`/plans/${encodeURIComponent(planId)}`, {
      method: "DELETE",
    });
  },

  // --- Real-Time Mobility Conditions (`RF-07`, `RF-08`) ---
  getWeather(locationAlias: string, targetTimeIso?: string): Promise<WeatherForecast> {
    return requestJson<WeatherForecast>("/mobility/weather", {
      query: {
        location_alias: locationAlias,
        target_time: targetTimeIso,
      },
    });
  },

  getRoute(
    originAlias: string,
    destinationAlias: string,
    mode?: TransportMode,
  ): Promise<RouteEstimate> {
    return requestJson<RouteEstimate>("/mobility/route", {
      query: {
        origin_alias: originAlias,
        destination_alias: destinationAlias,
        mode,
      },
    });
  },

  // --- Document Vault & Hybrid RAG (`RF-04`, `RF-05`, `RF-06`) ---
  listDocuments(): Promise<VaultDocument[]> {
    return requestJson<VaultDocument[]>("/documents");
  },

  uploadDocument(file: File): Promise<VaultDocument> {
    const formData = new FormData();
    formData.append("file", file);
    return requestJson<VaultDocument>("/documents", {
      method: "POST",
      formData,
    });
  },

  deleteDocument(documentId: string): Promise<void> {
    return requestJson<void>(`/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
  },

  queryDocuments(question: string, topK = 4): Promise<RagAnswer> {
    return requestJson<RagAnswer>("/documents/query", {
      method: "POST",
      body: { question, top_k: topK },
    });
  },

  // --- Mobility Copilot, Disruptions & Human-in-the-Loop (`RF-09`, `RF-10`, `RF-11`) ---
  queryAssistant(question: string, referenceTimeIso?: string): Promise<CopilotResponse> {
    return requestJson<CopilotResponse>("/assistant/query", {
      method: "POST",
      body: {
        question,
        reference_time: referenceTimeIso ?? null,
      },
    });
  },

  analyzeDisruption(params: {
    disruption_type: DisruptionType;
    description: string;
    affected_plan_id?: string | null;
    delay_minutes: number;
    reference_time?: string | null;
  }): Promise<CopilotResponse> {
    return requestJson<CopilotResponse>("/assistant/disruptions", {
      method: "POST",
      body: params,
    });
  },

  listProposals(status?: ProposalStatus): Promise<PlanActionProposal[]> {
    return requestJson<PlanActionProposal[]>("/assistant/proposals", {
      query: { status },
    });
  },

  confirmProposal(proposalId: string, approved: boolean): Promise<ProposalResolutionResult> {
    return requestJson<ProposalResolutionResult>(
      `/assistant/actions/${encodeURIComponent(proposalId)}/confirm`,
      {
        method: "POST",
        body: { approved },
      },
    );
  },
};
