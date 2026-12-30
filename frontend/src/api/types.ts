/**
 * Strict TypeScript mirror of Track-XuPlanner FastAPI Pydantic v2 domain and API contracts.
 */

export type TransportMode = "walking" | "cycling" | "driving" | "transit";
export type PlanCategory = "daily" | "meeting" | "event" | "getaway" | "transit";
export type PlanPriority = "low" | "medium" | "high" | "critical";
export type PlanStatus = "scheduled" | "completed" | "cancelled";
export type RouteProviderName = "openrouteservice" | "osrm" | "haversine-fallback";
export type DocumentType = "pdf" | "text";
export type ReservationKind =
  | "flight"
  | "train_bus"
  | "hotel"
  | "restaurant"
  | "event_ticket"
  | "insurance_policy"
  | "other";
export type IndexingMode = "hybrid" | "lexical-fallback";
export type MetadataExtractionSource = "gemini" | "heuristic-fallback";
export type DisruptionType = "rain" | "delay" | "schedule_conflict" | "other";
export type ProposalStatus = "pending" | "confirmed" | "rejected";
export type ProposalActionKind =
  | "reschedule_plan"
  | "change_transport_mode"
  | "cancel_plan";
export type CopilotIntent =
  | "daily_planning"
  | "disruption_replan"
  | "document_qa"
  | "general_logistics";
export type ApiKeySource = "byok_header" | "environment" | "none";

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
  environment: string;
}

export interface ConfigVerificationResponse {
  gemini_configured: boolean;
  key_source: ApiKeySource;
  allow_byok_header: boolean;
  store_interactions: boolean;
  pii_redaction_enabled: boolean;
  models: {
    agent: string;
    light: string;
    embedding: string;
  };
}

export interface SavedLocation {
  id: string;
  alias: string;
  latitude: number;
  longitude: number;
  address_private: string | null;
  created_at: string;
  updated_at: string;
}

export interface LocationCreatePayload {
  alias: string;
  latitude: number;
  longitude: number;
  address_private?: string | null;
}

export interface MobilityPreference {
  preferred_mode: TransportMode;
  arrival_buffer_minutes: number;
  max_rain_walk_minutes: number;
  rain_probability_threshold: number;
  avoid_tolls: boolean;
  accessibility_notes: string | null;
  updated_at: string;
}

export interface PreferenceUpsertPayload {
  preferred_mode: TransportMode;
  arrival_buffer_minutes: number;
  max_rain_walk_minutes: number;
  rain_probability_threshold: number;
  avoid_tolls: boolean;
  accessibility_notes?: string | null;
}

export interface Plan {
  id: string;
  title: string;
  category: PlanCategory;
  start_at: string;
  end_at: string;
  origin_alias: string | null;
  destination_alias: string;
  transport_mode: TransportMode | null;
  priority: PlanPriority;
  status: PlanStatus;
  notes: string | null;
  created_at: string;
  updated_at: string;
}

export interface PlanCreatePayload {
  title: string;
  category: PlanCategory;
  start_at: string;
  end_at: string;
  origin_alias?: string | null;
  destination_alias: string;
  transport_mode?: TransportMode | null;
  priority: PlanPriority;
  status?: PlanStatus;
  notes?: string | null;
}

export interface PlanUpdatePayload {
  title?: string;
  category?: PlanCategory;
  start_at?: string;
  end_at?: string;
  origin_alias?: string | null;
  destination_alias?: string;
  transport_mode?: TransportMode | null;
  priority?: PlanPriority;
  status?: PlanStatus;
  notes?: string | null;
}

export interface HourlyWeatherPoint {
  timestamp: string;
  temperature_c: number;
  precipitation_probability: number;
  precipitation_mm: number;
  weather_code: number;
  wind_speed_kmh: number;
  is_rain_risk: boolean;
}

export interface WeatherForecast {
  location_alias: string | null;
  target_time: string;
  summary_point: HourlyWeatherPoint;
  hourly: HourlyWeatherPoint[];
  provider: string;
}

export interface RouteEstimate {
  origin_alias: string | null;
  destination_alias: string | null;
  mode: TransportMode;
  distance_km: number;
  duration_minutes: number;
  provider: RouteProviderName;
  degraded: boolean;
  warning: string | null;
}

export interface ExtractedTicketMetadata {
  reservation_kind: ReservationKind;
  provider_name: string | null;
  event_date_iso: string | null;
  location_label: string | null;
  cancellation_policy: string | null;
  check_in_or_tolerance: string | null;
  extraction_source: MetadataExtractionSource;
}

export interface VaultDocument {
  id: string;
  filename: string;
  document_type: DocumentType;
  content_type: string;
  size_bytes: number;
  sha256_hash: string;
  chunk_count: number;
  indexing_mode: IndexingMode;
  injection_detected: boolean;
  metadata: ExtractedTicketMetadata;
  created_at: string;
}

export interface DocumentCitation {
  document_id: string;
  filename: string;
  chunk_id: string;
  chunk_index: number;
  page_number: number | null;
  excerpt: string;
  score: number;
}

export interface RagAnswer {
  answer: string;
  found_in_documents: boolean;
  citations: DocumentCitation[];
  indexing_mode: IndexingMode;
  degraded: boolean;
  warning: string | null;
}

export interface ProposedPlanChanges {
  start_at: string | null;
  end_at: string | null;
  transport_mode: TransportMode | null;
  status: PlanStatus | null;
  notes_append: string | null;
}

export interface PlanActionProposal {
  id: string;
  plan_id: string;
  action_kind: ProposalActionKind;
  summary: string;
  changes: ProposedPlanChanges;
  status: ProposalStatus;
  created_at: string;
  resolved_at: string | null;
}

export interface MobilityOption {
  option_id: string;
  title: string;
  recommended_departure_at: string | null;
  transport_mode: TransportMode | null;
  estimated_duration_minutes: number | null;
  pros: string[];
  cons: string[];
  detected_constraints: string[];
  proposal_id: string | null;
}

export interface ToolInvocationMetric {
  tool_name: string;
  latency_ms: number;
  succeeded: boolean;
  degraded: boolean;
}

export interface AgentExecutionTrace {
  trace_id: string;
  prompt_version: string;
  tools_invoked: ToolInvocationMetric[];
  steps_taken: number;
  total_tokens: number;
  total_latency_ms: number;
}

export interface CopilotResponse {
  intent: CopilotIntent;
  answer: string;
  options: MobilityOption[];
  citations: DocumentCitation[];
  pending_proposals: PlanActionProposal[];
  warnings: string[];
  degraded: boolean;
  trace: AgentExecutionTrace;
}

export interface ProposalResolutionResult {
  proposal: PlanActionProposal;
  updated_plan: Plan | null;
}

export interface ToolObservabilityStats {
  tool_name: string;
  invocations: number;
  failures: number;
  degraded_calls: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
}

export interface ObservabilitySnapshot {
  agent_runs_total: number;
  agent_degraded_runs: number;
  rag_queries_total: number;
  rag_degraded_queries: number;
  documents_ingested_total: number;
  tokens_input_total: number;
  tokens_output_total: number;
  tokens_thought_total: number;
  tokens_total: number;
  agent_avg_latency_ms: number;
  agent_p95_latency_ms: number;
  prompt_version_counts: Record<string, number>;
  tools: Record<string, ToolObservabilityStats>;
  recent_traces: AgentExecutionTrace[];
}
