import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { BYOK_HEADER_NAME, clearEphemeralByokKey } from "../api/byokStore";

interface MockCallRecord {
  url: string;
  method: string;
  headers: Headers;
  body: string | null;
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
      "X-Trace-Id": "trace-frontend-test-01",
    },
  });
}

describe("Track-XuPlanner Frontend & RSEC-12 BYOK Security", () => {
  let recordedCalls: MockCallRecord[] = [];

  beforeEach(() => {
    recordedCalls = [];
    clearEphemeralByokKey();
    window.localStorage.clear();
    window.sessionStorage.clear();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";
      const headers = new Headers(init?.headers);
      const body = typeof init?.body === "string" ? init.body : null;
      recordedCalls.push({ url, method, headers, body });

      if (url.startsWith("/api/v1/health/config")) {
        const hasHeader = headers.has(BYOK_HEADER_NAME);
        return jsonResponse({
          gemini_configured: hasHeader,
          key_source: hasHeader ? "byok_header" : "none",
          allow_byok_header: true,
          store_interactions: false,
          pii_redaction_enabled: true,
          models: {
            agent: "gemini-4-hydrogen",
            light: "gemini-3.5-flash-lite",
            embedding: "gemini-embedding-001",
          },
        });
      }

      if (url.startsWith("/api/v1/health/metrics")) {
        return jsonResponse({
          agent_runs_total: 1,
          agent_degraded_runs: 0,
          rag_queries_total: 1,
          rag_degraded_queries: 0,
          documents_ingested_total: 1,
          tokens_input_total: 120,
          tokens_output_total: 65,
          tokens_thought_total: 0,
          tokens_total: 185,
          agent_avg_latency_ms: 22.4,
          agent_p95_latency_ms: 22.4,
          prompt_version_counts: { "mobility_agent@v1": 1 },
          tools: {},
          recent_traces: [],
        });
      }

      if (url === "/api/v1/locations" && method === "GET") {
        return jsonResponse([
          {
            id: "loc-1",
            alias: "Casa",
            latitude: 4.60971,
            longitude: -74.08175,
            address_private: "Calle Privada Local 10",
            created_at: "2026-12-30T07:00:00Z",
            updated_at: "2026-12-30T07:00:00Z",
          },
          {
            id: "loc-2",
            alias: "Oficina",
            latitude: 4.65333,
            longitude: -74.08365,
            address_private: null,
            created_at: "2026-12-30T07:00:00Z",
            updated_at: "2026-12-30T07:00:00Z",
          },
        ]);
      }

      if (url === "/api/v1/plans" && method === "GET") {
        return jsonResponse([
          {
            id: "plan-1",
            title: "Demo Trimestral",
            category: "meeting",
            start_at: "2026-12-30T09:00:00Z",
            end_at: "2026-12-30T10:00:00Z",
            origin_alias: "Casa",
            destination_alias: "Oficina",
            transport_mode: null,
            priority: "high",
            status: "scheduled",
            notes: null,
            created_at: "2026-12-30T07:00:00Z",
            updated_at: "2026-12-30T07:00:00Z",
          },
        ]);
      }

      if (url === "/api/v1/preferences" && method === "GET") {
        return jsonResponse({
          preferred_mode: "transit",
          arrival_buffer_minutes: 15,
          max_rain_walk_minutes: 8,
          rain_probability_threshold: 40,
          avoid_tolls: false,
          accessibility_notes: null,
          updated_at: "2026-12-30T07:00:00Z",
        });
      }

      if (url.startsWith("/api/v1/mobility/weather")) {
        return jsonResponse({
          location_alias: "Oficina",
          target_time: "2026-12-30T09:00:00Z",
          summary_point: {
            timestamp: "2026-12-30T09:00:00Z",
            temperature_c: 14.2,
            precipitation_probability: 80,
            precipitation_mm: 2.1,
            weather_code: 61,
            wind_speed_kmh: 13.0,
            is_rain_risk: true,
          },
          hourly: [],
          provider: "open-meteo",
        });
      }

      if (url.startsWith("/api/v1/mobility/route")) {
        return jsonResponse({
          origin_alias: "Casa",
          destination_alias: "Oficina",
          mode: "transit",
          distance_km: 6.4,
          duration_minutes: 24.0,
          provider: "haversine-fallback",
          degraded: true,
          warning:
            "Aviso: La información no está actualizada debido a una falla de conexión con el proveedor de rutas; la ruta, la distancia y el tiempo estimados son aproximados.",
        });
      }

      if (url === "/api/v1/documents" && method === "GET") {
        return jsonResponse([
          {
            id: "doc-1",
            filename: "reserva_hotel.txt",
            document_type: "text",
            content_type: "text/plain",
            size_bytes: 180,
            sha256_hash: "abc123",
            chunk_count: 1,
            indexing_mode: "hybrid",
            injection_detected: false,
            metadata: {
              reservation_kind: "hotel",
              provider_name: "Hotel Cumbre",
              event_date_iso: "2026-12-30",
              location_label: null,
              cancellation_policy: "Cancelación gratuita hasta 48 horas antes.",
              check_in_or_tolerance: "Check-in desde 15:00.",
              extraction_source: "gemini",
            },
            created_at: "2026-12-30T07:05:00Z",
          },
        ]);
      }

      if (url === "/api/v1/documents/query" && method === "POST") {
        return jsonResponse({
          answer:
            "Cancelación gratuita hasta 48 horas antes del check-in. [Fuente: reserva_hotel.txt]",
          found_in_documents: true,
          citations: [
            {
              document_id: "doc-1",
              filename: "reserva_hotel.txt",
              chunk_id: "chunk-1",
              chunk_index: 0,
              page_number: null,
              excerpt: "Cancelación gratuita hasta 48 horas antes del check-in.",
              score: 0.94,
            },
          ],
          indexing_mode: "hybrid",
          degraded: false,
          warning: null,
        });
      }

      if (url.startsWith("/api/v1/assistant/proposals")) {
        return jsonResponse([
          {
            id: "prop-1",
            plan_id: "plan-1",
            action_kind: "change_transport_mode",
            summary: "Cambiar transporte a vehículo protegido (driving)",
            changes: {
              start_at: null,
              end_at: null,
              transport_mode: "driving",
              status: null,
              notes_append: null,
            },
            status: "pending",
            created_at: "2026-12-30T07:30:00Z",
            resolved_at: null,
          },
        ]);
      }

      if (url === "/api/v1/assistant/disruptions" && method === "POST") {
        return jsonResponse({
          intent: "disruption_replan",
          answer:
            "Se detecta lluvia intensa (80%). Te propongo 2 alternativas respetando tu límite de caminata.",
          options: [
            {
              option_id: "opt-1",
              title: "Opción 1: Salir en vehículo protegido (driving)",
              recommended_departure_at: "2026-12-30T08:25:00Z",
              transport_mode: "driving",
              estimated_duration_minutes: 19,
              pros: ["Evita caminata bajo lluvia"],
              cons: ["Mayor tráfico"],
              detected_constraints: ["Máx. 8 min bajo lluvia"],
              proposal_id: "prop-1",
            },
            {
              option_id: "opt-2",
              title: "Opción 2: Mantener transit saliendo antes",
              recommended_departure_at: "2026-12-30T08:15:00Z",
              transport_mode: "transit",
              estimated_duration_minutes: 28,
              pros: ["Menor costo"],
              cons: ["Exposición moderada a lluvia"],
              detected_constraints: ["Tolerancia documental verificada"],
              proposal_id: null,
            },
          ],
          citations: [
            {
              document_id: "doc-1",
              filename: "reserva_hotel.txt",
              chunk_id: "chunk-1",
              chunk_index: 0,
              page_number: null,
              excerpt: "Tolerancia máxima verificada de 15 minutos.",
              score: 0.91,
            },
          ],
          pending_proposals: [
            {
              id: "prop-1",
              plan_id: "plan-1",
              action_kind: "change_transport_mode",
              summary: "Cambiar transporte a vehículo protegido (driving)",
              changes: {
                start_at: null,
                end_at: null,
                transport_mode: "driving",
                status: null,
                notes_append: null,
              },
              status: "pending",
              created_at: "2026-12-30T07:30:00Z",
              resolved_at: null,
            },
          ],
          warnings: [],
          degraded: false,
          trace: {
            trace_id: "trace-dis-01",
            prompt_version: "mobility_agent@v1",
            tools_invoked: [
              {
                tool_name: "get_weather_forecast",
                latency_ms: 8.5,
                succeeded: true,
                degraded: false,
              },
            ],
            steps_taken: 2,
            total_tokens: 185,
            total_latency_ms: 22.4,
          },
        });
      }

      if (url === "/api/v1/assistant/actions/prop-1/confirm" && method === "POST") {
        return jsonResponse({
          proposal: {
            id: "prop-1",
            plan_id: "plan-1",
            action_kind: "change_transport_mode",
            summary: "Cambiar transporte a vehículo protegido (driving)",
            changes: {
              start_at: null,
              end_at: null,
              transport_mode: "driving",
              status: null,
              notes_append: null,
            },
            status: "confirmed",
            created_at: "2026-12-30T07:30:00Z",
            resolved_at: "2026-12-30T07:31:00Z",
          },
          updated_plan: null,
        });
      }

      return jsonResponse({});
    });
  });

  afterEach(() => {
    cleanup();
    clearEphemeralByokKey();
    vi.restoreAllMocks();
  });

  it("keeps BYOK API key strictly in memory (zero localStorage/sessionStorage/DOM leakage) and clears cleanly", async () => {
    const user = userEvent.setup();
    const ephemeralKey = "ephemeral-byok-key-value-for-memory-test";

    render(<App />);

    await user.click(screen.getByRole("button", { name: /Configurar API Key/i }));
    const passwordInput = screen.getByLabelText(/Ingresar GEMINI_API_KEY en modo BYOK/i);
    expect(passwordInput).toHaveAttribute("type", "password");

    await user.type(passwordInput, ephemeralKey);
    await user.click(screen.getByRole("button", { name: /Activar en memoria/i }));

    await waitFor(() => {
      expect(screen.getByTestId("connection-status-badge")).toHaveTextContent(
        /BYOK en memoria/i,
      );
    });

    // RSEC-12: Zero storage persistence and zero plaintext leakage in rendered DOM
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.body.innerHTML).not.toContain(ephemeralKey);

    // Header was attached to `/api/v1/health/config`
    const authedCalls = recordedCalls.filter(
      (c) => c.headers.get(BYOK_HEADER_NAME) === ephemeralKey,
    );
    expect(authedCalls.length).toBeGreaterThanOrEqual(1);

    // Clearing key removes it from memory and stops sending header
    await user.click(screen.getByRole("button", { name: /Limpiar clave/i }));
    await waitFor(() => {
      expect(screen.getByTestId("connection-status-badge")).toHaveTextContent(
        /Modo local de respaldo/i,
      );
    });

    const lastConfigCall = recordedCalls
      .filter((c) => c.url.startsWith("/api/v1/health/config"))
      .at(-1);
    expect(lastConfigCall?.headers.has(BYOK_HEADER_NAME)).toBe(false);
  });

  it("renders structured disruption options with citations and enforces Human-in-the-Loop confirmation", async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(
      screen.getByRole("button", { name: /Generar opciones ante disrupción/i }),
    );

    await waitFor(() => {
      expect(screen.getByTestId("copilot-response-section")).toBeInTheDocument();
    });

    expect(screen.getByTestId("mobility-option-opt-1")).toHaveTextContent(
      /Salir en vehículo protegido/i,
    );
    expect(screen.getByTestId("mobility-option-opt-2")).toHaveTextContent(
      /Mantener transit/i,
    );
    expect(screen.getByText(/reserva_hotel\.txt/i)).toBeInTheDocument();

    // Confirm Human-in-the-Loop proposal
    await user.click(screen.getByRole("button", { name: /Confirmar cambio/i }));

    await waitFor(() => {
      expect(screen.getByTestId("hitl-resolution-banner")).toHaveTextContent(
        /Cambio confirmado y aplicado/i,
      );
    });

    const confirmCall = recordedCalls.find(
      (c) => c.url === "/api/v1/assistant/actions/prop-1/confirm",
    );
    expect(confirmCall).toBeDefined();
    expect(confirmCall?.body).toBe(JSON.stringify({ approved: true }));
  });

  it("displays degraded route warning banner in Agenda and grounded RAG citations in Vault", async () => {
    const user = userEvent.setup();
    render(<App />);

    // Navigate to Agenda and inspect real-time weather + degraded route fallback
    await user.click(screen.getByRole("button", { name: /Agenda, Alias y Preferencias/i }));
    await waitFor(() => {
      expect(screen.getByText("Demo Trimestral")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Clima y Ruta/i }));
    await waitFor(() => {
      expect(screen.getByTestId("degraded-route-banner")).toHaveTextContent(
        /falla de conexión/i,
      );
    });

    // Navigate to Vault and verify grounded RAG query + source citation
    await user.click(screen.getByRole("button", { name: /Bóveda de Reservas/i }));
    await waitFor(() => {
      expect(screen.getByText("reserva_hotel.txt")).toBeInTheDocument();
    });

    await user.type(
      screen.getByLabelText(/Pregunta sobre horarios, cancelación o tolerancia/i),
      "¿Cuál es la política de cancelación?",
    );
    await user.click(screen.getByRole("button", { name: /Consultar bóveda/i }));

    await waitFor(() => {
      expect(screen.getByTestId("rag-answer-panel")).toHaveTextContent(
        /Cancelación gratuita hasta 48 horas antes/i,
      );
    });
  });
});
