import { useEffect, useState, type FormEvent } from "react";
import { xuplannerApi } from "../api/client";
import type {
  CopilotResponse,
  DisruptionType,
  ObservabilitySnapshot,
  Plan,
  PlanActionProposal,
} from "../api/types";

interface CopilotPageProps {
  plans: Plan[];
  onAgendaMutated: () => Promise<void>;
}

export function CopilotPage({ plans, onAgendaMutated }: CopilotPageProps) {
  const [mode, setMode] = useState<"query" | "disruption">("disruption");
  const [question, setQuestion] = useState(
    "¿A qué hora debo salir hoy si llueve y qué tolerancia tengo en mis reservas?",
  );

  // Disruption form state
  const [disruptionType, setDisruptionType] = useState<DisruptionType>("rain");
  const [affectedPlanId, setAffectedPlanId] = useState<string>("");
  const [delayMinutes, setDelayMinutes] = useState<number>(25);
  const [description, setDescription] = useState(
    "Lluvia intensa en ruta y retraso de 25 minutos antes de salir.",
  );

  const [response, setResponse] = useState<CopilotResponse | null>(null);
  const [pendingProposals, setPendingProposals] = useState<PlanActionProposal[]>([]);
  const [metrics, setMetrics] = useState<ObservabilitySnapshot | null>(null);
  const [showMetrics, setShowMetrics] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [resolutionNotice, setResolutionNotice] = useState<string | null>(null);

  async function refreshProposalsAndMetrics() {
    try {
      const [propsList, obs] = await Promise.all([
        xuplannerApi.listProposals("pending"),
        xuplannerApi.getObservabilityMetrics(),
      ]);
      setPendingProposals(propsList);
      setMetrics(obs);
    } catch {
      // Non-blocking telemetry refresh
    }
  }

  useEffect(() => {
    void refreshProposalsAndMetrics();
  }, []);

  useEffect(() => {
    if (plans.length > 0 && !affectedPlanId) {
      setAffectedPlanId(plans[0].id);
    }
  }, [plans, affectedPlanId]);

  async function handleRunQuery(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErrorMessage(null);
    setResolutionNotice(null);
    try {
      const res = await xuplannerApi.queryAssistant(question.trim());
      setResponse(res);
      await refreshProposalsAndMetrics();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error consultando al copiloto.");
    } finally {
      setBusy(false);
    }
  }

  async function handleRunDisruption(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErrorMessage(null);
    setResolutionNotice(null);
    try {
      const res = await xuplannerApi.analyzeDisruption({
        disruption_type: disruptionType,
        description: description.trim(),
        affected_plan_id: affectedPlanId || null,
        delay_minutes: Number(delayMinutes),
      });
      setResponse(res);
      await refreshProposalsAndMetrics();
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Error generando opciones ante disrupción.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleDecision(proposalId: string, approved: boolean) {
    setBusy(true);
    setErrorMessage(null);
    setResolutionNotice(null);
    try {
      const outcome = await xuplannerApi.confirmProposal(proposalId, approved);
      await onAgendaMutated();
      await refreshProposalsAndMetrics();
      setResolutionNotice(
        approved
          ? `Cambio confirmado y aplicado sobre el plan (${outcome.proposal.summary}).`
          : `Propuesta rechazada sin modificar tu agenda (${outcome.proposal.summary}).`,
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "No se pudo procesar la confirmación HITL.",
      );
    } finally {
      setBusy(false);
    }
  }

  const proposalMap = new Map<string, PlanActionProposal>();
  for (const p of pendingProposals) {
    proposalMap.set(p.id, p);
  }
  if (response) {
    for (const p of response.pending_proposals) {
      if (proposalMap.has(p.id) || pendingProposals.length === 0) {
        proposalMap.set(p.id, p);
      }
    }
  }

  return (
    <div>
      {errorMessage && <div className="alert alert-error">{errorMessage}</div>}
      {resolutionNotice && (
        <div className="alert alert-info" data-testid="hitl-resolution-banner">
          {resolutionNotice}
        </div>
      )}

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">
            Copiloto Agéntico de Movilidad y Disrupciones (RF-09 · RF-10 · RF-11)
          </h2>
          <div className="btn-row">
            <button
              type="button"
              className={mode === "disruption" ? "btn btn-primary" : "btn btn-secondary"}
              onClick={() => setMode("disruption")}
            >
              Resolver Disrupción (2–3 opciones)
            </button>
            <button
              type="button"
              className={mode === "query" ? "btn btn-primary" : "btn btn-secondary"}
              onClick={() => setMode("query")}
            >
              Consulta Diaria
            </button>
          </div>
        </div>

        {mode === "query" ? (
          <form onSubmit={handleRunQuery}>
            <div className="field">
              <label htmlFor="copilot-question">Pregunta en lenguaje natural</label>
              <textarea
                id="copilot-question"
                rows={2}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || question.trim().length < 2}
            >
              {busy ? "Analizando agenda, clima, rutas y documentos..." : "Preguntar al copiloto"}
            </button>
          </form>
        ) : (
          <form onSubmit={handleRunDisruption}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="dis-type">Tipo de disrupción</label>
                <select
                  id="dis-type"
                  value={disruptionType}
                  onChange={(e) => setDisruptionType(e.target.value as DisruptionType)}
                >
                  <option value="rain">Lluvia fuerte / Clima adverso</option>
                  <option value="delay">Retraso en salida o tráfico</option>
                  <option value="schedule_conflict">Choque de horarios</option>
                  <option value="other">Otra incidencia</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="dis-plan">Plan afectado</label>
                <select
                  id="dis-plan"
                  value={affectedPlanId}
                  onChange={(e) => setAffectedPlanId(e.target.value)}
                >
                  <option value="">(Evaluar agenda general)</option>
                  {plans.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.title} ({p.origin_alias ?? "—"} → {p.destination_alias})
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="dis-delay">Minutos estimados de retraso</label>
                <input
                  id="dis-delay"
                  type="number"
                  min={0}
                  max={720}
                  value={delayMinutes}
                  onChange={(e) => setDelayMinutes(Number(e.target.value))}
                />
              </div>
            </div>
            <div className="field">
              <label htmlFor="dis-desc">Contexto de la disrupción</label>
              <textarea
                id="dis-desc"
                rows={2}
                required
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || description.trim().length < 3}
            >
              {busy ? "Calculando opciones accionables..." : "Generar opciones ante disrupción"}
            </button>
          </form>
        )}
      </section>

      {response && (
        <section className="card" data-testid="copilot-response-section">
          <div className="card-header">
            <h3 className="card-title">Recomendación del Copiloto</h3>
            <div className="btn-row">
              <span className="badge badge-info">Prompt: {response.trace.prompt_version}</span>
              <span className="badge badge-ok">
                Latencia: {response.trace.total_latency_ms.toFixed(1)} ms · Tokens:{" "}
                {response.trace.total_tokens}
              </span>
            </div>
          </div>

          {response.warnings.map((warn, idx) => (
            <div key={idx} className="alert alert-warn">
              {warn}
            </div>
          ))}

          <p style={{ marginTop: 0 }}>{response.answer}</p>

          {/* 2-3 Structured Actionable Options (`RF-10`) + Explicit HITL Control (`RF-11`) */}
          {response.options.length > 0 && (
            <div className="grid-options">
              {response.options.map((opt) => {
                const linkedProposal = opt.proposal_id
                  ? pendingProposals.find((p) => p.id === opt.proposal_id)
                  : undefined;

                return (
                  <article
                    key={opt.option_id}
                    className="option-card"
                    data-testid={`mobility-option-${opt.option_id}`}
                  >
                    <div>
                      <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
                        {opt.transport_mode && (
                          <span className="badge badge-info">Modo: {opt.transport_mode}</span>
                        )}
                        {opt.estimated_duration_minutes !== null && (
                          <span className="badge badge-ok">
                            {opt.estimated_duration_minutes.toFixed(0)} min
                          </span>
                        )}
                      </div>
                      <h4 style={{ margin: "0 0 0.45rem" }}>{opt.title}</h4>
                      {opt.recommended_departure_at && (
                        <div className="muted mono" style={{ marginBottom: "0.5rem" }}>
                          Salida sugerida: {opt.recommended_departure_at}
                        </div>
                      )}

                      {opt.pros.length > 0 && (
                        <div className="muted">
                          <strong>Pros:</strong> {opt.pros.join(" · ")}
                        </div>
                      )}
                      {opt.cons.length > 0 && (
                        <div className="muted">
                          <strong>Contras:</strong> {opt.cons.join(" · ")}
                        </div>
                      )}
                      {opt.detected_constraints.length > 0 && (
                        <div className="muted">
                          <strong>Restricciones:</strong> {opt.detected_constraints.join(" · ")}
                        </div>
                      )}
                    </div>

                    {linkedProposal && (
                      <div className="hitl-box" data-testid={`hitl-box-${linkedProposal.id}`}>
                        <div style={{ fontSize: "0.84rem", marginBottom: "0.5rem" }}>
                          <strong>Confirmación requerida (RF-11):</strong>{" "}
                          {linkedProposal.summary}
                        </div>
                        <div className="btn-row">
                          <button
                            type="button"
                            className="btn btn-success"
                            onClick={() => handleDecision(linkedProposal.id, true)}
                            disabled={busy}
                          >
                            Confirmar cambio
                          </button>
                          <button
                            type="button"
                            className="btn btn-danger"
                            onClick={() => handleDecision(linkedProposal.id, false)}
                            disabled={busy}
                          >
                            Rechazar
                          </button>
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          )}

          {/* Verifiable Document Citations (`RF-06`, `RF-16`) */}
          {response.citations.length > 0 && (
            <div style={{ marginTop: "1rem" }}>
              <strong>Citas Verificadas en tus Documentos:</strong>
              {response.citations.map((cit) => (
                <div key={cit.chunk_id} className="citation-box">
                  <strong>{cit.filename}</strong> (Fragmento #{cit.chunk_index + 1}): “
                  {cit.excerpt}”
                </div>
              ))}
            </div>
          )}

          {/* Sanitized Trace Summary (`RNF-04`) */}
          <div className="muted mono" style={{ marginTop: "0.95rem" }}>
            trace_id={response.trace.trace_id} · pasos={response.trace.steps_taken} · tools=[
            {response.trace.tools_invoked.map((t) => t.tool_name).join(", ")}]
          </div>
        </section>
      )}

      {/* Sanitized AI Ops Observability Drawer (`RNF-04`) */}
      <section className="card">
        <div className="card-header" style={{ marginBottom: showMetrics ? "0.8rem" : 0 }}>
          <h3 className="card-title">Observabilidad AI Ops (Cero PII · RNF-04)</h3>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => {
              setShowMetrics((prev) => !prev);
              void refreshProposalsAndMetrics();
            }}
          >
            {showMetrics ? "Ocultar métricas" : "Ver métricas de ejecución"}
          </button>
        </div>

        {showMetrics && metrics && (
          <div className="btn-row">
            <span className="badge badge-info">
              Ejecuciones agente: {metrics.agent_runs_total}
            </span>
            <span className="badge badge-info">
              Consultas RAG: {metrics.rag_queries_total}
            </span>
            <span className="badge badge-info">
              Docs indexados: {metrics.documents_ingested_total}
            </span>
            <span className="badge badge-ok">
              Latencia p95: {metrics.agent_p95_latency_ms.toFixed(1)} ms
            </span>
            <span className="badge badge-ok">Tokens totales: {metrics.tokens_total}</span>
          </div>
        )}
      </section>
    </div>
  );
}
