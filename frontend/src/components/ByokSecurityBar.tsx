import { useEffect, useState, type FormEvent } from "react";
import {
  clearEphemeralByokKey,
  hasEphemeralByokKey,
  setEphemeralByokKey,
  subscribeByokState,
} from "../api/byokStore";
import { xuplannerApi } from "../api/client";
import type { ConfigVerificationResponse } from "../api/types";

interface ByokSecurityBarProps {
  configStatus: ConfigVerificationResponse | null;
  onConfigRefresh: () => Promise<void>;
}

export function ByokSecurityBar({
  configStatus,
  onConfigRefresh,
}: ByokSecurityBarProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [draftKey, setDraftKey] = useState("");
  const [hasMemoryKey, setHasMemoryKey] = useState<boolean>(() =>
    hasEphemeralByokKey(),
  );
  const [feedback, setFeedback] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    return subscribeByokState(() => {
      setHasMemoryKey(hasEphemeralByokKey());
    });
  }, []);

  async function handleApplyKey(event: FormEvent) {
    event.preventDefault();
    const cleaned = draftKey.trim();
    if (!cleaned) {
      return;
    }
    setEphemeralByokKey(cleaned);
    setDraftKey("");
    setChecking(true);
    setFeedback(null);
    try {
      await onConfigRefresh();
      setFeedback(
        "Clave BYOK cargada únicamente en memoria de esta pestaña (nunca en localStorage).",
      );
    } catch (err) {
      clearEphemeralByokKey();
      setFeedback(
        err instanceof Error
          ? err.message
          : "La clave BYOK no superó la validación de formato.",
      );
    } finally {
      setChecking(false);
    }
  }

  async function handleClearKey() {
    clearEphemeralByokKey();
    setDraftKey("");
    setChecking(true);
    try {
      await onConfigRefresh();
      setFeedback("Clave BYOK eliminada de la memoria activa.");
    } finally {
      setChecking(false);
    }
  }

  async function handleProbeConnection() {
    setChecking(true);
    setFeedback(null);
    try {
      const res = await xuplannerApi.verifyConfig();
      await onConfigRefresh();
      setFeedback(
        res.gemini_configured
          ? `Conexión verificada (origen: ${res.key_source}, store=${String(res.store_interactions)}).`
          : "Sin API Key activa: operando con motores locales deterministas de respaldo.",
      );
    } catch (err) {
      setFeedback(
        err instanceof Error ? err.message : "No se pudo verificar el estado.",
      );
    } finally {
      setChecking(false);
    }
  }

  const connectionLabel = hasMemoryKey
    ? "Gemini conectado (BYOK en memoria)"
    : configStatus?.key_source === "environment"
      ? "Gemini conectado (.env servidor)"
      : "Modo local de respaldo (sin API Key)";

  const connectionBadgeClass =
    hasMemoryKey || configStatus?.gemini_configured ? "badge badge-ok" : "badge badge-warn";

  return (
    <section className="card" aria-label="Seguridad y Configuración BYOK">
      <div className="card-header" style={{ marginBottom: isOpen ? "0.85rem" : 0 }}>
        <div className="btn-row">
          <span className={connectionBadgeClass} data-testid="connection-status-badge">
            {connectionLabel}
          </span>
          <span className="badge badge-info">
            store={String(configStatus?.store_interactions ?? false)}
          </span>
          <span className="badge badge-info">
            PII Redactor: {configStatus?.pii_redaction_enabled !== false ? "Activo" : "Inactivo"}
          </span>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setIsOpen((prev) => !prev)}
          >
            {isOpen ? "Ocultar clave BYOK" : "Configurar API Key (BYOK)"}
          </button>
        </div>
      </div>

      {isOpen && (
        <div>
          <p className="muted" style={{ marginTop: 0 }}>
            <strong>Privacidad por diseño (RSEC-12):</strong> Tu{" "}
            <code>GEMINI_API_KEY</code> se mantiene exclusivamente en memoria de esta
            sesión activa y se envía por header <code>X-Gemini-Api-Key</code> hacia tu
            backend FastAPI. Jamás se guarda en <code>localStorage</code>, cookies ni
            base de datos.
          </p>

          <form onSubmit={handleApplyKey} className="btn-row">
            <input
              type="password"
              autoComplete="off"
              spellCheck={false}
              aria-label="Ingresar GEMINI_API_KEY en modo BYOK"
              placeholder="Pega tu GEMINI_API_KEY efímera..."
              value={draftKey}
              onChange={(e) => setDraftKey(e.target.value)}
              style={{
                flex: "1 1 280px",
                background: "var(--bg-input)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "8px",
                padding: "0.52rem 0.75rem",
              }}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={checking || draftKey.trim().length === 0}
            >
              Activar en memoria
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleProbeConnection}
              disabled={checking}
            >
              Verificar estado
            </button>
            {hasMemoryKey && (
              <button
                type="button"
                className="btn btn-danger"
                onClick={handleClearKey}
                disabled={checking}
              >
                Limpiar clave
              </button>
            )}
          </form>

          {feedback && (
            <div className="alert alert-info" style={{ marginTop: "0.75rem", marginBottom: 0 }}>
              {feedback}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
