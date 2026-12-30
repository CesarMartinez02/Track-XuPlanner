import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";
import { xuplannerApi } from "../api/client";
import type { RagAnswer, VaultDocument } from "../api/types";

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

export function VaultPage() {
  const [documents, setDocuments] = useState<VaultDocument[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [question, setQuestion] = useState("");
  const [ragAnswer, setRagAnswer] = useState<RagAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  async function refreshDocuments() {
    try {
      const list = await xuplannerApi.listDocuments();
      setDocuments(list);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "No se pudieron cargar los documentos.",
      );
    }
  }

  useEffect(() => {
    void refreshDocuments();
  }, []);

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    setErrorMessage(null);
    const file = e.target.files?.[0] ?? null;
    if (file && file.size > MAX_UPLOAD_BYTES) {
      setErrorMessage("El archivo supera el límite máximo permitido de 5 MB (RSEC-08).");
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  }

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (!selectedFile) {
      return;
    }
    setBusy(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const doc = await xuplannerApi.uploadDocument(selectedFile);
      setSelectedFile(null);
      await refreshDocuments();
      setStatusMessage(
        `Documento '${doc.filename}' indexado (${doc.chunk_count} fragmentos · modo ${doc.indexing_mode}).`,
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error subiendo documento.");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(documentId: string) {
    setBusy(true);
    setErrorMessage(null);
    try {
      await xuplannerApi.deleteDocument(documentId);
      await refreshDocuments();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error eliminando documento.");
    } finally {
      setBusy(false);
    }
  }

  async function handleQuery(e: FormEvent) {
    e.preventDefault();
    if (!question.trim()) {
      return;
    }
    setBusy(true);
    setErrorMessage(null);
    try {
      const answer = await xuplannerApi.queryDocuments(question.trim());
      setRagAnswer(answer);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Error consultando la bóveda RAG.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      {errorMessage && <div className="alert alert-error">{errorMessage}</div>}
      {statusMessage && <div className="alert alert-info">{statusMessage}</div>}

      <div className="grid-2">
        {/* Document Ingestion (`RF-04`, `RF-05`, `RSEC-08`) */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Subir Reserva, Ticket o Póliza (RF-04)</h2>
            <span className="badge badge-info">PDF / TXT · Máx 5 MB</span>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            Los datos personales (correos, teléfonos, DNI, códigos de reserva) se
            enmascaran reversiblemente antes de tocar cualquier LLM (<code>RSEC-05</code>).
          </p>

          <form onSubmit={handleUpload}>
            <div className="field">
              <label htmlFor="vault-file">Archivo de reserva o reglas</label>
              <input
                id="vault-file"
                type="file"
                accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
                onChange={handleFileChange}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || !selectedFile}
            >
              Indexar documento
            </button>
          </form>
        </section>

        {/* Direct Grounded RAG Q&A (`RF-06`) */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Consulta Verificada con Citas (RF-06)</h2>
            <span className="badge badge-ok">Cero alucinaciones</span>
          </div>
          <form onSubmit={handleQuery}>
            <div className="field">
              <label htmlFor="rag-question">
                Pregunta sobre horarios, cancelación o tolerancia
              </label>
              <input
                id="rag-question"
                placeholder="Ej. ¿Cuál es la ventana de cancelación del hotel?"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || question.trim().length < 2}
            >
              Consultar bóveda
            </button>
          </form>

          {ragAnswer && (
            <div style={{ marginTop: "1rem" }} data-testid="rag-answer-panel">
              {ragAnswer.degraded && ragAnswer.warning && (
                <div className="alert alert-warn">{ragAnswer.warning}</div>
              )}
              <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
                <span
                  className={
                    ragAnswer.found_in_documents ? "badge badge-ok" : "badge badge-warn"
                  }
                >
                  {ragAnswer.found_in_documents
                    ? "Respaldado en documentos"
                    : "Abstención verificada (sin evidencia)"}
                </span>
                <span className="badge badge-info">Modo: {ragAnswer.indexing_mode}</span>
              </div>
              <p style={{ margin: "0.4rem 0 0.6rem" }}>{ragAnswer.answer}</p>

              {ragAnswer.citations.map((cit) => (
                <div key={cit.chunk_id} className="citation-box">
                  <div>
                    <strong>Fuente: {cit.filename}</strong> · Fragmento #{cit.chunk_index + 1}
                    {cit.page_number ? ` (Pág. ${cit.page_number})` : ""}
                  </div>
                  <div className="muted" style={{ marginTop: "0.25rem" }}>
                    “{cit.excerpt}”
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Indexed Vault Documents & Extracted Metadata (`RF-05`, `RF-15`) */}
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Bóveda de Documentos Indexados (RF-15)</h2>
          <span className="badge badge-info">{documents.length} documentos</span>
        </div>

        <ul className="item-list">
          {documents.map((doc) => (
            <li key={doc.id} className="item-row">
              <div style={{ flex: "1 1 420px" }}>
                <div className="btn-row">
                  <strong>{doc.filename}</strong>
                  <span className="badge badge-info">
                    {doc.indexing_mode === "hybrid"
                      ? "Híbrido (Embeddings + BM25)"
                      : "Léxico Local (BM25)"}
                  </span>
                  <span className="badge badge-ok">
                    {doc.chunk_count} fragmentos · {doc.metadata.reservation_kind}
                  </span>
                  {doc.injection_detected && (
                    <span className="badge badge-danger">
                      Prompt Injection neutralizado
                    </span>
                  )}
                </div>

                <div className="muted" style={{ marginTop: "0.4rem" }}>
                  {doc.metadata.event_date_iso && (
                    <div>Fecha detectada: {doc.metadata.event_date_iso}</div>
                  )}
                  {doc.metadata.check_in_or_tolerance && (
                    <div>
                      Check-in / Tolerancia: {doc.metadata.check_in_or_tolerance}
                    </div>
                  )}
                  {doc.metadata.cancellation_policy && (
                    <div>
                      Política de cancelación: {doc.metadata.cancellation_policy}
                    </div>
                  )}
                </div>
              </div>

              <button
                type="button"
                className="btn btn-danger"
                onClick={() => handleDelete(doc.id)}
                disabled={busy}
              >
                Eliminar
              </button>
            </li>
          ))}
          {documents.length === 0 && (
            <li className="muted">
              Tu bóveda está vacía. Sube un PDF o TXT de reserva para activar citas RAG.
            </li>
          )}
        </ul>
      </section>
    </div>
  );
}
