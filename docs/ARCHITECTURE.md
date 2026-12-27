# Arquitectura Técnica y ADRs — Track-XuPlanner (Fases 1, 2 y 3)

Este documento describe la arquitectura implementada hasta la **Fase 3**, abarcando seguridad de credenciales, dominio de movilidad, persistencia asíncrona, guardrails de privacidad/IA y bóveda documental RAG híbrida.

---

## 1. Arquitectura Limpia / Hexagonal

```mermaid
flowchart TD
    Client["Cliente HTTP / Futuro Frontend"] -->|"REST v1 + Header opcional X-Gemini-Api-Key"| API["Capa API (health.py, plans.py, documents.py, deps.py)"]
    API -->|"Validación upload + Guardrails"| Guardrails["Guardrails IA (PIIRedactionSession + InjectionGuard)"]
    API -->|"Orquestación RAG"| RAG["Capa RAG (DocumentIngestionService + HybridRagRetriever)"]
    RAG -->|"Depende de Protocols"| Ports["Puertos de Dominio (LLMClient, Repositories, VectorStore, Weather, Route)"]
    DBAdapter["SQLAlchemy Async (SQLite / PostgreSQL)"] -.->|"Implementa"| Ports
    HybridStore["SqliteHybridVectorStore (Coseno + Okapi BM25 + RRF)"] -.->|"Implementa"| Ports
    WeatherAdapter["OpenMeteoWeatherProvider (TTL Cache)"] -.->|"Implementa"| Ports
    RouteAdapter["ResilientRouteProvider (ORS -> OSRM -> Haversine)"] -.->|"Implementa"| Ports
    GeminiAdapter["GeminiClient (google-genai: store=False)"] -.->|"Implementa"| Ports
```

---

## 2. Flujo de Seguridad en Bóveda Documental y RAG Híbrido (Fase 3)

```mermaid
sequenceDiagram
    participant U as Usuario
    participant DOC as /api/v1/documents
    participant G as InjectionGuard + PIIRedactor
    participant VS as SqliteHybridVectorStore
    participant LLM as GeminiClient (Opcional)

    U->>DOC: Subida PDF/TXT o Consulta RAG
    DOC->>DOC: Verifica tamaño <= MAX_UPLOAD_SIZE_MB, extensión y magic bytes (%PDF- / UTF-8)
    DOC->>G: Neutraliza Prompt Injection y enmascara PII ([EMAIL_1], [BOOKING_CODE_1], [ADDRESS_1])
    alt Con GEMINI_API_KEY (.env o BYOK)
        G->>LLM: Extrae metadatos (gemini-3.5-flash-lite) + Embeddings (gemini-embedding-001) sobre texto redactado
        LLM-->>VS: Indexa vectores + tokens BM25 (o lazy backfill de chunks previos)
        VS-->>LLM: Top-K Hybrid RRF envueltos en <untrusted_document>
        LLM-->>G: Respuesta citada JSON (store=False)
        G-->>U: Restaura PII en memoria + citas verificadas (filename, page_number, excerpt)
    else Sin API Key (Fallback local)
        G->>VS: Extractor heurístico local + Ranking Okapi BM25
        VS-->>U: Respuesta extractiva directa con citas (degraded=true) o "no consta en tus documentos"
    end
```

---

## 3. Decisiones de Arquitectura (ADRs)

### ADR-001: Empaquetado estándar PEP 621 (`pyproject.toml` + `hatchling`)
- **Decisión:** `pyproject.toml` oficial PEP 621 con layout `src/track_xuplanner`, compatible con `pip` y `uv`.

### ADR-002: Uso exclusivo de `google-genai` (>= 3.8.0) e Interactions API con `store=False`
- **Decisión:** `GeminiClient` sobre `client.aio.interactions.create` (`store=False`) y `client.aio.models.embed_content` (`gemini-embedding-001`).

### ADR-003: Credenciales BYOK estrictamente efímeras y defensa anti-fuga multicapa
- **Decisión:** Secretos en `SecretStr`, BYOK efímero por petición y filtrado global de logs/excepciones (`SensitiveDataFilter`).

### ADR-004: Persistencia asíncrona con SQLAlchemy 2.0 y degradación transparente en movilidad
- **Decisión:** SQLAlchemy 2.0 async + `ResilientRouteProvider` con fallback Haversine (`degraded=True` y aviso explícito de falla de conexión).

### ADR-005: Almacén Híbrido SQLite (Coseno + BM25 RRF), Redacción Reversible de PII y Fallback RAG sin API Key
- **Contexto:** Los documentos de viaje contienen PII sensible (códigos PNR, pasaportes, correos, direcciones) y pueden incluir contenido externo no confiable. Además, el sistema debe poder ejecutarse en Windows/Linux (Python 3.11–3.13) e incluso probarse localmente sin clave de Gemini.
- **Decisión:**
  1. Implementar `SqliteHybridVectorStore` en `VECTOR_STORE_DIR` combinando vectores `float32` compactos (similitud coseno) y ranking léxico Okapi BM25 fusionados con *Reciprocal Rank Fusion* (RRF).
  2. Aplicar `PIIRedactionSession` antes de cualquier llamada de extracción, embeddings o síntesis en Gemini, restaurando valores únicamente en memoria al responder al usuario (`0%` fuga de PII).
  3. Delimitar fragmentos con `<untrusted_document>` y neutralizar *prompt injections* mediante `InjectionGuard`.
  4. Soportar ingesta y consulta extractiva con citas verificadas en modo `lexical-fallback` (`degraded=True`) cuando no hay API key, con *lazy backfill* automático a `hybrid` en cuanto se provee una clave.
