# Arquitectura Técnica y ADRs — Track-XuPlanner (Fases 1 a 4)

Este documento describe la arquitectura implementada hasta la **Fase 4**, abarcando seguridad de credenciales, dominio de movilidad, bóveda RAG híbrida, Prompt Registry versionado y Agente Orquestador con *Human-in-the-Loop*.

---

## 1. Arquitectura Limpia / Hexagonal Completa del Backend

```mermaid
flowchart TD
    Client["Cliente HTTP / Futuro Frontend"] -->|"REST v1 + Header opcional X-Gemini-Api-Key"| API["Capa API (health, plans, documents, assistant)"]
    API -->|"Rate Limiting + Guardrails"| Guardrails["Guardrails IA (PIIRedactionSession + InjectionGuard)"]
    API -->|"Orquestación"| Agent["MobilityAgentOrchestrator + PromptRegistry (prompts/*.yaml)"]
    Agent -->|"Allowlist Read-Only"| Tools["AgentToolExecutor (4 herramientas de solo lectura)"]
    Agent -->|"Propuestas pendientes HITL"| Proposals["Tabla plan_action_proposals (pending -> confirmed/rejected)"]
    Tools -->|"Protocols"| Ports["Puertos de Dominio (LLMClient, Repositories, VectorStore, Weather, Route)"]
    DBAdapter["SQLAlchemy Async (SQLite / PostgreSQL)"] -.->|"Implementa"| Ports
    HybridStore["SqliteHybridVectorStore (Coseno + Okapi BM25 + RRF)"] -.->|"Implementa"| Ports
    WeatherAdapter["OpenMeteoWeatherProvider (TTL Cache)"] -.->|"Implementa"| Ports
    RouteAdapter["ResilientRouteProvider (ORS -> OSRM -> Haversine)"] -.->|"Implementa"| Ports
    GeminiAdapter["GeminiClient (google-genai: store=False)"] -.->|"Implementa"| Ports
```

---

## 2. Flujo del Agente Orquestador y *Human-in-the-Loop* (Fase 4)

```mermaid
sequenceDiagram
    participant U as Usuario
    participant AST as /api/v1/assistant
    participant ORCH as MobilityAgentOrchestrator
    participant T as AgentToolExecutor (Allowlist)
    participant DB as SQLite (plans + plan_action_proposals)

    U->>AST: POST /disruptions o /query
    AST->>AST: Verifica SlidingWindowRateLimiter (429 si excede)
    AST->>ORCH: Sanea consulta (InjectionGuard) + Redacta PII (PIIRedactor)
    alt Con GEMINI_API_KEY
        ORCH->>T: Bucle stateless (store=False, max 4 iteraciones) con mobility_agent@v1
        T-->>ORCH: Agenda por alias + Clima + Rutas + Citas RAG (<untrusted_document>)
    else Sin API Key o fallo upstream
        ORCH->>T: Planificador determinista de respaldo (degraded=true)
    end
    ORCH->>DB: Guarda propuestas en plan_action_proposals (status="pending", NO muta plans)
    ORCH-->>U: 2-3 Opciones estructuradas + Citas RAG + proposal_id + Trace (RNF-04)
    U->>AST: POST /actions/{proposal_id}/confirm {"approved": true}
    AST->>DB: Aplica cambio atómico en plans y marca propuesta "confirmed"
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
- **Decisión:** `SqliteHybridVectorStore` local + `PIIRedactionSession` + `InjectionGuard` + fallback extractivo con citas verificadas.

### ADR-006: Prompt Registry YAML, *Tool Calling* Stateless de Solo Lectura y *Human-in-the-Loop* Persistido
- **Contexto:** Un agente con acceso a documentos externos no confiables (PDFs) nunca debe tener permisos para modificar o borrar la agenda del usuario por sí solo (`RF-11`, `RSEC-09`, `RSEC-10`), ni perder funcionalidad si el usuario opera sin clave de Gemini.
- **Decisión:**
  1. Externalizar y versionar todos los prompts en `prompts/<name>/<version>.yaml` con sustitución segura `{{var}}` inmune a llaves JSON literales.
  2. Exponer al modelo únicamente una *allowlist* cerrada de 4 herramientas de lectura (`get_agenda_context`, `get_weather_forecast`, `estimate_travel_route`, `query_reservation_documents`), bloqueando con `403` cualquier invocación fuera de la lista y acotando el bucle a `max_tool_iterations = 4` en modo stateless (`store=False`).
  3. Materializar cualquier cambio sugerido sobre la agenda como un registro `pending` en `plan_action_proposals`, aplicando mutaciones en `plans` única y exclusivamente a través de `POST /api/v1/assistant/actions/{proposal_id}/confirm`.
  4. Proveer un planificador determinista local de respaldo (`deterministic_planner@v1`, `degraded=True`) cuando no hay `GEMINI_API_KEY` o ante fallos del proveedor LLM.
