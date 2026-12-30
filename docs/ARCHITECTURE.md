# Arquitectura Técnica y ADRs — Track-XuPlanner (Fases 1 a 6 — Full-Stack)

Este documento describe la arquitectura completa de **Track-XuPlanner** de extremo a extremo, abarcando el frontend React + TypeScript con BYOK solo en memoria, el backend FastAPI en Arquitectura Limpia/Hexagonal, la bóveda RAG híbrida, el Agente Orquestador con *Human-in-the-Loop*, la observabilidad OpenTelemetry cero-PII, la suite automatizada de evaluaciones (`evals/`) y el despliegue *non-root* en contenedores.

---

## 1. Arquitectura Full-Stack y Hexagonal

```mermaid
flowchart TD
    Browser["Frontend SPA (React 19 + TypeScript + Vite / Nginx unprivileged :3000)"] -->|"REST /api/v1 + X-Gemini-Api-Key efímero en memoria"| API["Backend FastAPI Non-Root :8000 (health, plans, documents, assistant)"]
    API -->|"Rate Limiting + Guardrails"| Guardrails["Guardrails IA (PIIRedactionSession + InjectionGuard)"]
    API -->|"Orquestación"| Agent["MobilityAgentOrchestrator + PromptRegistry (prompts/*.yaml)"]
    API -->|"Spans + Métricas sin PII"| Obs["ObservabilityRegistry + OpenTelemetry (/api/v1/health/metrics)"]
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

## 3. Observabilidad Saneada y *Quality Gates* de Evaluaciones (Fase 5)

```mermaid
flowchart LR
    Exec["Ingesta RAG / Consultas RAG / Agente"] -->|"Spans saneados + métricas sin PII"| Obs["ObservabilityRegistry + OpenTelemetry (core/observability.py)"]
    Obs -->|"Snapshot JSON cero secretos"| MetricsEP["GET /api/v1/health/metrics"]
    Golden["evals/datasets/golden_cases.json (25 casos)"] --> Runner["evals/run_evals.py (deterministic-ci | --live)"]
    Runner -->|"Audita payloads salientes"| Spy["SpyLLMClientWrapper (0% PII Leakage)"]
    Runner -->|"Umbrales RNF-08"| Gates["evals/metrics.py (>=90% Tools/Groundedness/Policy, 0% PII)"]
    Gates -->|"Exit code + Markdown"| CI["GitHub Actions CI ($GITHUB_STEP_SUMMARY)"]
```

---

## 4. Decisiones de Arquitectura (ADRs)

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

### ADR-007: Observabilidad OpenTelemetry Cero-PII y Runner Dual de Evaluaciones (`deterministic-ci` + `--live`)
- **Contexto:** La ingeniería de IA en producción exige visibilidad cuantitativa de tokens, latencias `avg`/`p95`, herramientas y versiones de prompt (`RNF-04`), así como *quality gates* automatizados en CI (`RNF-08`, `RNF-09`) sin depender de claves de API ni cuotas externas en GitHub Actions y sin exponer PII o secretos en la telemetría.
- **Decisión:**
  1. Implementar `core/observability.py` combinando *spans* `opentelemetry-api` (con filtrado explícito de nombres de atributos sensibles como `api_key`, `secret`, `raw_text`, `address`) y un `ObservabilityRegistry` *thread-safe* en memoria expuesto en `GET /api/v1/health/metrics`.
  2. Construir un *golden dataset* sintético de 25 escenarios (`evals/datasets/golden_cases.json`) auditado con `SpyLLMClientWrapper` para comprobar que el `100%` de los payloads enviados al borde del `LLMClient` tienen `0.0%` de fuga de PII.
  3. Soportar ejecución dual en `python -m evals.run_evals`: modo determinista por defecto (`deterministic-ci`) que ejercita todo el stack real (SQLite, `SqliteHybridVectorStore`, `PIIRedactionSession`, `InjectionGuard`, `AgentToolExecutor`, `MobilityAgentOrchestrator`) en CI con *quality gates* bloqueantes (`>= 90%` Tool-Call Accuracy, `>= 90%` Groundedness, `>= 90%` Policy/HITL Compliance, `0.0%` PII Leakage), más el flag opcional `--live` para validación local directa contra Google Gemini.
  4. Diferir el empaquetado `Dockerfile` y `docker-compose.yml` a la Fase 6 para contenedorizar backend, frontend y observabilidad en una sola iteración limpia.

### ADR-008: Frontend React + TypeScript con BYOK Estrictamente en Memoria y Despliegue Dual *Non-Root*
- **Contexto:** La interfaz web debe exponer la agenda, bóveda RAG y copiloto *Human-in-the-Loop* (`RF-14..17`) sin introducir vectores XSS/almacenamiento persistente de claves en el navegador (`RSEC-12`) ni contenedores ejecutándose como `root` (`RSEC-11`).
- **Decisión:**
  1. Construir `frontend/` con React 19, TypeScript (`strict: true`), Vite y sistema CSS modular con tokens propios (cero dependencias pesadas de estilos).
  2. Aislar la clave BYOK dentro de una clausura privada en memoria JS (`frontend/src/api/byokStore.ts`), prohibiendo el uso de `localStorage`, `sessionStorage`, cookies o variables `VITE_*` con secretos, y verificándolo automáticamente mediante tests Vitest + auditoría del bundle en CI.
  3. Desplegar el stack completo mediante 2 contenedores multi-stage sin privilegios (`docker-compose.yml`): `backend` Python 3.12-slim ejecutándose bajo `UID 10001` y `frontend` sobre `nginxinc/nginx-unprivileged:1.27-alpine` (`UID 101`) en `:3000` haciendo reverse-proxy de `/api/` hacia `http://backend:8000/api/` con cabeceras `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff` y `Cache-Control: no-store`.
