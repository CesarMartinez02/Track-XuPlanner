# Plan de Proyecto — Track-XuPlanner

**Repositorio:** `https://github.com/CesarMartinez02/Track-XuPlanner`  
**Stack Principal:** Python 3.11+ · FastAPI · Google Gemini (`google-genai`) · RAG · Agentes · AI Ops  
**Propósito:** Copiloto personal de movilidad, agenda y reservas (*Commute & Trip Copilot*) que sirve tanto para trayectos y planes del día a día como para escapadas de fin de semana o viajes largos, construido con estándares de ingeniería de software y AI Engineering de producción.

---

## 1. Visión y Problema que Resuelve

En el día a día (y al viajar), nuestra logística está fragmentada entre el calendario, correos/PDFs de reservas o entradas, aplicaciones de clima y apps de mapas. Cuando ocurre una disrupción (lluvia fuerte, retraso en una cita, tráfico inusual o cambio de horario), toca revisar manualmente todo y verificar políticas de cancelación o tolerancia.

**Track-XuPlanner** unifica:
1. **Tus planes y preferencias personales** (calendario local/propio + reglas como *"si llueve no quiero caminar más de 10 min"*).
2. **Tus documentos de reservas, tickets y reglas (RAG)** (PDFs/texto de entradas, restaurantes, pases de transporte, hoteles o vuelos, con citas exactas).
3. **Condiciones en tiempo real (Tools/APIs)** (clima por hora, rutas y tiempos de traslado).
4. **Orquestación agéntica + gobernanza** para proponer planes y alternativas accionables sin filtrar datos personales ni claves de API.

---

## 2. Arquitectura Propuesta

Se seguirá una **Arquitectura Limpia / Hexagonal simplificada** (separación estricta entre API, casos de uso, dominio, capa de IA y adaptadores externos) para que los componentes de IA sean reutilizables, testeables y fáciles de mantener.

```text
Track-XuPlanner/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Lint, typecheck, security scan, unit tests & evals
├── docs/
│   ├── PLAN.md                    # Este documento
│   ├── REQUIREMENTS.md            # Requisitos funcionales, no funcionales y de seguridad
│   └── ARCHITECTURE.md            # Diagramas y decisiones técnicas (ADR) [Fase 1]
├── prompts/                       # Prompt Registry versionado (YAML)
│   ├── ticket_extractor/
│   │   └── v1.yaml
│   ├── rag_qa/
│   │   └── v1.yaml
│   └── mobility_agent/
│       └── v1.yaml
├── src/
│   └── track_xuplanner/
│       ├── main.py                # Punto de entrada FastAPI
│       ├── core/
│       │   ├── config.py          # Configuración con Pydantic Settings (sin secretos hardcodeados)
│       │   ├── security.py        # Manejo seguro de API Key (env / BYOK en memoria) y headers
│       │   ├── logging.py         # Logging estructurado con filtro anti-fuga de secretos/PII
│       │   └── observability.py   # Trazas (OpenTelemetry / Langfuse) y métricas de tokens/latencia
│       ├── domain/
│       │   ├── models.py          # Modelos de dominio (Plan, Ticket, Preference, Disruption)
│       │   └── ports.py           # Interfaces/Protocolos (LLMClient, VectorStore, WeatherProvider, RouteProvider)
│       ├── ai/
│       │   ├── gemini_client.py   # Adaptador oficial `google-genai` (Interactions API + Embeddings)
│       │   ├── prompt_registry.py # Cargador y validador de prompts versionados
│       │   ├── guardrails/
│       │   │   ├── pii_redactor.py       # Detección y enmascaramiento reversible de PII
│       │   │   └── injection_guard.py    # Validación anti prompt-injection y saneamiento de entradas
│       │   ├── rag/
│       │   │   ├── ingestion.py   # Chunking y extracción estructurada de PDFs/tickets
│       │   │   └── retriever.py   # Búsqueda híbrida + citas verificables
│       │   └── agent/
│       │       ├── tools.py       # Definición tipada de herramientas (clima, rutas, agenda, RAG)
│       │       └── orchestrator.py# Orquestación multi-paso del agente con límites y timeouts
│       ├── adapters/
│       │   ├── db/                # SQLite/PostgreSQL (SQLAlchemy + migraciones)
│       │   ├── vector_store/      # Almacén vectorial local (Qdrant/Chroma/SQLite-vec)
│       │   ├── weather/           # Cliente Open-Meteo (sin API key)
│       │   └── routing/           # Cliente OpenRouteService / OSRM
│       └── api/
│           ├── deps.py            # Inyección de dependencias (incluye resolución segura de API Key)
│           └── v1/
│               ├── health.py
│               ├── plans.py       # CRUD de planes, agenda y preferencias
│               ├── documents.py   # Carga y consulta de reservas/tickets (RAG)
│               └── assistant.py   # Consultas al agente y manejo de disrupciones
├── evals/
│   ├── datasets/                  # Casos de prueba (golden dataset sintético sin PII real)
│   ├── metrics.py                 # Groundedness, tool-call accuracy, policy compliance
│   └── run_evals.py               # Runner automatizado para CI/local
├── frontend/                      # Interfaz web ligera (React + TypeScript + Vite) [Fase 6]
│   ├── src/
│   │   ├── api/                   # Cliente HTTP tipado hacia FastAPI (con header BYOK opcional)
│   │   ├── components/            # Chat agéntico, tarjetas de opciones, subida de PDFs, modal API Key
│   │   └── pages/                 # Agenda/Planes, Bóveda de Reservas, Copiloto de Movilidad
│   └── package.json
├── tests/
│   ├── unit/
│   ├── integration/
│   └── security/                  # Tests específicos de no-fuga de PII y API keys
├── .env.example                   # Plantilla segura de variables de entorno
├── .gitignore                     # Exclusión estricta de secretos, DBs locales y archivos personales
├── .pre-commit-config.yaml        # Hooks: ruff, mypy, gitleaks/detect-secrets [Fase 1]
├── Dockerfile                     # Contenedor non-root multi-stage [Fase 6]
├── docker-compose.yml             # App + Frontend + Observabilidad opcional [Fase 6]
└── pyproject.toml                 # Dependencias, Ruff, Mypy, Pytest [Fase 1]
```

---

## 3. Stack Técnico y Modelos Gemini

| Componente | Tecnología elegida | Justificación |
| :--- | :--- | :--- |
| **Lenguaje y API** | Python 3.11+ · FastAPI · Pydantic v2 | Tipado estricto, validación automática de contratos, alto rendimiento async y OpenAPI nativo. |
| **SDK LLM** | `google-genai` (>= 3.8.0) | SDK oficial actual de Google (nunca el legado `google-generativeai`). Uso de Interactions API (`client.interactions.create`). |
| **Modelos Gemini** | `gemini-4-hydrogen` (agente/razonamiento) · `gemini-3.5-flash-lite` (extracción ligera) · `gemini-embedding-001` (RAG) | Balance óptimo de velocidad, costo y capacidad agéntica; configurable por entorno para swap sin tocar lógica. |
| **Privacidad en llamadas** | `store=False` por defecto + capa PII Redactor | Evita retención innecesaria de conversaciones en el proveedor y enmascara datos sensibles antes de salir del servidor. |
| **Base de datos** | SQLite (desarrollo local) / PostgreSQL (producción) | Sencillo para correr localmente y listo para escalar. |
| **APIs de movilidad** | Open-Meteo (clima) + OpenRouteService / OSRM (rutas) | Datos reales y gratuitos para trayectos diarios sin costos ocultos. |
| **Observabilidad** | OpenTelemetry + logs JSON estructurados (opcional Langfuse) | Trazas por paso del agente, latencia por herramienta, consumo de tokens y auditoría. |
| **Frontend Web** | React + TypeScript + Vite (o Tailwind CSS) | Interfaz rápida, tipada y desacoplada que consume exclusivamente la API FastAPI (sin exponer claves en el bundle). |
| **Calidad y Seguridad** | Ruff · Mypy · Pytest · Bandit · Gitleaks/pre-commit | Código limpio, tipado estático, escaneo SAST y prevención de fuga de secretos antes del commit. |

---

## 4. Estrategia de Manejo Seguro de la API Key de Gemini

El proyecto soportará **dos modos seguros** (sin almacenar ni registrar nunca la clave en texto plano en el código o logs):

1. **Modo Servidor / Local (`.env` / variables de entorno):**
   - El usuario define `GEMINI_API_KEY` en su `.env` local (excluido por `.gitignore`) o en el gestor de secretos del entorno.
   - En Python se carga con `pydantic.SecretStr`, evitando que se imprima en tracebacks, logs o serializaciones.
2. **Modo BYOK (Bring Your Own Key) opcional por solicitud:**
   - El cliente puede enviar su propia clave mediante un header dedicado (p. ej. `X-Gemini-Api-Key`) sobre HTTPS.
   - La clave vive **únicamente en memoria durante el ciclo de vida de la petición**, nunca se guarda en base de datos, caché ni logs, y se redacta automáticamente en cualquier middleware de logging o error handler.

---

## 5. Plan de Implementación por Fases

### Fase 0 — Planificación y Base de Seguridad *(Completada)*
- [x] Creación de estructura inicial del proyecto (`Track-XuPlanner`).
- [x] Definición del plan (`docs/PLAN.md`) y requisitos (`docs/REQUIREMENTS.md`).
- [x] Configuración inicial de `.gitignore` y `.env.example` para prevenir fugas desde el primer commit.

### Fase 1 — Fundaciones de Ingeniería y Seguridad *(Completada)*
- [x] Inicialización de `pyproject.toml`, `pre-commit` (Ruff, Mypy, Bandit, detección de secretos) y GitHub Actions CI.
- [x] Módulo `core/config.py` (`SecretStr`), `core/security.py` (soporte env + BYOK en memoria) y `core/logging.py` con redacción automática de secretos y PII.
- [x] Adaptador `ai/gemini_client.py` usando `google-genai` con `store=False`, timeouts, retries con *exponential backoff* y pruebas unitarias con mocks.
- [x] Esqueleto FastAPI (`main.py`, `api/deps.py`, `api/v1/health.py`) y documentación de arquitectura (`docs/ARCHITECTURE.md`).

### Fase 2 — Dominio de Movilidad, Agenda y Herramientas Reales *(Completada)*
- [x] Modelos y endpoints CRUD para planes del día, ubicaciones guardadas (alias como `"Casa"`, `"Oficina"` sin exponer dirección al LLM) y preferencias de movilidad.
- [x] Conectores reales a Open-Meteo (clima) y OpenRouteService/OSRM (rutas/tiempos con modo degradado aproximado y aviso explícito ante fallas de conexión).
- [x] Tests unitarios, de integración y de seguridad con respuestas cacheadas/mockeadas.

### Fase 3 — Bóveda de Tickets/Reservas (RAG) y Guardrails *(Completada)*
- [x] Ingesta segura de PDFs/texto (límite de tamaño, validación de extensión y *magic bytes*, anti-*path traversal*, bloqueo de scripts PDF) con extracción estructurada de fecha, ubicación y política de cancelación (`gemini-3.5-flash-lite` + fallback heurístico local sin API key).
- [x] Pipeline RAG sobre almacén híbrido SQLite (`gemini-embedding-001` coseno + BM25 con *Reciprocal Rank Fusion*, *lazy backfill* y fallback extractivo local con citas obligatorias al fragmento fuente).
- [x] Implementación de `pii_redactor.py` (enmascaramiento reversible de direcciones, teléfonos, correos, documentos de identidad y códigos de reserva) e `injection_guard.py`.

### Fase 4 — Agente Orquestador y Prompt Registry *(Completada)*
- [x] Prompt Registry versionado en `prompts/*.yaml` (`ticket_extractor@v1`, `rag_qa@v1`, `mobility_agent@v1`) con validación estricta de esquemas y variables.
- [x] Orquestador agéntico con *tool calling* stateless (`store=False`), *allowlist* cerrada de herramientas de solo lectura, límite de iteraciones, planificador determinista de respaldo sin API key y confirmación *Human-in-the-Loop* persistida en SQLite (`plan_action_proposals`) para:
  - Planificación de salida diaria según clima y ruta (`/api/v1/assistant/query`).
  - Re-planificación ante disrupciones devolviendo 2 a 3 opciones accionables estructuradas (`/api/v1/assistant/disruptions`).
  - Confirmación o rechazo explícito de modificaciones sobre la agenda (`/api/v1/assistant/actions/{proposal_id}/confirm`) y *rate limiting* por ventana deslizante.

### Fase 5 — Evaluaciones (Evals) y Observabilidad *(Completada)*
- [x] Módulo `core/observability.py` con *spans* OpenTelemetry saneados (bloqueo de claves sensibles/PII) y `ObservabilityRegistry` expuesto en `GET /api/v1/health/metrics` (latencias `avg`/`p95`, tokens `input`/`output`/`thought`, versión de prompt y contadores por herramienta).
- [x] Suite de evaluación en `evals/` con *golden dataset* sintético de 25 escenarios (`evals/datasets/golden_cases.json`): precisión de *tool calling*, *groundedness* / abstención verificada (`"no consta en tus documentos"`), cumplimiento de preferencias + *Human-in-the-Loop* y auditoría `0%` fuga de PII mediante `SpyLLMClientWrapper`.
- [x] Runner dual `python -m evals.run_evals` (simulador determinista para CI sin requerir cuota ni secretos + flag opcional `--live` contra Gemini real) integrado como *quality gate* bloqueante en GitHub Actions CI (`$GITHUB_STEP_SUMMARY`).

### Fase 6 — Frontend Web e Integración End-to-End *(Completada)*
- [x] Desarrollo de interfaz web en `frontend/` (React 19 + TypeScript estricto + Vite + sistema CSS modular con tokens propios) conectada exclusivamente al backend FastAPI:
  - [x] **Panel de Agenda y Preferencias (`RF-14`):** gestión de planes del día, lugares frecuentes por alias (`Casa`, `Oficina`) sin enviar direcciones privadas al LLM, reglas de movilidad y visor de clima/ruta en tiempo real con alerta explícita en modo degradado.
  - [x] **Bóveda de Documentos RAG (`RF-15`):** carga validada de PDFs/texto (`<= 5 MB`), metadatos extraídos, estado de indexación (`hybrid` / `lexical-fallback`) y consultas con citas verificables.
  - [x] **Copiloto de Movilidad y Disrupciones (`RF-16`):** tarjetas comparativas de 2 a 3 opciones accionables (pros, contras, tiempos estimados, citas exactas), controles explícitos *Human-in-the-Loop* (`Confirmar cambio` / `Rechazar`) y visor de telemetría AI Ops (`/api/v1/health/metrics`).
  - [x] **Configuración Segura de API Key BYOK (`RF-17`, `RSEC-12`):** campo `type="password"` mantenido **solo en memoria JS** de la pestaña activa (verificado con tests Vitest de cero escritura en `localStorage` / `sessionStorage`), enviado vía `X-Gemini-Api-Key`.
- [x] Empaquetado full-stack con `Dockerfile` multi-stage (*non-root* `UID 10001`), `frontend/Dockerfile` (*non-root* `nginx-unprivileged` en `:3000`), `docker-compose.yml` de 2 servicios endurecidos, job de frontend en GitHub Actions CI y `README.md` raíz completo con diagramas y resultados de `evals/`.

---

## 6. Definición de "Terminado" (Definition of Done)

Ninguna fase se considera completa sin:
1. Cobertura de pruebas unitarias e integración pasando en verde (`pytest`).
2. Cero errores de estilo/tipos (`ruff`, `mypy`) y cero alertas críticas de seguridad (`bandit`, escaneo de secretos).
3. Verificación explícita de que **ninguna API key ni PII** aparece en logs, respuestas de error ni payloads enviados al LLM.
4. Documentación actualizada del módulo o endpoint creado.
