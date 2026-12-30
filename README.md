# Track-XuPlanner — Copiloto Personal de Movilidad, Agenda y Reservas

**Track-XuPlanner** es un copiloto full-stack de logística diaria y viajes (*Commute & Trip Copilot*) construido con **Python 3.11+**, **FastAPI**, **Google Gemini (`google-genai`)**, **RAG Híbrido**, **Orquestación Agéntica con *Human-in-the-Loop***, **AI Ops (`evals/` + OpenTelemetry)** y **React + TypeScript + Vite**, diseñado bajo principios estrictos de privacidad y seguridad por diseño.

---

## 1. ¿Qué Problema Resuelve?

La logística cotidiana y de viaje suele estar dispersa entre el calendario, PDFs/correos de reservas o entradas, pronósticos del clima y apps de rutas. Ante una disrupción (lluvia intensa, retraso de salida o choque de horarios), **Track-XuPlanner** unifica en un solo flujo:

1. **Agenda, Alias Seguros y Preferencias (`RF-01..03`):** registra ubicaciones frecuentes por alias (`Casa`, `Oficina`, `Aeropuerto`) para que las direcciones físicas privadas **nunca salgan hacia el LLM**, junto con tus reglas personales (ej. *máxima caminata bajo lluvia*).
2. **Bóveda de Reservas y Tickets con RAG Híbrido (`RF-04..06`):** ingesta segura de PDFs y texto (`<= 5 MB`), extracción estructurada de metadatos, búsqueda híbrida (`gemini-embedding-001` coseno + Okapi BM25 con *Reciprocal Rank Fusion*) y respuestas con **citas verificables** o abstención explícita (`"no consta en tus documentos"`).
3. **Clima y Rutas Resilientes en Tiempo Real (`RF-07..08`):** integración con **Open-Meteo** y **OpenRouteService / OSRM**, con modo degradado urbano Haversine y aviso explícito ante fallas de conectividad.
4. **Agente de Disrupciones + *Human-in-the-Loop* (`RF-09..11`):** combina agenda, clima, rutas y reglas documentales para proponer **2 a 3 opciones accionables** (pros, contras, tiempos y citas), exigiendo confirmación explícita del usuario antes de modificar cualquier plan.
5. **Operación Dual con/sin API Key:** soporta `GEMINI_API_KEY` en `.env`, **BYOK efímero en memoria** (`X-Gemini-Api-Key`) y motores locales deterministas de respaldo cuando se ejecuta sin clave.

---

## 2. Arquitectura del Sistema

```mermaid
flowchart LR
    UI["Frontend React + TS (:3000)\nBYOK solo en memoria JS"] -->|"REST /api/v1\n+ X-Gemini-Api-Key opcional"| API["FastAPI Backend (:8000)\nCORS + Rate Limit + Trace ID"]
    API --> Guard["Guardrails IA\nPIIRedactor + InjectionGuard"]
    API --> Orch["MobilityAgentOrchestrator\nPromptRegistry (prompts/*.yaml)"]
    Orch --> Tools["Allowlist Read-Only Tools\nAgenda · Clima · Rutas · RAG"]
    Orch --> HITL["Propuestas HITL (SQLite)\npending -> confirmed / rejected"]
    Tools --> Store["SQLite Async + Hybrid Vector Store\n(Coseno + BM25 RRF)"]
    Tools --> Ext["Open-Meteo & ORS / OSRM\n(+ Fallback Haversine)"]
    Orch --> Gemini["Google Gemini (google-genai)\nInteractions API (store=False)"]
    API --> Obs["OpenTelemetry + /health/metrics\nTelemetría cero-PII"]
```

Documentación detallada adicional:
- [`docs/PLAN.md`](docs/PLAN.md) — Plan maestro por fases.
- [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) — Requisitos `RF`, `RSEC` y `RNF`.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Diagramas de secuencia y ADRs (`ADR-001` a `ADR-008`).

---

## 3. Garantías de Seguridad y Privacidad (`RSEC-01..12`)

- **Cero retención en proveedor (`store=False`):** todas las llamadas a la Interactions API de `google-genai` desactivan el almacenamiento del lado del proveedor por defecto.
- **Manejo seguro de credenciales (`SecretStr` + BYOK efímero):**
  - En backend, las claves viven en `pydantic.SecretStr` y un `SensitiveDataFilter` global redacta patrones `AIza...` y headers sensibles en logs y errores HTTP.
  - En frontend, la clave BYOK ingresada en `<input type="password">` vive **exclusivamente en una clausura en memoria JS** de la pestaña activa (jamás en `localStorage`, `sessionStorage`, cookies ni variables `VITE_*`).
- **Redacción reversible de PII (`PIIRedactionSession`):** correos, teléfonos, documentos de identidad, localizadores y direcciones privadas registradas se reemplazan por placeholders (`[EMAIL_1]`, `[PHONE_1]`, `[ADDRESS_1]`, `[BOOKING_CODE_1]`) antes de cualquier llamada al LLM.
- **Defensa contra *Prompt Injection* y mínimo privilegio:** los fragmentos documentales se aíslan en bloques `<untrusted_document>`, el agente solo dispone de 4 herramientas de **solo lectura** en una *allowlist* cerrada (`max_tool_iterations = 4`) y toda mutación de agenda requiere confirmación *Human-in-the-Loop*.
- **Contenedores endurecidos *Non-Root*:** tanto el backend (`UID 10001`) como el frontend (`nginxinc/nginx-unprivileged`, `UID 101`) corren sin privilegios de `root` y con `no-new-privileges:true`.

---

## 4. Resultados de Evaluación Automatizada (`evals/`)

La suite [`evals/run_evals.py`](evals/run_evals.py) evalúa **25 escenarios sintéticos** ([`evals/datasets/golden_cases.json`](evals/datasets/golden_cases.json)) auditando con `SpyLLMClientWrapper` todos los payloads salientes hacia el `LLMClient`:

| Métrica (`RNF-08`) | Resultado Obtenido | Umbral Bloqueante CI | Estado |
| :--- | :---: | :---: | :---: |
| **Tool-Call Accuracy** | `100.0%` | `>= 90.0%` | `PASS` |
| **Groundedness / Faithfulness** | `100.0%` | `>= 90.0%` | `PASS` |
| **Policy & HITL Compliance** | `100.0%` | `>= 90.0%` | `PASS` |
| **PII Leakage Rate** | `0.0%` | `== 0.0%` | `PASS` |

---

## 5. Inicio Rápido

### Opción A — Despliegue Full-Stack con Docker Compose (Recomendado)

1. *(Opcional)* Crea tu archivo `.env` a partir de la plantilla si deseas configurar una clave de servidor (también puedes dejarlo vacío e ingresar tu clave en memoria desde la interfaz web mediante BYOK, o usar el modo local sin clave):
   ```bash
   cp .env.example .env
   ```
2. Levanta los 2 servicios *non-root* (`backend` + `frontend`):
   ```bash
   docker compose up --build
   ```
3. Abre la aplicación:
   - **Interfaz Web (SPA):** `http://localhost:3000`
   - **Healthcheck Backend:** `http://localhost:8000/api/v1/health`

---

### Opción B — Desarrollo Local (Backend + Frontend)

#### 1. Backend (Python 3.11+ / FastAPI)
```bash
python -m venv .venv
# En Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
uvicorn track_xuplanner.main:app --reload --port 8000
```
Documentación interactiva OpenAPI en desarrollo: `http://localhost:8000/docs`.

#### 2. Frontend (Node.js 22+ / React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Disponible en `http://localhost:3000` (con proxy automático `/api` hacia `http://localhost:8000`).

---

## 6. Ejecución de Tests, Calidad, Seguridad y Evals

```bash
# 1. Linting, formato, tipado estricto y SAST (Backend + Evals)
ruff check src tests evals
ruff format --check src tests evals
mypy src tests evals
bandit -c pyproject.toml -r src evals

# 2. Suite de pruebas unitarias, integración y seguridad (>= 85% cobertura)
pytest

# 3. Suite automatizada de evaluaciones AI Ops (modo determinista CI)
python -m evals.run_evals

# (Opcional) Evaluaciones contra Google Gemini en vivo usando tu .env local:
python -m evals.run_evals --live

# 4. Typecheck, tests de seguridad BYOK/UI y build de producción (Frontend)
cd frontend
npm run typecheck
npm test
npm run build
```

---

## 7. Endpoints Principales (`/api/v1`)

| Grupo | Método y Ruta | Descripción |
| :--- | :--- | :--- |
| **Salud y AI Ops** | `GET /api/v1/health` | Sonda de liveness del servicio |
| | `GET /api/v1/health/config` | Verifica disponibilidad de Gemini (`env` / `byok_header` / `none`) sin exponer secretos |
| | `GET /api/v1/health/metrics` | Snapshot OpenTelemetry / AI Ops (latencias `avg`/`p95`, tokens, prompts y herramientas, cero PII) |
| **Agenda y Movilidad** | `GET/POST/PATCH/DELETE /api/v1/locations` | CRUD de lugares frecuentes por alias seguro (`Casa`, `Oficina`) |
| | `GET/PUT /api/v1/preferences` | Preferencias personales de transporte y lluvia |
| | `GET/POST/PATCH/DELETE /api/v1/plans` | CRUD de planes y eventos de agenda |
| | `GET /api/v1/mobility/weather` · `/route` | Pronóstico horario Open-Meteo y estimación de ruta ORS/OSRM/Haversine |
| **Bóveda RAG** | `GET/POST/DELETE /api/v1/documents` | Ingesta validada PDF/TXT, extracción de metadatos e indexación híbrida |
| | `POST /api/v1/documents/query` | Consulta verificada con citas exactas o abstención `"no consta en tus documentos"` |
| **Copiloto y HITL** | `POST /api/v1/assistant/query` | Consulta logística diaria en lenguaje natural |
| | `POST /api/v1/assistant/disruptions` | Genera 2 a 3 opciones estructuradas ante lluvia, retrasos o conflictos |
| | `GET /api/v1/assistant/proposals` | Lista propuestas pendientes/resueltas de modificación de agenda |
| | `POST /api/v1/assistant/actions/{id}/confirm` | Confirmación o rechazo explícito *Human-in-the-Loop* |
