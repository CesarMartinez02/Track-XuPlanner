# Arquitectura Técnica y ADRs — Track-XuPlanner (Fase 1)

Este documento describe la arquitectura base implementada en la **Fase 1 (Fundaciones de Ingeniería y Seguridad)**, los flujos de credenciales sin persistencia y las Decisiones de Arquitectura (*Architecture Decision Records* — ADRs).

---

## 1. Arquitectura Limpia / Hexagonal Simplificada

El sistema separa estrictamente el transporte HTTP (`api`), el núcleo transversal de configuración y seguridad (`core`), los contratos del negocio (`domain`) y los adaptadores concretos de IA (`ai`) y servicios externos (`adapters`, a ampliar en Fase 2 y Fase 3).

```mermaid
flowchart TD
    Client["Cliente HTTP / Futuro Frontend"] -->|"HTTP + Header opcional X-Gemini-Api-Key"| API["Capa API (FastAPI: main.py, api/v1/*, api/deps.py)"]
    API -->|"Resolución efímera"| Security["Core Security & Config (SecretStr, BYOK en memoria)"]
    API -->|"Depende de Protocol"| Ports["Puertos de Dominio (domain/ports.py: LLMClient)"]
    GeminiAdapter["Adaptador IA (ai/gemini_client.py: google-genai)"] -.->|"Implementa"| Ports
    GeminiAdapter -->|"Interactions API (store=False) + Embeddings"| GeminiCloud["Google Gemini API"]
    API -->|"Trazas y errores"| Logger["Core Logging (JSON + SensitiveDataFilter)"]
    GeminiAdapter -->|"Métricas sanitizadas"| Logger
```

### Principios aplicados en Fase 1
- **Inversión de dependencias (`RNF-01`, `RNF-03`):** La capa `api` y los futuros casos de uso dependen del protocolo `LLMClient` (`domain/ports.py`), nunca directamente del SDK `google-genai`.
- **Privacidad por defecto (`RSEC-06`):** `GEMINI_STORE_INTERACTIONS=false` fuerza `store=False` en cada llamada a `interactions.create`.
- **Sanitización en profundidad (`RSEC-02`, `RSEC-03`):** `SecretStr` impide volcados accidentales en `repr()`, `SensitiveDataFilter` redacta logs y tracebacks antes de emitirlos, y los manejadores globales de FastAPI redactan cualquier error antes de serializar respuestas HTTP.

---

## 2. Flujo de Vida de la API Key (`.env` vs BYOK Efímero)

```mermaid
sequenceDiagram
    participant C as Cliente
    participant MW as Middleware & Exception Handlers
    participant D as api/deps.py + core/security.py
    participant G as GeminiClient (google-genai)
    participant L as SensitiveDataFilter (Logs)

    C->>MW: Request HTTP (opcional: X-Gemini-Api-Key)
    MW->>MW: Asigna X-Trace-Id + Cache-Control: no-store
    MW->>D: get_resolved_api_key()
    alt Header X-Gemini-Api-Key presente
        D->>D: Verifica allow_byok_header y formato seguro
        D-->>MW: ResolvedApiKey(SecretStr, source="byok") [solo en stack]
    else Sin header BYOK
        D->>D: Lee settings.gemini_api_key (.env)
        D-->>MW: ResolvedApiKey(SecretStr, source="env" | "none")
    end
    MW->>G: Ejecuta operación (store=False, timeout, retries)
    G->>L: Registra latencia/tokens (sin prompt ni clave)
    L->>L: Redacta patrones AIza*, headers Auth y PII
    MW-->>C: Respuesta JSON sanitizada + X-Trace-Id
```

---

## 3. Decisiones de Arquitectura (ADRs)

### ADR-001: Empaquetado estándar PEP 621 (`pyproject.toml` + `hatchling`)
- **Contexto:** Se requiere un flujo reproducible tanto localmente (Windows/Linux/macOS) como en GitHub Actions y futuros contenedores Docker multi-stage.
- **Decisión:** Usar `pyproject.toml` bajo el estándar oficial PEP 621 con layout `src/track_xuplanner`, compatible simultáneamente con `pip install -e ".[dev]"` y `uv`.
- **Consecuencias:** Cero *vendor lock-in*, menor superficie de dependencias en CI/Docker y resolución consistente de imports entre tests y ejecución real.

### ADR-002: Uso exclusivo de `google-genai` (>= 3.8.0) e Interactions API con `store=False`
- **Contexto:** El SDK legado `google-generativeai` está deprecado. Además, el sistema procesará logística personal del usuario (`RSEC-06`).
- **Decisión:** Implementar `GeminiClient` sobre `google-genai` usando `client.aio.interactions.create` (`gemini-4-hydrogen` / `gemini-3.5-flash-lite`) con `store=False` por defecto y `client.aio.models.embed_content` (`gemini-embedding-001`).
- **Consecuencias:** Al fijar `store=False`, el servidor de Gemini no retiene el estado de la conversación (`previous_interaction_id` queda deshabilitado por diseño del proveedor), por lo que las conversaciones multi-turno en fases posteriores enviarán el historial explícito y redactado en `input`.

### ADR-003: Credenciales BYOK estrictamente efímeras y defensa anti-fuga multicapa
- **Contexto:** Soportar tanto configuración local por `.env` como cabecera `X-Gemini-Api-Key` por petición (`RF-12`, `RF-13`) introduce riesgo de filtración si una excepción o log captura cabeceras o instancias del cliente.
- **Decisión:**
  1. Envolver toda clave en `pydantic.SecretStr` dentro de `ResolvedApiKey` con `__repr__` seguro.
  2. Instanciar el cliente por petición sin cachear claves BYOK en memoria global, disco ni base de datos.
  3. Filtrar todos los `LogRecord` (incluyendo `args` interpolados y `exc_info` formateados) y todas las respuestas de error HTTP mediante `redact_sensitive_text`.
- **Consecuencias:** Verificable automáticamente mediante la suite `tests/security/test_no_secret_leakage.py` en cada ejecución de CI.
