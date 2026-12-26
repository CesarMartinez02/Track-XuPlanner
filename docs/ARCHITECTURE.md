# Arquitectura Técnica y ADRs — Track-XuPlanner (Fases 1 y 2)

Este documento describe la arquitectura implementada en las **Fases 1 y 2**, cubriendo seguridad de credenciales, arquitectura hexagonal de dominio, persistencia asíncrona y conectores resilientes de movilidad.

---

## 1. Arquitectura Limpia / Hexagonal

El sistema separa estrictamente el transporte HTTP (`api`), el núcleo transversal de configuración y seguridad (`core`), los modelos y contratos del negocio (`domain`) y los adaptadores concretos de IA y servicios externos (`ai`, `adapters`).

```mermaid
flowchart TD
    Client["Cliente HTTP / Futuro Frontend"] -->|"REST v1 + Header opcional X-Gemini-Api-Key"| API["Capa API (FastAPI: health.py, plans.py, deps.py)"]
    API -->|"Resolución efímera"| Security["Core Security & Config (SecretStr, BYOK)"]
    API -->|"Inversión de dependencias"| Ports["Puertos de Dominio (LLMClient, Repositories, WeatherProvider, RouteProvider)"]
    DBAdapter["Adaptador DB (SQLAlchemy Async: SQLite / PostgreSQL)"] -.->|"Implementa"| Ports
    WeatherAdapter["Adaptador Clima (Open-Meteo + TTL Cache)"] -.->|"Implementa"| Ports
    RouteAdapter["Adaptador Rutas (ORS -> OSRM -> Fallback Haversine)"] -.->|"Implementa"| Ports
    GeminiAdapter["Adaptador IA (google-genai: store=False)"] -.->|"Implementa"| Ports
    API -->|"Trazas JSON sanitizadas"| Logger["Core Logging (SensitiveDataFilter)"]
```

---

## 2. Flujo de Privacidad de Ubicaciones y Degradación de Rutas (Fase 2)

1. **Privacidad de ubicaciones por alias (`RF-02`):**
   - El usuario registra lugares frecuentes (`"Casa"`, `"Oficina"`) en `saved_locations`.
   - `address_private` y las coordenadas exactas permanecen en la base de datos local (`./data/track_xuplanner.db`, excluida de Git).
   - `SavedLocation.to_llm_safe_view()` y `Plan.to_llm_safe_view()` proyectan únicamente alias y horarios sin direcciones físicas ni coordenadas, y `/api/v1/mobility/*` resuelve coordenadas internamente a partir del alias.
2. **Estrategia resiliente de rutas (`RF-08`, `RNF-05`):**
   - Si `OPENROUTESERVICE_API_KEY` está configurada, actúa como proveedor primario con `OsrmRouteProvider` como respaldo secundario.
   - Si no hay clave de OpenRouteService, `OsrmRouteProvider` opera por defecto sin requerir registro externo.
   - Si falla la conexión con los proveedores externos tras los reintentos, `ResilientRouteProvider` calcula una estimación urbana basada en distancia Haversine marcando `degraded: true` e incluyendo un aviso explícito de que la información no está actualizada por falla de conexión y que la ruta es aproximada.

---

## 3. Decisiones de Arquitectura (ADRs)

### ADR-001: Empaquetado estándar PEP 621 (`pyproject.toml` + `hatchling`)
- **Decisión:** Usar `pyproject.toml` oficial PEP 621 con layout `src/track_xuplanner`, compatible con `pip` y `uv`.

### ADR-002: Uso exclusivo de `google-genai` (>= 3.8.0) e Interactions API con `store=False`
- **Decisión:** Implementar `GeminiClient` sobre `client.aio.interactions.create` con `store=False` por defecto y `client.aio.models.embed_content` (`gemini-embedding-001`).

### ADR-003: Credenciales BYOK estrictamente efímeras y defensa anti-fuga multicapa
- **Decisión:** Envolver secretos (`GEMINI_API_KEY`, `OPENROUTESERVICE_API_KEY`) en `SecretStr`, mantener BYOK solo en el stack de la petición y filtrar todos los logs y errores HTTP mediante `redact_sensitive_text`.

### ADR-004: Persistencia asíncrona con SQLAlchemy 2.0 y degradación transparente en movilidad
- **Contexto:** La agenda y preferencias requieren persistencia local ligera sin bloquear el *event loop* de FastAPI, y las APIs gratuitas de movilidad pueden experimentar caídas o límites de tasa.
- **Decisión:**
  1. Usar SQLAlchemy 2.0 `AsyncEngine`/`AsyncSession` con `aiosqlite` en desarrollo y soporte directo de `postgresql+asyncpg` en producción.
  2. Encapsular Open-Meteo (con caché TTL en memoria) y `ResilientRouteProvider` (ORS/OSRM + fallback Haversine con `degraded=True` y `warning` explícito) detrás de `Protocol`s en `domain/ports.py`.
