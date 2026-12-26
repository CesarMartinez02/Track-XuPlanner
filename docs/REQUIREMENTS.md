# Requisitos del Sistema — Track-XuPlanner

Este documento define los requisitos funcionales, no funcionales, de seguridad/privacidad y de calidad de IA para **Track-XuPlanner** (`https://github.com/CesarMartinez02/Track-XuPlanner`).

---

## 1. Requisitos Funcionales (RF)

### 1.1 Gestión de Agenda, Lugares y Preferencias
- **RF-01:** El sistema debe permitir crear, consultar, actualizar y eliminar planes o eventos (cita diaria, reunión, evento, escapada, vuelo/bus) con fecha, hora, ubicación y prioridad.
- **RF-02:** El usuario debe poder registrar lugares frecuentes mediante **alias** (ej. `"Casa"`, `"Trabajo"`, `"Gimnasio"`) para evitar enviar direcciones reales en texto libre al LLM.
- **RF-03:** El sistema debe almacenar preferencias personales de movilidad (ej. medio de transporte preferido, margen de llegada anticipada, máxima caminata bajo lluvia).

### 1.2 Bóveda de Documentos y RAG (Tickets, Reservas y Reglas)
- **RF-04:** El sistema debe permitir subir documentos en formato PDF o texto plano (reservas, entradas, pases de transporte, políticas de cancelación o seguros).
- **RF-05:** Al ingerir un documento, el sistema debe extraer metadatos estructurados (fecha, lugar, tipo de reserva, ventana de cancelación) e indexar fragmentos para búsqueda semántica (RAG).
- **RF-06:** Toda respuesta basada en documentos del usuario debe incluir **citas explícitas** (documento y fragmento) y responder *"no consta en tus documentos"* cuando la información no exista.

### 1.3 Integración con Condiciones en Tiempo Real (Tools)
- **RF-07:** El sistema debe consultar el pronóstico del clima por hora para el destino y horario del plan (Open-Meteo).
- **RF-08:** El sistema debe estimar tiempos y distancias de traslado entre origen y destino según el modo de transporte (OpenRouteService / OSRM).

### 1.4 Agente de Movilidad y Gestión de Disrupciones
- **RF-09:** El usuario debe poder hacer preguntas en lenguaje natural sobre su logística del día o de un viaje (ej. *"¿a qué hora debo salir si llueve?"*).
- **RF-10:** Ante una disrupción (retraso, lluvia fuerte, choque de horarios), el agente debe combinar agenda + clima + rutas + reglas RAG para devolver **2 a 3 opciones accionables estructuradas**, explicando pros, contras y restricciones detectadas.
- **RF-11:** Cualquier modificación sobre la agenda o estado de un plan debe requerir **confirmación explícita del usuario** (*Human-in-the-Loop*).

### 1.5 Configuración Segura de API Key (Gemini)
- **RF-12:** El usuario debe poder configurar su `GEMINI_API_KEY` mediante variable de entorno (`.env` local) o enviarla opcionalmente por solicitud mediante header HTTP (`X-Gemini-Api-Key`) en modo BYOK.
- **RF-13:** El sistema debe ofrecer un endpoint/verificación segura de configuración que indique si hay una clave válida disponible **sin devolver ni exponer jamás el valor de la clave**.

### 1.6 Interfaz Web (Frontend)
- **RF-14:** El sistema debe incluir una interfaz web que permita al usuario crear, editar y visualizar sus planes del día, alias de ubicaciones y preferencias de movilidad.
- **RF-15:** La interfaz debe permitir subir documentos (PDF/texto), ver su estado de indexación y consultar los metadatos clave extraídos.
- **RF-16:** La interfaz debe ofrecer un espacio de interacción con el copiloto que muestre de forma clara y estructurada las opciones ante disrupciones, las citas a documentos y un control explícito de confirmación (*Human-in-the-Loop*) antes de aplicar cambios en la agenda.
- **RF-17:** La interfaz debe incluir un panel de configuración para ingresar o limpiar la `GEMINI_API_KEY` en modo BYOK usando un campo enmascarado (`password`) y mostrando únicamente el estado de conexión.

---

## 2. Requisitos de Seguridad y Privacidad (RSEC) — Prioridad Crítica

### 2.1 Cero Filtraciones de API Keys y Secretos
- **RSEC-01 (Sin secretos en código):** Está estrictamente prohibido hardcodear API keys, tokens o contraseñas en código fuente, tests, prompts o archivos de configuración versionados.
- **RSEC-02 (Protección en memoria y serialización):** Todas las claves cargadas en configuración deben usar `pydantic.SecretStr`. Las claves recibidas por header BYOK deben mantenerse solo en el contexto de la petición y nunca persistirse en base de datos, archivos temporales ni caché.
- **RSEC-03 (Logs y errores sanitizados):** Un filtro centralizado de logging y los manejadores globales de excepciones deben enmascarar cualquier patrón de API key (`AIza...`, headers `Authorization`, `X-Gemini-Api-Key`) antes de escribir logs o devolver respuestas HTTP de error.
- **RSEC-04 (Prevención automática en Git):** El repositorio debe incluir `.gitignore` estricto, hooks de `pre-commit` y escaneo en CI (ej. `gitleaks` / `detect-secrets`) para bloquear commits con secretos.

### 2.2 Protección de Datos Personales (PII)
- **RSEC-05 (Redacción de PII antes del LLM):** Antes de enviar texto al modelo Gemini, una capa de `pii_redactor` debe detectar y reemplazar por placeholders reversibles (ej. `[EMAIL_1]`, `[PHONE_1]`, `[ADDRESS_1]`, `[BOOKING_CODE_1]`) los datos personales identificables.
- **RSEC-06 (No retención en el proveedor):** Las llamadas a la API de Gemini deben configurarse con `store=False` por defecto para minimizar la retención de datos personales en servicios externos.
- **RSEC-07 (Aislamiento de archivos locales):** Los documentos subidos por el usuario, bases de datos locales e índices vectoriales deben almacenarse en directorios ignorados por Git (`data/`, `*.db`, `*.sqlite`).
- **RSEC-08 (Validación de uploads):** Los archivos subidos deben validarse por tamaño máximo (ej. 5 MB), extensión y *magic bytes*/MIME real, rechazando ejecutables o archivos malformados y evitando vulnerabilidades de *path traversal*.

### 2.3 Seguridad de Aplicación e IA
- **RSEC-09 (Defensa contra Prompt Injection):** El texto proveniente de documentos externos (PDFs/tickets) debe delimitarse claramente como datos no confiables en el prompt y validarse para evitar que instrucciones incrustadas en un PDF alteren el comportamiento o llamen herramientas no autorizadas.
- **RSEC-10 (Principio de mínimo privilegio en Tools):** El agente solo podrá ejecutar herramientas registradas en una *allowlist* explícita, con esquemas Pydantic estrictos y límite máximo de iteraciones por consulta.
- **RSEC-11 (Hardening API):** Configuración explícita de CORS restrictivo, *rate limiting* básico en endpoints de IA, timeouts en llamadas externas y ejecución del contenedor Docker como usuario *non-root*.
- **RSEC-12 (Seguridad en Frontend):** El frontend nunca debe llamar directamente a la API de Gemini ni contener secretos en variables públicas (`VITE_*` / bundle estático). En modo BYOK, la API key debe mantenerse únicamente en memoria de la sesión activa (nunca en `localStorage`) y enviarse exclusivamente al backend vía header sobre HTTPS/localhost.

---

## 3. Requisitos No Funcionales (RNF)

### 3.1 Código Limpio y Arquitectura
- **RNF-01:** Separación clara de capas (`api`, `domain`, `ai`, `adapters`, `core`) siguiendo principios SOLID e inyección de dependencias.
- **RNF-02:** Tipado estático estricto en todo el proyecto (`mypy`), formateo y linting automatizados (`ruff`).
- **RNF-03:** El cliente de LLM y los proveedores externos (clima, rutas, vector store) deben estar detrás de interfaces (`Protocol`), permitiendo cambiar de modelo o mockear completamente en tests.

### 3.2 Observabilidad, Confiabilidad y Costos
- **RNF-04 (Observabilidad):** Cada ejecución del agente debe registrar un `trace_id`, versión de prompt usada, herramientas invocadas, latencia total/por paso y conteo de tokens (sin incluir contenido sensible ni secretos).
- **RNF-05 (Resiliencia):** Manejo explícito de timeouts, errores 429/5xx de Gemini y APIs externas mediante reintentos con *exponential backoff* y respuestas degradadas claras si una API externa (ej. clima) no responde.
- **RNF-06 (Eficiencia):** Selección de modelos por tarea (`gemini-3.5-flash-lite` para extracción simple, `gemini-4-hydrogen` para orquestación compleja) y límites de tokens/contexto.

### 3.3 Testing y Evaluaciones de IA (AI Ops)
- **RNF-07 (Testing clásico):** Cobertura mínima objetivo del 80% en lógica de dominio, guardrails y endpoints críticos, incluyendo tests dedicados de seguridad (no-fuga de PII y API keys).
- **RNF-08 (Evaluación automatizada de IA):** Suite de evaluación (`evals/`) con al menos 20 escenarios sintéticos que mida:
  - **Tool-call accuracy:** ≥ 90% de selección correcta de herramientas.
  - **Groundedness / Faithfulness:** ≥ 90% de respuestas RAG respaldadas en el documento sin alucinar horarios ni políticas.
  - **PII Leakage Rate:** 0% de fugas de PII en prompts enviados al LLM.
- **RNF-09 (CI/CD):** Pipeline en GitHub Actions que ejecute linting, tipado, análisis estático de seguridad (`bandit`), escaneo de secretos y tests en cada push/PR.

---

## 4. Restricciones y Supuestos
- **Lenguaje y Framework:** Python 3.11+ y FastAPI.
- **Proveedor LLM:** Google Gemini mediante el SDK oficial `google-genai` (>= 3.8.0).
- **Costo de desarrollo:** Toda la infraestructura local y APIs auxiliares (Open-Meteo, OpenRouteService/OSRM, SQLite) deben poder ejecutarse en capa gratuita/local sin requerir tarjeta de crédito adicional.
- **Alcance (MVP + UI):** Backend API en FastAPI con documentación OpenAPI (`/docs`), suite automatizada de evals e interfaz web ligera (React + TypeScript + Vite) para uso interactivo completo.
