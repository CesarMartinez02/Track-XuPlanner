import { useEffect, useState, type FormEvent } from "react";
import { xuplannerApi } from "../api/client";
import type {
  MobilityPreference,
  Plan,
  PlanCategory,
  PlanPriority,
  RouteEstimate,
  SavedLocation,
  TransportMode,
  WeatherForecast,
} from "../api/types";

interface AgendaPageProps {
  locations: SavedLocation[];
  plans: Plan[];
  onRefreshData: () => Promise<void>;
}

export function AgendaPage({ locations, plans, onRefreshData }: AgendaPageProps) {
  // Location form state
  const [alias, setAlias] = useState("");
  const [latitude, setLatitude] = useState("4.60971");
  const [longitude, setLongitude] = useState("-74.08175");
  const [addressPrivate, setAddressPrivate] = useState("");

  // Preferences state
  const [prefs, setPrefs] = useState<MobilityPreference | null>(null);
  const [prefMode, setPrefMode] = useState<TransportMode>("transit");
  const [arrivalBuffer, setArrivalBuffer] = useState(15);
  const [maxRainWalk, setMaxRainWalk] = useState(10);
  const [rainThreshold, setRainThreshold] = useState(40);
  const [avoidTolls, setAvoidTolls] = useState(false);

  // Plan creation form state
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState<PlanCategory>("meeting");
  const [originAlias, setOriginAlias] = useState("");
  const [destinationAlias, setDestinationAlias] = useState("");
  const [startAt, setStartAt] = useState("2026-12-30T09:00");
  const [endAt, setEndAt] = useState("2026-12-30T10:00");
  const [priority, setPriority] = useState<PlanPriority>("high");

  // Live weather & route probe state
  const [activeForecast, setActiveForecast] = useState<WeatherForecast | null>(null);
  const [activeRoute, setActiveRoute] = useState<RouteEstimate | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void (async () => {
      try {
        const loaded = await xuplannerApi.getPreferences();
        setPrefs(loaded);
        setPrefMode(loaded.preferred_mode);
        setArrivalBuffer(loaded.arrival_buffer_minutes);
        setMaxRainWalk(loaded.max_rain_walk_minutes);
        setRainThreshold(loaded.rain_probability_threshold);
        setAvoidTolls(loaded.avoid_tolls);
      } catch {
        // Non-blocking initial preference fetch
      }
    })();
  }, []);

  useEffect(() => {
    if (locations.length > 0 && !destinationAlias) {
      setDestinationAlias(locations[0].alias);
      if (locations.length > 1 && !originAlias) {
        setOriginAlias(locations[0].alias);
        setDestinationAlias(locations[1].alias);
      }
    }
  }, [locations, originAlias, destinationAlias]);

  async function handleCreateLocation(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      await xuplannerApi.createLocation({
        alias: alias.trim(),
        latitude: Number(latitude),
        longitude: Number(longitude),
        address_private: addressPrivate.trim() || null,
      });
      setAlias("");
      setAddressPrivate("");
      await onRefreshData();
      setStatusMessage("Ubicación guardada por alias de forma segura.");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error creando ubicación.");
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteLocation(targetAlias: string) {
    setBusy(true);
    setErrorMessage(null);
    try {
      await xuplannerApi.deleteLocation(targetAlias);
      await onRefreshData();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "No se pudo eliminar el alias.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSavePreferences(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const updated = await xuplannerApi.savePreferences({
        preferred_mode: prefMode,
        arrival_buffer_minutes: Number(arrivalBuffer),
        max_rain_walk_minutes: Number(maxRainWalk),
        rain_probability_threshold: Number(rainThreshold),
        avoid_tolls: avoidTolls,
      });
      setPrefs(updated);
      setStatusMessage("Preferencias personales de movilidad actualizadas.");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error guardando preferencias.");
    } finally {
      setBusy(false);
    }
  }

  async function handleCreatePlan(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const startIso = startAt.endsWith("Z") ? startAt : `${startAt}:00Z`;
      const endIso = endAt.endsWith("Z") ? endAt : `${endAt}:00Z`;
      await xuplannerApi.createPlan({
        title: title.trim(),
        category,
        start_at: startIso,
        end_at: endIso,
        origin_alias: originAlias || null,
        destination_alias: destinationAlias,
        priority,
      });
      setTitle("");
      await onRefreshData();
      setStatusMessage("Plan agendado correctamente.");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error creando el plan.");
    } finally {
      setBusy(false);
    }
  }

  async function handleInspectMobility(plan: Plan) {
    setBusy(true);
    setErrorMessage(null);
    try {
      const weather = await xuplannerApi.getWeather(plan.destination_alias, plan.start_at);
      setActiveForecast(weather);
      if (plan.origin_alias) {
        const route = await xuplannerApi.getRoute(
          plan.origin_alias,
          plan.destination_alias,
          plan.transport_mode ?? undefined,
        );
        setActiveRoute(route);
      } else {
        setActiveRoute(null);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Error consultando clima/ruta en tiempo real.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function handleDeletePlan(planId: string) {
    setBusy(true);
    setErrorMessage(null);
    try {
      await xuplannerApi.deletePlan(planId);
      await onRefreshData();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Error eliminando plan.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      {errorMessage && <div className="alert alert-error">{errorMessage}</div>}
      {statusMessage && <div className="alert alert-info">{statusMessage}</div>}

      <div className="grid-2">
        {/* Saved Locations by Alias (`RF-02`) */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Lugares Frecuentes por Alias (RF-02)</h2>
            <span className="badge badge-info">Dirección privada local</span>
          </div>
          <p className="muted" style={{ marginTop: 0 }}>
            El LLM solo recibe el alias (ej. <code>Casa</code>, <code>Oficina</code>); la
            dirección física nunca sale de tu servidor local.
          </p>

          <form onSubmit={handleCreateLocation}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="loc-alias">Alias seguro</label>
                <input
                  id="loc-alias"
                  required
                  placeholder="Ej. Casa, Oficina"
                  value={alias}
                  onChange={(e) => setAlias(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="loc-lat">Latitud</label>
                <input
                  id="loc-lat"
                  type="number"
                  step="any"
                  required
                  value={latitude}
                  onChange={(e) => setLatitude(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="loc-lon">Longitud</label>
                <input
                  id="loc-lon"
                  type="number"
                  step="any"
                  required
                  value={longitude}
                  onChange={(e) => setLongitude(e.target.value)}
                />
              </div>
            </div>
            <div className="field">
              <label htmlFor="loc-addr">Dirección privada opcional (nunca enviada al LLM)</label>
              <input
                id="loc-addr"
                placeholder="Ej. Calle 72 #10-34 Apto 501"
                value={addressPrivate}
                onChange={(e) => setAddressPrivate(e.target.value)}
              />
            </div>
            <button type="submit" className="btn btn-primary" disabled={busy || !alias.trim()}>
              Guardar alias
            </button>
          </form>

          <ul className="item-list" style={{ marginTop: "1rem" }}>
            {locations.map((loc) => (
              <li key={loc.id} className="item-row">
                <div>
                  <strong>{loc.alias}</strong>{" "}
                  <span className="mono muted">
                    ({loc.latitude.toFixed(4)}, {loc.longitude.toFixed(4)})
                  </span>
                  {loc.address_private && (
                    <div className="muted">Privado (local): {loc.address_private}</div>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => handleDeleteLocation(loc.alias)}
                  disabled={busy}
                >
                  Eliminar
                </button>
              </li>
            ))}
            {locations.length === 0 && (
              <li className="muted">Aún no hay lugares registrados. Crea al menos 2 alias.</li>
            )}
          </ul>
        </section>

        {/* Mobility Preferences (`RF-03`) */}
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Preferencias de Movilidad y Lluvia (RF-03)</h2>
            {prefs && <span className="badge badge-ok">Modo: {prefs.preferred_mode}</span>}
          </div>
          <form onSubmit={handleSavePreferences}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="pref-mode">Transporte preferido</label>
                <select
                  id="pref-mode"
                  value={prefMode}
                  onChange={(e) => setPrefMode(e.target.value as TransportMode)}
                >
                  <option value="transit">Transporte público (transit)</option>
                  <option value="driving">Vehículo / Taxi (driving)</option>
                  <option value="walking">Caminata (walking)</option>
                  <option value="cycling">Bicicleta (cycling)</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="pref-buffer">Margen anticipado (min)</label>
                <input
                  id="pref-buffer"
                  type="number"
                  min={0}
                  max={180}
                  value={arrivalBuffer}
                  onChange={(e) => setArrivalBuffer(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <label htmlFor="pref-rain-walk">Máx. caminata con lluvia (min)</label>
                <input
                  id="pref-rain-walk"
                  type="number"
                  min={0}
                  max={120}
                  value={maxRainWalk}
                  onChange={(e) => setMaxRainWalk(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <label htmlFor="pref-rain-prob">Umbral alerta lluvia (%)</label>
                <input
                  id="pref-rain-prob"
                  type="number"
                  min={0}
                  max={100}
                  value={rainThreshold}
                  onChange={(e) => setRainThreshold(Number(e.target.value))}
                />
              </div>
            </div>
            <div className="field">
              <label style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <input
                  type="checkbox"
                  checked={avoidTolls}
                  onChange={(e) => setAvoidTolls(e.target.checked)}
                />
                Evitar peajes cuando sea posible
              </label>
            </div>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              Guardar preferencias
            </button>
          </form>
        </section>
      </div>

      {/* Agenda Plans (`RF-01`) + Live Weather/Routing (`RF-07`, `RF-08`) */}
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Agenda de Planes y Trayectos (RF-01)</h2>
          <span className="badge badge-info">{plans.length} planes registrados</span>
        </div>

        <form onSubmit={handleCreatePlan} style={{ marginBottom: "1rem" }}>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="plan-title">Título del plan o evento</label>
              <input
                id="plan-title"
                required
                placeholder="Ej. Reunión Trimestral"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="plan-cat">Categoría</label>
              <select
                id="plan-cat"
                value={category}
                onChange={(e) => setCategory(e.target.value as PlanCategory)}
              >
                <option value="daily">Rutina diaria</option>
                <option value="meeting">Reunión / Cita</option>
                <option value="event">Evento / Reserva</option>
                <option value="getaway">Escapada / Viaje</option>
                <option value="transit">Vuelo / Tren / Bus</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="plan-orig">Origen (alias)</label>
              <select
                id="plan-orig"
                value={originAlias}
                onChange={(e) => setOriginAlias(e.target.value)}
              >
                <option value="">(Sin origen específico)</option>
                {locations.map((loc) => (
                  <option key={loc.id} value={loc.alias}>
                    {loc.alias}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="plan-dest">Destino (alias)</label>
              <select
                id="plan-dest"
                required
                value={destinationAlias}
                onChange={(e) => setDestinationAlias(e.target.value)}
              >
                <option value="">Selecciona alias...</option>
                {locations.map((loc) => (
                  <option key={loc.id} value={loc.alias}>
                    {loc.alias}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="plan-start">Inicio (UTC)</label>
              <input
                id="plan-start"
                type="datetime-local"
                required
                value={startAt}
                onChange={(e) => setStartAt(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="plan-end">Fin (UTC)</label>
              <input
                id="plan-end"
                type="datetime-local"
                required
                value={endAt}
                onChange={(e) => setEndAt(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="plan-prio">Prioridad</label>
              <select
                id="plan-prio"
                value={priority}
                onChange={(e) => setPriority(e.target.value as PlanPriority)}
              >
                <option value="low">Baja</option>
                <option value="medium">Media</option>
                <option value="high">Alta</option>
                <option value="critical">Crítica</option>
              </select>
            </div>
          </div>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={busy || !title.trim() || !destinationAlias}
          >
            Agendar plan
          </button>
        </form>

        {(activeForecast || activeRoute) && (
          <div className="citation-box" style={{ marginBottom: "1rem" }}>
            <strong>Condiciones en Tiempo Real:</strong>
            {activeRoute?.degraded && activeRoute.warning && (
              <div
                className="alert alert-warn"
                style={{ marginTop: "0.5rem" }}
                data-testid="degraded-route-banner"
              >
                {activeRoute.warning}
              </div>
            )}
            <div className="btn-row" style={{ marginTop: "0.45rem" }}>
              {activeForecast && (
                <span
                  className={
                    activeForecast.summary_point.is_rain_risk
                      ? "badge badge-warn"
                      : "badge badge-ok"
                  }
                >
                  Clima en {activeForecast.location_alias}:{" "}
                  {activeForecast.summary_point.temperature_c.toFixed(1)} °C · Lluvia{" "}
                  {activeForecast.summary_point.precipitation_probability}%
                </span>
              )}
              {activeRoute && (
                <span className={activeRoute.degraded ? "badge badge-warn" : "badge badge-info"}>
                  Ruta {activeRoute.origin_alias} → {activeRoute.destination_alias} (
                  {activeRoute.mode}): {activeRoute.duration_minutes.toFixed(1)} min ·{" "}
                  {activeRoute.distance_km.toFixed(2)} km [{activeRoute.provider}]
                </span>
              )}
            </div>
          </div>
        )}

        <ul className="item-list">
          {plans.map((plan) => (
            <li key={plan.id} className="item-row" data-testid={`plan-item-${plan.id}`}>
              <div>
                <div className="btn-row">
                  <strong>{plan.title}</strong>
                  <span className="badge badge-info">{plan.category}</span>
                  <span className="badge badge-ok">{plan.status}</span>
                  {plan.transport_mode && (
                    <span className="badge badge-warn">Modo: {plan.transport_mode}</span>
                  )}
                </div>
                <div className="muted" style={{ marginTop: "0.25rem" }}>
                  Trayecto: <strong>{plan.origin_alias ?? "—"}</strong> →{" "}
                  <strong>{plan.destination_alias}</strong> · Horario:{" "}
                  <span className="mono">{plan.start_at}</span> a{" "}
                  <span className="mono">{plan.end_at}</span>
                </div>
                {plan.notes && <div className="muted">Notas: {plan.notes}</div>}
              </div>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => handleInspectMobility(plan)}
                  disabled={busy}
                >
                  Clima y Ruta
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => handleDeletePlan(plan.id)}
                  disabled={busy}
                >
                  Eliminar
                </button>
              </div>
            </li>
          ))}
          {plans.length === 0 && (
            <li className="muted">No hay planes programados todavía.</li>
          )}
        </ul>
      </section>
    </div>
  );
}
