import { useCallback, useEffect, useState } from "react";
import { xuplannerApi } from "./api/client";
import type { ConfigVerificationResponse, Plan, SavedLocation } from "./api/types";
import { ByokSecurityBar } from "./components/ByokSecurityBar";
import { AgendaPage } from "./pages/AgendaPage";
import { CopilotPage } from "./pages/CopilotPage";
import { VaultPage } from "./pages/VaultPage";

type ActiveTab = "copilot" | "agenda" | "vault";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("copilot");
  const [configStatus, setConfigStatus] = useState<ConfigVerificationResponse | null>(null);
  const [locations, setLocations] = useState<SavedLocation[]>([]);
  const [plans, setPlans] = useState<Plan[]>([]);

  const refreshConfig = useCallback(async () => {
    const cfg = await xuplannerApi.verifyConfig();
    setConfigStatus(cfg);
  }, []);

  const refreshCoreData = useCallback(async () => {
    try {
      const [locs, planList] = await Promise.all([
        xuplannerApi.listLocations(),
        xuplannerApi.listPlans(),
      ]);
      setLocations(locs);
      setPlans(planList);
    } catch {
      // Initial state stays empty when backend is offline during unit snapshots
    }
  }, []);

  useEffect(() => {
    void refreshConfig().catch(() => undefined);
    void refreshCoreData();
  }, [refreshConfig, refreshCoreData]);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1 className="brand-title">Track-XuPlanner</h1>
          <p className="brand-subtitle">
            Copiloto personal de movilidad, agenda y reservas con privacidad por diseño
          </p>
        </div>
        <div className="btn-row">
          <span className="badge badge-info">Human-in-the-Loop activo</span>
          <span className="badge badge-ok">RAG con citas verificadas</span>
        </div>
      </header>

      <div style={{ marginTop: "1.1rem" }}>
        <ByokSecurityBar
          configStatus={configStatus}
          onConfigRefresh={refreshConfig}
        />
      </div>

      <nav className="nav-tabs" aria-label="Secciones principales">
        <button
          type="button"
          className={activeTab === "copilot" ? "nav-tab active" : "nav-tab"}
          onClick={() => setActiveTab("copilot")}
        >
          Copiloto y Disrupciones
        </button>
        <button
          type="button"
          className={activeTab === "agenda" ? "nav-tab active" : "nav-tab"}
          onClick={() => setActiveTab("agenda")}
        >
          Agenda, Alias y Preferencias ({plans.length})
        </button>
        <button
          type="button"
          className={activeTab === "vault" ? "nav-tab active" : "nav-tab"}
          onClick={() => setActiveTab("vault")}
        >
          Bóveda de Reservas (RAG)
        </button>
      </nav>

      <main>
        {activeTab === "copilot" && (
          <CopilotPage plans={plans} onAgendaMutated={refreshCoreData} />
        )}
        {activeTab === "agenda" && (
          <AgendaPage
            locations={locations}
            plans={plans}
            onRefreshData={refreshCoreData}
          />
        )}
        {activeTab === "vault" && <VaultPage />}
      </main>
    </div>
  );
}
