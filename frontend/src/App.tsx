import { useEffect, useRef, useState } from "react";
import { useEnvironment, useTelemetry, Frame } from "./api/client";
import { DEFAULT_VIEW, UnderwaterScene, ViewOptions } from "./visualization/Scene";
import { SimulationPage, SimControls } from "./pages/SimulationPage";
import { EnvironmentPage } from "./pages/EnvironmentPage";
import { AgentsPage } from "./pages/AgentsPage";
import { TelemetryPage } from "./pages/TelemetryPage";
import { ScenariosPage } from "./pages/ScenariosPage";
import { StatusPill, ViewToggles, fmt } from "./components/Common";

const APP_NAME = (import.meta as any).env?.VITE_APP_NAME ?? "AquaMARL";
const PAGES = ["Simulation", "Environment", "AUVs", "3D View", "Telemetry", "Scenarios"] as const;
type Page = (typeof PAGES)[number];

export default function App() {
  const initial = (new URLSearchParams(location.search).get("page") as Page) || "Simulation";
  const [page, setPage] = useState<Page>(PAGES.includes(initial) ? initial : "Simulation");
  const { frame, connected, history } = useTelemetry(180);
  const { env, refresh } = useEnvironment();
  const urlCam = new URLSearchParams(location.search).get("cam") as ViewOptions["camera"] | null;
  const [view, setView] = useState<ViewOptions>({ ...DEFAULT_VIEW, ...(urlCam ? { camera: urlCam } : {}),
    ...(new URLSearchParams(location.search).get("sonar") ? { sonar: true } : {}),
    ...(new URLSearchParams(location.search).get("fx") === "0" ? { effects: false } : {}) });
  const [selected, setSelected] = useState(0);
  const events = useRef<Frame["events"]>([]);
  const lastT = useRef(0);
  useEffect(() => {
    if (!frame) return;
    if (frame.t < lastT.current) events.current = [];
    lastT.current = frame.t;
    if (frame.events.length) events.current = [...events.current, ...frame.events];
    if (selected >= frame.vehicles.length) setSelected(0);
  }, [frame]);

  return (
    <div className="h-full flex flex-col">
      <header className="flex items-center justify-between px-4 py-2 border-b border-abyss-700 bg-abyss-900/90">
        <div className="flex items-center gap-6">
          <div className="flex items-baseline gap-2">
            <span className="text-lg font-bold tracking-wide text-teal-300">{APP_NAME}</span>
            <span className="text-xs text-slate-400 hidden xl:inline">Multi-Agent Underwater Robotics Simulation Platform</span>
          </div>
          <nav className="flex gap-1">
            {PAGES.map((p) => (
              <button key={p} onClick={() => setPage(p)} className={`px-3 py-1.5 rounded text-sm ${page === p ? "bg-abyss-700 text-teal-200" : "text-slate-300 hover:bg-abyss-800"}`}>{p}</button>))}
          </nav>
        </div>
        <div className="flex items-center gap-4">
          <span className="mono text-sm text-slate-300">t = {fmt(frame?.t, 1)} s</span>
          <StatusPill status={frame?.status} connected={connected} />
        </div>
      </header>
      <main className="flex-1 min-h-0">
        {page === "Simulation" && <SimulationPage env={env} frame={frame} history={history} view={view} setView={setView} selected={selected} setSelected={setSelected} events={events.current} />}
        {page === "Environment" && <EnvironmentPage env={env} onChanged={refresh} />}
        {page === "AUVs" && <AgentsPage frame={frame} selected={selected} setSelected={setSelected} />}
        {page === "3D View" && (
          <div className="relative h-full">
            <UnderwaterScene env={env} frame={frame} history={history} view={view} selected={selected} onSelect={setSelected} />
            <div className="absolute top-2 left-2 right-2 flex flex-wrap justify-between gap-2">
              <div className="panel px-2 py-1.5"><SimControls frame={frame} /></div>
              <div className="panel px-2 py-1.5"><ViewToggles view={view} setView={setView} /></div>
            </div>
          </div>)}
        {page === "Telemetry" && <TelemetryPage history={history} frame={frame} selected={selected} events={events.current} />}
        {page === "Scenarios" && <ScenariosPage onChanged={refresh} />}
      </main>
    </div>
  );
}
