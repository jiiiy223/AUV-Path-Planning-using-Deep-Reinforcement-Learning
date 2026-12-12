import { ReactNode } from "react";
import { Frame } from "../api/client";
import { ViewOptions } from "../visualization/Scene";

export function Panel({ title, children, className = "", right }: { title?: string; children: ReactNode; className?: string; right?: ReactNode }) {
  return (
    <div className={`panel p-3 ${className}`}>
      {title && <div className="flex items-center justify-between mb-2"><div className="panel-title">{title}</div>{right}</div>}
      {children}
    </div>
  );
}

export function Stat({ label, value, unit, tone }: { label: string; value: ReactNode; unit?: string; tone?: "ok" | "warn" | "bad" }) {
  const c = tone === "bad" ? "text-red-400" : tone === "warn" ? "text-amber-300" : tone === "ok" ? "text-teal-300" : "text-slate-100";
  return (
    <div>
      <div className="label">{label}</div>
      <div className={`mono text-[15px] ${c}`}>{value}{unit && <span className="text-slate-500 text-xs ml-1">{unit}</span>}</div>
    </div>
  );
}

export function StatusPill({ status, connected }: { status?: string; connected: boolean }) {
  const map: Record<string, string> = { running: "bg-teal-400 text-slate-950", paused: "bg-amber-300 text-slate-950", stopped: "bg-slate-500 text-white", idle: "bg-slate-600 text-white" };
  return (
    <div className="flex items-center gap-2">
      <span className={`inline-block w-2 h-2 rounded-full ${connected ? "bg-teal-400 shadow-[0_0_8px_#4fd1c5]" : "bg-red-500"}`} />
      <span className="text-xs text-slate-400">{connected ? "backend connected" : "backend offline"}</span>
      {status && <span className={`px-2 py-0.5 rounded text-[11px] uppercase tracking-wider font-semibold ${map[status] ?? "bg-slate-600"}`}>{status}</span>}
    </div>
  );
}

export function fmt(x: number | undefined, d = 2) { return x === undefined || x === null || !isFinite(x) ? "—" : x.toFixed(d); }
export function deg(r: number) { return (r * 180) / Math.PI; }

export function ViewToggles({ view, setView }: { view: ViewOptions; setView: (v: ViewOptions) => void }) {
  const toggles: [keyof ViewOptions, string][] = [["trails", "Trails"], ["targets", "Targets"], ["comms", "Comms"], ["sonar", "Sonar"], ["current", "Current"], ["collision", "Collision shapes"], ["labels", "Labels"], ["effects", "Post-FX"]];
  const cams: [ViewOptions["camera"], string][] = [["orbit", "Orbit"], ["follow", "Follow selected"], ["follow_all", "Follow all"], ["top", "Top"], ["side", "Side"], ["front", "Front"]];
  return (
    <div className="flex flex-wrap gap-1.5 items-center">
      {cams.map(([k, l]) => <button key={k} className={`btn !py-1 !px-2 !text-xs ${view.camera === k ? "!bg-sonar-500 !text-slate-950" : ""}`} onClick={() => setView({ ...view, camera: k })}>{l}</button>)}
      <span className="w-px h-5 bg-abyss-600 mx-1" />
      {toggles.map(([k, l]) => (
        <label key={k} className="flex items-center gap-1 text-xs text-slate-300 cursor-pointer select-none px-1">
          <input type="checkbox" checked={view[k] as boolean} onChange={(e) => setView({ ...view, [k]: e.target.checked })} className="accent-teal-400" />{l}
        </label>))}
    </div>
  );
}

export function eventText(e: Frame["events"][number], f: Frame | null) {
  const who = f?.vehicles[e.agent]?.id ?? `#${e.agent}`;
  const other = e.type === "vehicle" ? (f?.vehicles[e.other ?? -1]?.id ?? e.other) : e.type === "obstacle" ? `obstacle ${e.other}` : "seabed";
  return `t=${e.t.toFixed(1)}s  ${who} contact with ${other}`;
}
