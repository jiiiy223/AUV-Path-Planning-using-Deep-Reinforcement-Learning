import { useEffect, useState } from "react";
import { api } from "../api/client";
import { Panel } from "../components/Common";

export function ScenariosPage({ onChanged }: { onChanged: () => void }) {
  const [scenarios, setScenarios] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [detail, setDetail] = useState<any>(null);
  const [msg, setMsg] = useState("");
  const refresh = () => { api.scenarios().then(setScenarios); api.experiments().then(setRuns); };
  useEffect(refresh, []);
  return (
    <div className="h-full overflow-auto p-3 grid grid-cols-2 gap-3">
      <Panel title="Scenarios" right={<span className="text-xs text-slate-400">{msg}</span>}>
        <table className="data w-full">
          <thead><tr><th>name</th><th>description</th><th></th></tr></thead>
          <tbody>
            {scenarios.map((s) => (
              <tr key={s.name}>
                <td className="mono text-teal-200">{s.name}</td><td className="text-xs text-slate-300">{s.description}</td>
                <td className="whitespace-nowrap space-x-1">
                  <button className="btn !py-0.5 !text-xs" onClick={async () => { await api.loadScenario(s.name, 3); onChanged(); setMsg(`loaded ${s.name}`); }}>Load</button>
                  <button className="btn !py-0.5 !text-xs" onClick={async () => setDetail(await api.scenario(s.name))}>View</button>
                  <button className="btn !py-0.5 !text-xs" onClick={async () => { const n = prompt("New scenario name", `${s.name}_copy`); if (n) { await api.duplicate(s.name, n); refresh(); setMsg(`duplicated as ${n}`); } }}>Duplicate</button>
                  <a className="btn !py-0.5 !text-xs inline-block" download={`${s.name}.json`} href={`data:application/json,${encodeURIComponent("")}`}
                     onClick={async (e) => { e.preventDefault(); const d = await api.scenario(s.name); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(d, null, 1)], { type: "application/json" })); a.download = `${s.name}.json`; a.click(); }}>Export</a>
                </td>
              </tr>))}
          </tbody>
        </table>
        {detail && <pre className="mt-3 text-[11px] mono bg-abyss-950 p-2 rounded max-h-80 overflow-auto">{JSON.stringify(detail, null, 1)}</pre>}
      </Panel>
      <Panel title="Experiment runs (SQLite + .npz)" right={<button className="btn !py-0.5 !text-xs" onClick={refresh}>Refresh</button>}>
        <table className="data w-full">
          <thead><tr><th>run</th><th>scenario</th><th>AUVs</th><th>status</th><th>sim time</th><th>frames</th><th>export</th></tr></thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.id}>
                <td className="mono text-xs">{r.id}</td><td className="text-xs">{r.scenario}</td><td>{r.n_agents}</td><td className="text-xs">{r.status}</td>
                <td className="mono">{r.sim_duration?.toFixed(1)} s</td><td className="mono">{r.n_frames}</td>
                <td className="space-x-1 whitespace-nowrap">{["csv", "json", "npz"].map((f) => <a key={f} className="btn !py-0.5 !px-2 !text-xs inline-block" href={`/api/experiments/${r.id}/export?fmt=${f}`}>{f}</a>)}</td>
              </tr>))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}
