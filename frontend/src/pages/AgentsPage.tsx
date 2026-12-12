import { useEffect, useState } from "react";
import { api, Frame } from "../api/client";
import { Panel, fmt, deg } from "../components/Common";
import { AGENT_COLORS } from "../visualization/Overlays";

export function AgentsPage({ frame, selected, setSelected }: { frame: Frame | null; selected: number; setSelected: (i: number) => void }) {
  const [policies, setPolicies] = useState<any[]>([]);
  const [newAgent, setNewAgent] = useState({ position: "3,3,8", target: "0,0,8", yaw: "0" });
  const [manual, setManual] = useState([0, 0, 0, 0, 0]);
  const [targetEdit, setTargetEdit] = useState("");
  const [msg, setMsg] = useState("");
  useEffect(() => { api.policies().then(setPolicies); }, []);
  const v = frame?.vehicles[selected];
  useEffect(() => { if (v) setTargetEdit(v.target.map((x) => x.toFixed(2)).join(", ")); }, [v?.id, selected]);
  const parse = (s: string) => s.split(",").map((x) => Number(x.trim()));
  const run = async (f: () => Promise<any>, ok: string) => { try { await f(); setMsg(ok); } catch (e: any) { setMsg(String(e.message ?? e)); } };

  return (
    <div className="h-full overflow-auto p-3 space-y-3">
      <Panel title="AUV fleet" right={<span className="text-xs text-slate-400">{msg}</span>}>
        <table className="data w-full">
          <thead><tr><th></th><th>ID</th><th>controller</th><th>N</th><th>E</th><th>depth</th><th>yaw°</th><th>|v| m/s</th><th>altitude</th><th>target</th><th>dist</th><th>contacts</th><th></th></tr></thead>
          <tbody>
            {frame?.vehicles.map((x, i) => (
              <tr key={x.id} className={`cursor-pointer ${i === selected ? "bg-abyss-800" : "hover:bg-abyss-850"}`} onClick={() => setSelected(i)}>
                <td><span className="inline-block w-2.5 h-2.5 rounded-full" style={{ background: AGENT_COLORS[i % AGENT_COLORS.length] }} /></td>
                <td className="mono">{x.id}</td>
                <td>
                  <select className="input !w-28 !py-0.5" value={x.controller} onClick={(e) => e.stopPropagation()}
                    onChange={(e) => run(() => api.patchAgent(x.id, { controller: e.target.value }), `${x.id} → ${e.target.value}`)}>
                    {["idle", "manual", "autopilot", "policy"].map((c) => <option key={c}>{c}</option>)}
                  </select>
                </td>
                <td className="mono">{fmt(x.position[0])}</td><td className="mono">{fmt(x.position[1])}</td><td className="mono">{fmt(x.position[2])}</td>
                <td className="mono">{fmt(deg(x.euler[2]), 0)}</td><td className="mono">{fmt(Math.hypot(...x.ground_velocity))}</td>
                <td className="mono">{fmt(x.altitude)}</td><td className="mono text-xs">{x.target.map((t) => t.toFixed(1)).join(", ")}</td>
                <td className="mono">{fmt(x.distance_to_target)}</td>
                <td className={`mono ${x.collisions ? "text-red-400" : ""}`}>{x.collisions}</td>
                <td><button className="btn !py-0.5 !px-2 !text-xs" onClick={(e) => { e.stopPropagation(); run(() => api.deleteAgent(x.id), `removed ${x.id}`); }}>✕</button></td>
              </tr>))}
          </tbody>
        </table>
      </Panel>
      <div className="grid grid-cols-3 gap-3">
        <Panel title="Add AUV">
          <div className="space-y-2">
            <label className="block"><span className="label">Initial position N, E, depth (m)</span><input className="input" value={newAgent.position} onChange={(e) => setNewAgent({ ...newAgent, position: e.target.value })} /></label>
            <label className="block"><span className="label">Initial yaw (°)</span><input className="input" value={newAgent.yaw} onChange={(e) => setNewAgent({ ...newAgent, yaw: e.target.value })} /></label>
            <label className="block"><span className="label">Target N, E, depth (m)</span><input className="input" value={newAgent.target} onChange={(e) => setNewAgent({ ...newAgent, target: e.target.value })} /></label>
            <button className="btn btn-primary" onClick={() => run(() => api.addAgent({ position: parse(newAgent.position), target: parse(newAgent.target), yaw_deg: Number(newAgent.yaw) }), "AUV added (session rebuilt)")}>Spawn AUV</button>
            <div className="text-xs text-slate-500">Adding or removing an AUV rebuilds the session; every AUV keeps its own state and configuration.</div>
          </div>
        </Panel>
        <Panel title={`Selected · ${v?.id ?? "—"}`}>
          {v && (
            <div className="space-y-3">
              <label className="block"><span className="label">Target N, E, depth (m)</span>
                <div className="flex gap-2"><input className="input" value={targetEdit} onChange={(e) => setTargetEdit(e.target.value)} />
                  <button className="btn" onClick={() => run(() => api.patchAgent(v.id, { target: parse(targetEdit) }), "target updated")}>Set</button></div></label>
              <div>
                <div className="label mb-1">Manual thruster commands (applied when controller = manual)</div>
                {["0 surge/yaw port", "1 surge/yaw stbd", "2 heave bow", "3 heave stern", "4 sway"].map((name, k) => (
                  <div key={k} className="flex items-center gap-2 text-xs">
                    <span className="w-28 text-slate-400">{name}</span>
                    <input type="range" min={-1} max={1} step={0.05} value={manual[k]} className="flex-1 accent-teal-400"
                      onChange={(e) => { const m = [...manual]; m[k] = Number(e.target.value); setManual(m); api.patchAgent(v.id, { manual: m }); }} />
                    <span className="mono w-10 text-right">{manual[k].toFixed(2)}</span>
                  </div>))}
                <div className="flex gap-1 mt-2">
                  {[["Forward", [-1, -1, 0, 0, 0]], ["Reverse", [1, 1, 0, 0, 0]], ["Turn", [-0.5, 0.5, 0, 0, 0]], ["Dive", [0, 0, -0.6, -0.6, 0]], ["Stop", [0, 0, 0, 0, 0]]].map(([l, m]: any) => (
                    <button key={l} className="btn !py-1 !text-xs" onClick={() => { setManual(m); api.patchAgent(v.id, { controller: "manual", manual: m }); }}>{l}</button>))}
                </div>
              </div>
              <div className="text-xs text-slate-400">Vehicle parameters: Girona500 (UWSim) — mass 98 kg + 49 kg added mass, 5 thrusters, τ = 0.2 s, collision envelope 1.5 × 0.8 m.</div>
            </div>)}
        </Panel>
        <Panel title="Trained policies (models/)">
          <div className="space-y-1 text-xs">
            {policies.length === 0 && <div className="text-slate-500">No models yet. Train with <span className="mono">python training/train.py --algo mappo …</span></div>}
            {policies.map((p) => (
              <div key={p.file} className="flex items-center justify-between gap-2 border-b border-abyss-800 py-1">
                <div><div className="mono text-teal-200">{p.file}</div>
                  <div className="text-slate-400">{p.algo} · {p.task} · N={p.n_agents} · {p.scenario} · final success {p.final_success != null ? `${(p.final_success * 100).toFixed(0)}%` : "—"}</div></div>
                <button className="btn !py-1 !text-xs" onClick={() => run(() => api.setPolicy(p.file), `policy ${p.file} loaded`)}>Use</button>
              </div>))}
            {frame?.policy && <button className="btn !py-1 !text-xs mt-2" onClick={() => run(() => api.setPolicy(null), "policy unloaded")}>Unload policy</button>}
          </div>
        </Panel>
      </div>
    </div>
  );
}
