import { useEffect, useState } from "react";
import { api, Environment } from "../api/client";
import { Panel } from "../components/Common";

const SEABEDS = ["flat", "sandy", "rocky", "hilly", "uneven", "trench"];

export function EnvironmentPage({ env, onChanged }: { env: Environment | null; onChanged: () => void }) {
  const [scenarios, setScenarios] = useState<any[]>([]);
  const [nAgents, setNAgents] = useState(3);
  const [seabed, setSeabed] = useState<any>({ type: "sandy", seed: 0, amplitude: 1 });
  const [depth, setDepth] = useState(20);
  const [current, setCurrent] = useState<any>({});
  const [comms, setComms] = useState<any>({});
  const [obstacles, setObstacles] = useState<any[]>([]);
  const [msg, setMsg] = useState("");
  const [saveName, setSaveName] = useState("my_scenario");
  useEffect(() => { api.scenarios().then(setScenarios); }, []);
  useEffect(() => {
    if (!env) return;
    setSeabed({ amplitude: 1, seed: 0, ...env.terrain.config }); setDepth(env.terrain.water_depth);
    setCurrent({ profile: "uniform", ...env.current }); setComms({ mode: "range", range_m: 8, period_steps: 1, delay_steps: 0, loss_prob: 0, ...env.comms });
    setObstacles(env.obstacles.map((o) => ({ ...o })));
    setNAgents(env.n_agents);
  }, [env]);

  const apply = async () => {
    try {
      const obs = obstacles.map(({ kind, position, size, yaw, motion, visual, name }) => ({ kind, position: position.map(Number), size: size.map(Number), yaw: Number(yaw), motion, visual, name }));
      const cur = { ...current };
      ["speed", "heading_deg", "vertical", "bottom_ratio", "variation_time_constant", "variation_speed_std", "variation_heading_std", "turbulence"].forEach((k) => { if (cur[k] !== undefined && cur[k] !== "") cur[k] = Number(cur[k]); });
      if (cur.speed !== undefined && cur.speed !== "" && !cur.use_range) delete cur.speed_range;
      await api.updateEnvironment({ seabed: { ...seabed, seed: Number(seabed.seed), amplitude: Number(seabed.amplitude) }, water_depth: Number(depth),
        current: cur, comms: { ...comms, range_m: Number(comms.range_m), period_steps: Number(comms.period_steps), delay_steps: Number(comms.delay_steps), loss_prob: Number(comms.loss_prob) }, obstacles: obs });
      setMsg("Applied: the simulation was rebuilt with the new environment."); onChanged();
    } catch (e: any) { setMsg(String(e.message ?? e)); }
  };
  const field = (obj: any, set: (o: any) => void, k: string, label: string, type = "number", step = "any") => (
    <label className="block"><span className="label">{label}</span>
      <input className="input" type={type} step={step} value={obj[k] ?? ""} onChange={(e) => set({ ...obj, [k]: type === "number" ? e.target.value : e.target.value })} /></label>);

  return (
    <div className="h-full overflow-auto p-3 grid grid-cols-[320px_1fr] gap-3">
      <div className="space-y-3">
        <Panel title="Scenario">
          <div className="space-y-2">
            {scenarios.map((s) => (
              <div key={s.name} className="flex items-start justify-between gap-2 border-b border-abyss-800 pb-2">
                <div><div className="mono text-sm text-teal-200">{s.name}</div><div className="text-xs text-slate-400">{s.description}</div></div>
                <button className="btn !py-1 !text-xs" onClick={async () => { await api.loadScenario(s.name, nAgents); onChanged(); setMsg(`Loaded ${s.name}`); }}>Load</button>
              </div>))}
            <label className="flex items-center gap-2"><span className="label">AUVs on load</span>
              <input className="input !w-20" type="number" min={1} max={20} value={nAgents} onChange={(e) => setNAgents(Number(e.target.value))} /></label>
          </div>
        </Panel>
        <Panel title="Save current setup as scenario">
          <div className="flex gap-2"><input className="input" value={saveName} onChange={(e) => setSaveName(e.target.value)} />
            <button className="btn" onClick={async () => { await api.saveCurrent(saveName); setMsg(`Saved ${saveName}`); setScenarios(await api.scenarios()); }}>Save</button></div>
        </Panel>
      </div>
      <div className="space-y-3">
        <div className="grid grid-cols-3 gap-3">
          <Panel title="Seabed & water">
            <div className="space-y-2">
              <label className="block"><span className="label">Seabed type</span>
                <select className="input" value={seabed.type} onChange={(e) => setSeabed({ ...seabed, type: e.target.value })}>{SEABEDS.map((s) => <option key={s}>{s}</option>)}</select></label>
              {field(seabed, setSeabed, "amplitude", "Relief amplitude (m)")}
              {field(seabed, setSeabed, "seed", "Terrain seed", "number", "1")}
              <label className="block"><span className="label">Water depth (m)</span><input className="input" type="number" value={depth} onChange={(e) => setDepth(Number(e.target.value))} /></label>
            </div>
          </Panel>
          <Panel title="Ocean current">
            <div className="space-y-2">
              {current.speed_range && (current.speed === undefined || current.speed === "") &&
                <div className="text-xs text-amber-200/80">Per-episode random speed {current.speed_range[0]}–{current.speed_range[1]} m/s (training setting). Enter a fixed speed to override.</div>}
              {field(current, setCurrent, "speed", "Speed (m/s) — fixed")}
              {field(current, setCurrent, "heading_deg", "Heading (° from North)")}
              {field(current, setCurrent, "vertical", "Vertical component (m/s, + down)")}
              <label className="block"><span className="label">Depth profile</span>
                <select className="input" value={current.profile} onChange={(e) => setCurrent({ ...current, profile: e.target.value })}>
                  <option value="uniform">uniform</option><option value="linear">linear (weaker at seabed)</option><option value="power">1/7 power-law boundary layer</option></select></label>
              {field(current, setCurrent, "variation_time_constant", "Variation time constant (s, 0 = steady)")}
              {field(current, setCurrent, "variation_speed_std", "Speed variation σ (m/s)")}
              {field(current, setCurrent, "turbulence", "Turbulence σ (m/s)")}
              <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={!!current.random_heading} onChange={(e) => setCurrent({ ...current, random_heading: e.target.checked })} />random heading per episode (training)</label>
            </div>
          </Panel>
          <Panel title="Acoustic communication">
            <div className="space-y-2">
              <label className="block"><span className="label">Mode</span>
                <select className="input" value={comms.mode} onChange={(e) => setComms({ ...comms, mode: e.target.value })}>
                  <option value="none">none</option><option value="range">range-based</option><option value="full">full (no range limit)</option></select></label>
              {field(comms, setComms, "range_m", "Range (m)")}
              {field(comms, setComms, "period_steps", "Broadcast period (control steps)", "number", "1")}
              {field(comms, setComms, "delay_steps", "Delay (control steps)", "number", "1")}
              {field(comms, setComms, "loss_prob", "Packet loss probability")}
            </div>
          </Panel>
        </div>
        <Panel title={`Obstacles (${obstacles.length}) — NED positions, z = depth`} right={
          <div className="flex gap-1">
            {(["sphere", "box", "cylinder"] as const).map((k) => (
              <button key={k} className="btn !py-1 !text-xs" onClick={() => setObstacles([...obstacles, { kind: k, position: [4, 4, 10], size: k === "sphere" ? [1] : k === "box" ? [3, 1, 3] : [0.5, 6], yaw: 0, motion: null, visual: k === "sphere" ? "rock" : k === "box" ? "structure" : "pillar", name: `${k}${obstacles.length}` }])}>+ {k}</button>))}
          </div>}>
          <table className="data w-full">
            <thead><tr><th>name</th><th>kind</th><th>visual</th><th>position N, E, depth</th><th>size</th><th>yaw (rad)</th><th>moving</th><th></th></tr></thead>
            <tbody>
              {obstacles.map((o, i) => (
                <tr key={i}>
                  <td><input className="input !w-28" value={o.name} onChange={(e) => { const c = [...obstacles]; c[i] = { ...o, name: e.target.value }; setObstacles(c); }} /></td>
                  <td className="mono text-xs">{o.kind}</td>
                  <td><input className="input !w-24" value={o.visual} onChange={(e) => { const c = [...obstacles]; c[i] = { ...o, visual: e.target.value }; setObstacles(c); }} /></td>
                  <td><div className="flex gap-1">{[0, 1, 2].map((k) => <input key={k} className="input !w-16" type="number" step="0.1" value={o.position[k]} onChange={(e) => { const c = [...obstacles]; const p = [...o.position]; p[k] = e.target.value; c[i] = { ...o, position: p }; setObstacles(c); }} />)}</div></td>
                  <td><div className="flex gap-1">{o.size.map((v: number, k: number) => <input key={k} className="input !w-14" type="number" step="0.1" value={v} onChange={(e) => { const c = [...obstacles]; const s = [...o.size]; s[k] = e.target.value; c[i] = { ...o, size: s }; setObstacles(c); }} />)}</div></td>
                  <td><input className="input !w-16" type="number" step="0.1" value={o.yaw} onChange={(e) => { const c = [...obstacles]; c[i] = { ...o, yaw: e.target.value }; setObstacles(c); }} /></td>
                  <td className="text-xs">{o.motion ? `${o.motion.type}` : "static"}</td>
                  <td><button className="btn !py-0.5 !px-2 !text-xs" onClick={() => setObstacles(obstacles.filter((_, k) => k !== i))}>✕</button></td>
                </tr>))}
            </tbody>
          </table>
        </Panel>
        <div className="flex items-center gap-3">
          <button className="btn btn-primary" onClick={apply}>Apply to simulation</button>
          <span className="text-sm text-slate-300">{msg}</span>
        </div>
      </div>
    </div>
  );
}
