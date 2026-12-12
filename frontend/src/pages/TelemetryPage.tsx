import { useMemo, useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, Legend } from "recharts";
import { Frame } from "../api/client";
import { Panel, deg, eventText } from "../components/Common";
import { AGENT_COLORS } from "../visualization/Overlays";

type Metric = { key: string; label: string; unit: string; get: (f: Frame, i: number) => number | undefined };
const METRICS: Metric[] = [
  { key: "depth", label: "Depth", unit: "m", get: (f, i) => f.vehicles[i]?.position[2] },
  { key: "dist", label: "Distance to target", unit: "m", get: (f, i) => f.vehicles[i]?.distance_to_target },
  { key: "speed", label: "Ground speed", unit: "m/s", get: (f, i) => { const v = f.vehicles[i]?.ground_velocity; return v && Math.hypot(...v); } },
  { key: "u", label: "Surge velocity u", unit: "m/s", get: (f, i) => f.vehicles[i]?.nu[0] },
  { key: "r", label: "Yaw rate r", unit: "rad/s", get: (f, i) => f.vehicles[i]?.nu[5] },
  { key: "yaw", label: "Yaw", unit: "°", get: (f, i) => f.vehicles[i] && deg(f.vehicles[i].euler[2]) },
  { key: "pitch", label: "Pitch", unit: "°", get: (f, i) => f.vehicles[i] && deg(f.vehicles[i].euler[1]) },
  { key: "roll", label: "Roll", unit: "°", get: (f, i) => f.vehicles[i] && deg(f.vehicles[i].euler[0]) },
  { key: "alt", label: "Altitude", unit: "m", get: (f, i) => f.vehicles[i]?.altitude },
  { key: "north", label: "North", unit: "m", get: (f, i) => f.vehicles[i]?.position[0] },
  { key: "east", label: "East", unit: "m", get: (f, i) => f.vehicles[i]?.position[1] },
];

function Chart({ history, metric, agents }: { history: Frame[]; metric: Metric; agents: number[] }) {
  const data = useMemo(() => history.map((f) => {
    const row: any = { t: +f.t.toFixed(2) };
    agents.forEach((i) => { const v = metric.get(f, i); if (v !== undefined) row[f.vehicles[i]?.id ?? i] = +v.toFixed(4); });
    return row;
  }), [history, history.length, history[history.length - 1]?.t, metric, agents]);
  const ids = agents.map((i) => history[history.length - 1]?.vehicles[i]?.id ?? String(i));
  return (
    <Panel title={`${metric.label} (${metric.unit})`}>
      <div className="h-44">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -10 }}>
            <CartesianGrid stroke="#12304a" strokeDasharray="3 3" />
            <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "#7f9db3" }} tickFormatter={(x) => x.toFixed(0)} />
            <YAxis tick={{ fontSize: 10, fill: "#7f9db3" }} width={58} tickFormatter={(x: number) => Math.abs(x) >= 100 ? x.toFixed(0) : +x.toPrecision(3) + ""} />
            <Tooltip contentStyle={{ background: "#05131f", border: "1px solid #12304a", fontSize: 12 }} labelFormatter={(t) => `t = ${t} s`} />
            {ids.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} />}
            {ids.map((id, k) => <Line key={id} dataKey={id} dot={false} isAnimationActive={false} strokeWidth={2} stroke={AGENT_COLORS[agents[k] % AGENT_COLORS.length]} />)}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

function ThrusterChart({ history, i }: { history: Frame[]; i: number }) {
  const data = useMemo(() => history.map((f) => ({ t: +f.t.toFixed(2), ...Object.fromEntries((f.vehicles[i]?.thrusters ?? []).map((u, k) => [`T${k}`, u])) })),
    [history, history.length, history[history.length - 1]?.t, i]);
  const cols = ["#4fd1c5", "#2bb7aa", "#f47230", "#f2a600", "#a78bfa"];
  return (
    <Panel title={`Thruster commands · ${history[history.length - 1]?.vehicles[i]?.id ?? ""}`}>
      <div className="h-44"><ResponsiveContainer>
        <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -10 }}>
          <CartesianGrid stroke="#12304a" strokeDasharray="3 3" />
          <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "#7f9db3" }} tickFormatter={(x) => x.toFixed(0)} />
          <YAxis domain={[-1, 1]} tick={{ fontSize: 10, fill: "#7f9db3" }} width={48} />
          <Tooltip contentStyle={{ background: "#05131f", border: "1px solid #12304a", fontSize: 12 }} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {cols.map((c, k) => <Line key={k} dataKey={`T${k}`} dot={false} isAnimationActive={false} strokeWidth={1.5} stroke={c} />)}
        </LineChart>
      </ResponsiveContainer></div>
    </Panel>
  );
}

export function TelemetryPage({ history, frame, selected, events }: { history: Frame[]; frame: Frame | null; selected: number; events: Frame["events"] }) {
  const [mode, setMode] = useState<"selected" | "all">("all");
  const n = frame?.vehicles.length ?? 0;
  const agents = mode === "all" ? Array.from({ length: n }, (_, i) => i) : [selected];
  return (
    <div className="h-full overflow-auto p-3 space-y-3">
      <div className="flex items-center gap-2">
        <button className={`btn ${mode === "all" ? "btn-primary" : ""}`} onClick={() => setMode("all")}>All AUVs</button>
        <button className={`btn ${mode === "selected" ? "btn-primary" : ""}`} onClick={() => setMode("selected")}>Selected: {frame?.vehicles[selected]?.id}</button>
        <span className="text-xs text-slate-400 ml-2">last {history.length ? (history[history.length - 1].t - history[0].t).toFixed(0) : 0} s of live telemetry from /ws/telemetry</span>
      </div>
      <div className="grid grid-cols-3 gap-3">
        {METRICS.map((m) => <Chart key={m.key} history={history} metric={m} agents={agents} />)}
        <ThrusterChart history={history} i={selected} />
      </div>
      <Panel title={`Collision events (${events.length})`}>
        <div className="text-xs mono space-y-0.5 max-h-48 overflow-auto">
          {events.length === 0 && <div className="text-slate-500">none</div>}
          {events.map((e, i) => <div key={i} className="text-red-300">{eventText(e, frame)} at N {e.position[0].toFixed(1)}, E {e.position[1].toFixed(1)}, depth {e.position[2].toFixed(1)}</div>)}
        </div>
      </Panel>
    </div>
  );
}
