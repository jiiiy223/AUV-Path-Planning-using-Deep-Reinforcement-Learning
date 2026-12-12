import { useEffect, useState } from "react";
import { api, Environment, Frame } from "../api/client";
import { UnderwaterScene, ViewOptions } from "../visualization/Scene";
import { Panel, Stat, fmt, deg, ViewToggles, eventText } from "../components/Common";
import { AGENT_COLORS } from "../visualization/Overlays";

export function SimControls({ frame }: { frame: Frame | null }) {
  const [speed, setSpeed] = useState(1);
  useEffect(() => { if (frame) setSpeed(frame.speed); }, [frame?.speed]);
  const s = frame?.status;
  return (
    <div className="flex items-center gap-1.5">
      <button className="btn btn-primary" disabled={s === "running" || s === "paused"} onClick={() => api.start()}>▶ Start</button>
      <button className="btn" disabled={s !== "running"} onClick={() => api.pause()}>❚❚ Pause</button>
      <button className="btn" disabled={s !== "paused"} onClick={() => api.resume()}>▶ Resume</button>
      <button className="btn" disabled={s === "running"} onClick={() => api.step()}>Step</button>
      <button className="btn btn-danger" disabled={s !== "running" && s !== "paused"} onClick={() => api.stop()}>■ Stop</button>
      <button className="btn" onClick={() => api.reset()}>↺ Reset</button>
      <div className="flex items-center gap-1 ml-2">
        <span className="label">speed</span>
        {[0.5, 1, 2, 5, 10].map((x) => (
          <button key={x} className={`btn !px-2 !py-1 !text-xs ${Math.abs(speed - x) < 1e-6 ? "!bg-sonar-500 !text-slate-950" : ""}`} onClick={() => { setSpeed(x); api.speed(x); }}>{x}×</button>))}
      </div>
    </div>
  );
}

export function SimulationPage({ env, frame, history, view, setView, selected, setSelected, events }: {
  env: Environment | null; frame: Frame | null; history: Frame[]; view: ViewOptions; setView: (v: ViewOptions) => void;
  selected: number; setSelected: (i: number) => void; events: Frame["events"];
}) {
  const v = frame?.vehicles[selected];
  const cur = frame?.current_surface ?? [0, 0, 0];
  const curSpeed = Math.hypot(cur[0], cur[1]);
  const curHeading = (Math.atan2(cur[1], cur[0]) * 180) / Math.PI;
  return (
    <div className="h-full grid grid-cols-[260px_1fr_300px] gap-2 p-2">
      <div className="flex flex-col gap-2 overflow-auto">
        <Panel title="Simulation">
          <div className="grid grid-cols-2 gap-y-2 gap-x-3">
            <Stat label="Sim time" value={fmt(frame?.t, 1)} unit="s" />
            <Stat label="Speed" value={`${frame?.speed ?? 1}×`} />
            <Stat label="Active AUVs" value={frame?.vehicles.length ?? "—"} />
            <Stat label="Task" value={frame?.task ?? "—"} />
            <div className="col-span-2"><Stat label="Scenario" value={frame?.scenario ?? "—"} /></div>
            <div className="col-span-2"><Stat label="Run ID" value={<span className="text-xs">{frame?.run_id ?? "not recording"}</span>} /></div>
          </div>
        </Panel>
        <Panel title="Environment">
          <div className="grid grid-cols-2 gap-y-2 gap-x-3">
            <Stat label="Water depth" value={fmt(env?.terrain.water_depth, 1)} unit="m" />
            <Stat label="Seabed" value={env?.terrain.config?.type ?? "—"} />
            <Stat label="Current" value={fmt(curSpeed, 2)} unit="m/s" />
            <Stat label="Heading" value={fmt((curHeading + 360) % 360, 0)} unit="°" />
            <Stat label="Profile" value={env?.current?.profile ?? "uniform"} />
            <Stat label="Obstacles" value={env?.obstacles.length ?? "—"} />
            <Stat label="Comms" value={`${env?.comms?.mode ?? "—"} ${env?.comms?.range_m ?? ""}m`} />
            <Stat label="Packet loss" value={fmt((env?.comms?.loss_prob ?? 0) * 100, 0)} unit="%" />
          </div>
        </Panel>
        {frame?.task === "coverage" && (
          <Panel title={`Survey coverage ${frame.task_targets.filter((t) => t.covered).length}/${frame.task_targets.length}`}>
            <div className="space-y-1 text-xs mono">
              {frame.task_targets.map((t) => (
                <div key={t.index} className="flex justify-between">
                  <span>point {t.index}</span>
                  <span className="text-slate-400">{frame.vehicles[t.nearest_auv]?.id}</span>
                  <span className={t.covered ? "text-teal-300" : "text-slate-300"}>{t.distance.toFixed(2)} m {t.covered ? "✓" : ""}</span>
                </div>))}
            </div>
          </Panel>)}
        <Panel title="Controller">
          <div className="text-sm text-slate-300">{frame?.policy ? <>Policy: <span className="mono text-teal-300 text-xs">{frame.policy}</span></> : "Classical PD autopilot / manual"}</div>
        </Panel>
        <Panel title="Contact events" className="flex-1 min-h-[120px]">
          <div className="text-xs mono space-y-1 max-h-48 overflow-auto">
            {events.length === 0 && <div className="text-slate-500">no contacts</div>}
            {events.slice(-30).reverse().map((e, i) => <div key={i} className="text-red-300">{eventText(e, frame)}</div>)}
          </div>
        </Panel>
      </div>
      <div className="relative panel overflow-hidden">
        <UnderwaterScene env={env} frame={frame} history={history} view={view} selected={selected} onSelect={setSelected} />
        <div className="absolute top-2 left-2 right-2 flex flex-wrap justify-between gap-2 pointer-events-none">
          <div className="pointer-events-auto panel px-2 py-1.5"><SimControls frame={frame} /></div>
          <div className="pointer-events-auto panel px-2 py-1.5"><ViewToggles view={view} setView={setView} /></div>
        </div>
        <div className="absolute bottom-2 left-2 panel px-3 py-1.5 text-[11px] text-slate-400 mono">
          NED world · z = depth · Girona500 6-DOF @ 100 Hz · render = backend state
        </div>
      </div>
      <div className="flex flex-col gap-2 overflow-auto">
        <Panel title="AUVs">
          <div className="space-y-1">
            {frame?.vehicles.map((x, i) => (
              <button key={x.id} onClick={() => setSelected(i)} className={`w-full text-left rounded px-2 py-1.5 border ${i === selected ? "border-sonar-400 bg-abyss-800" : "border-abyss-700 hover:bg-abyss-850"}`}>
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full" style={{ background: AGENT_COLORS[i % AGENT_COLORS.length] }} /><span className="mono text-sm">{x.id}</span></span>
                  <span className="text-[11px] text-slate-400">{x.controller}</span>
                </div>
                <div className="flex justify-between text-[11px] mono text-slate-400 mt-0.5">
                  <span>d {fmt(x.depth, 1)} m</span><span>{frame?.task === "coverage" ? "→nearest pt" : "→goal"} {fmt(x.distance_to_target, 2)} m</span>
                  <span className={x.collisions ? "text-red-400" : ""}>coll {x.collisions}</span>
                </div>
              </button>))}
          </div>
        </Panel>
        {v && (
          <Panel title={`Telemetry · ${v.id}`}>
            <div className="grid grid-cols-3 gap-y-2 gap-x-2">
              <Stat label="North" value={fmt(v.position[0])} unit="m" /><Stat label="East" value={fmt(v.position[1])} unit="m" /><Stat label="Depth" value={fmt(v.position[2])} unit="m" />
              <Stat label="Roll" value={fmt(deg(v.euler[0]), 1)} unit="°" /><Stat label="Pitch" value={fmt(deg(v.euler[1]), 1)} unit="°" /><Stat label="Yaw" value={fmt(deg(v.euler[2]), 1)} unit="°" />
              <Stat label="u" value={fmt(v.nu[0])} unit="m/s" /><Stat label="v" value={fmt(v.nu[1])} unit="m/s" /><Stat label="w" value={fmt(v.nu[2])} unit="m/s" />
              <Stat label="p" value={fmt(v.nu[3])} unit="r/s" /><Stat label="q" value={fmt(v.nu[4])} unit="r/s" /><Stat label="r" value={fmt(v.nu[5])} unit="r/s" />
              <Stat label="Altitude" value={fmt(v.altitude)} unit="m" tone={v.altitude < 1 ? "warn" : undefined} />
              <Stat label="Speed (gnd)" value={fmt(Math.hypot(...v.ground_velocity))} unit="m/s" />
              <Stat label="To target" value={fmt(v.distance_to_target)} unit="m" tone={v.distance_to_target < 0.5 ? "ok" : undefined} />
            </div>
            <div className="mt-3">
              <div className="label mb-1">Thruster outputs (0/1 surge·yaw, 2/3 heave, 4 sway)</div>
              {v.thruster_output.map((t, k) => (
                <div key={k} className="flex items-center gap-2 text-[11px] mono">
                  <span className="w-4 text-slate-500">{k}</span>
                  <div className="flex-1 h-2 bg-abyss-950 rounded relative overflow-hidden">
                    <div className="absolute top-0 bottom-0 bg-sonar-400/80" style={{ left: t >= 0 ? "50%" : `${50 + t * 50}%`, width: `${Math.abs(t) * 50}%` }} />
                    <div className="absolute top-0 bottom-0 left-1/2 w-px bg-slate-500" />
                  </div>
                  <span className="w-10 text-right">{fmt(t)}</span>
                </div>))}
            </div>
            <div className="mt-3">
              <div className="label mb-1">Sonar ranges (m): −90° … +90°, up</div>
              <div className="grid grid-cols-8 gap-1 text-[11px] mono">
                {v.sonar.map((r, k) => <div key={k} className={`text-center rounded py-0.5 ${r < 2 ? "bg-red-500/30 text-red-200" : r < 9.99 ? "bg-amber-500/20 text-amber-200" : "bg-abyss-950 text-slate-500"}`}>{r < 9.99 ? r.toFixed(1) : "—"}</div>)}
              </div>
            </div>
          </Panel>)}
      </div>
    </div>
  );
}
