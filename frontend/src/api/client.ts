// Typed client for the AquaMARL backend. All simulation state comes from here; the dashboard
// never computes vehicle physics.
import { useEffect, useRef, useState } from "react";

export type Vec3 = [number, number, number];

export interface Vehicle {
  id: string; index: number; controller: string;
  position: Vec3; euler: Vec3; quaternion: [number, number, number, number];
  nu: number[]; ground_velocity: Vec3; depth: number; altitude: number;
  thrusters: number[]; thruster_output: number[];
  contact: { terrain: boolean; obstacle: number; vehicle: number }; collisions: number;
  target: Vec3; distance_to_target: number; nearest_target: number; current: Vec3; sonar: number[];
}

export interface Frame {
  t: number; status: string; speed: number; run_id: string | null; scenario: string; task: string; control_dt: number;
  vehicles: Vehicle[]; comm_links: { from: number; to: number; age_steps: number }[];
  comm_delivered_now: [number, number][]; current_surface: Vec3;
  events: { t: number; agent: number; type: string; other: number | null; position: Vec3 }[];
  obstacle_positions: Vec3[]; policy: string | null; sonar_beams_body: Vec3[];
  task_targets: { index: number; position: Vec3; nearest_auv: number; distance: number; covered: boolean }[]; hold_radius: number;
}

export interface Obstacle { kind: "sphere" | "box" | "cylinder"; position: Vec3; size: number[]; yaw: number; motion: any; visual: string; name: string; }

export interface Environment {
  name: string;
  terrain: { bounds: number[]; water_depth: number; nx: number; ny: number; xs: number[]; ys: number[]; depth: number[]; config: any };
  obstacles: Obstacle[]; current: any; comms: any; n_agents: number; scenario: any;
  vehicle_geometry: { collision_spheres_x: number[]; collision_sphere_radius: number };
}

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, {
    method, headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) throw new Error(`${method} ${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

export const api = {
  status: () => req<any>("GET", "/api/status"),
  start: () => req<any>("POST", "/api/simulation/start"),
  pause: () => req<any>("POST", "/api/simulation/pause"),
  resume: () => req<any>("POST", "/api/simulation/resume"),
  stop: () => req<any>("POST", "/api/simulation/stop"),
  reset: () => req<any>("POST", "/api/simulation/reset"),
  step: () => req<any>("POST", "/api/simulation/step"),
  speed: (speed: number) => req<any>("POST", "/api/simulation/speed", { speed }),
  scenarios: () => req<any[]>("GET", "/api/scenarios"),
  scenario: (name: string) => req<any>("GET", `/api/scenarios/${name}`),
  loadScenario: (name: string, n_agents: number) => req<any>("POST", `/api/scenarios/${name}/load`, { n_agents }),
  saveScenario: (s: any) => req<any>("POST", "/api/scenarios", s),
  saveCurrent: (name: string) => req<any>("POST", `/api/scenarios/current/save?name=${encodeURIComponent(name)}`),
  duplicate: (name: string, newName: string) => req<any>("POST", `/api/scenarios/${name}/duplicate?new_name=${encodeURIComponent(newName)}`),
  agents: () => req<any[]>("GET", "/api/agents"),
  addAgent: (a: any) => req<any[]>("POST", "/api/agents", a),
  deleteAgent: (id: string) => req<any[]>("DELETE", `/api/agents/${id}`),
  patchAgent: (id: string, p: any) => req<any>("PATCH", `/api/agents/${id}`, p),
  environment: () => req<Environment>("GET", "/api/environment"),
  updateEnvironment: (p: any) => req<Environment>("POST", "/api/environment", p),
  policies: () => req<any[]>("GET", "/api/policies"),
  setPolicy: (file: string | null) => req<any>("POST", "/api/policy", { file }),
  experiments: () => req<any[]>("GET", "/api/experiments"),
};

export function wsUrl(path: string) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}${path}`;
}

/** Live telemetry frames from /ws/telemetry (auto-reconnect) plus a rolling history for charts/trails. */
export function useTelemetry(historySeconds = 120) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [connected, setConnected] = useState(false);
  const history = useRef<Frame[]>([]);
  const [historyVersion, setHistoryVersion] = useState(0);
  useEffect(() => {
    let ws: WebSocket | null = null; let closed = false; let timer: any;
    const open = () => {
      ws = new WebSocket(wsUrl("/ws/telemetry"));
      ws.onopen = () => setConnected(true);
      ws.onclose = () => { setConnected(false); if (!closed) timer = setTimeout(open, 1000); };
      ws.onmessage = (ev) => {
        const f: Frame = JSON.parse(ev.data);
        const h = history.current;
        if (h.length && f.t < h[h.length - 1].t - 1e-9) h.length = 0;          // reset happened
        if (!h.length || f.t > h[h.length - 1].t || f.vehicles.length !== h[h.length - 1].vehicles.length) h.push(f);
        while (h.length && f.t - h[0].t > historySeconds) h.shift();
        setFrame(f); setHistoryVersion((v) => v + 1);
      };
    };
    open();
    const ping = setInterval(() => ws?.readyState === 1 && ws.send("ping"), 15000);
    return () => { closed = true; clearTimeout(timer); clearInterval(ping); ws?.close(); };
  }, [historySeconds]);
  return { frame, connected, history: history.current, historyVersion };
}

/** Re-fetch the environment whenever /ws/environment announces a change. */
export function useEnvironment() {
  const [env, setEnv] = useState<Environment | null>(null);
  const [version, setVersion] = useState(0);
  useEffect(() => { api.environment().then(setEnv).catch(() => {}); }, [version]);
  useEffect(() => {
    let ws: WebSocket | null = null; let closed = false; let timer: any;
    const open = () => {
      ws = new WebSocket(wsUrl("/ws/environment"));
      ws.onmessage = () => setVersion((v) => v + 1);
      ws.onclose = () => { if (!closed) timer = setTimeout(open, 1500); };
    };
    open();
    return () => { closed = true; clearTimeout(timer); ws?.close(); };
  }, []);
  return { env, refresh: () => setVersion((v) => v + 1) };
}
