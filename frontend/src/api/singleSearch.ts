import { useEffect, useRef, useState } from "react";
import { wsUrl } from "./client";

export type Point = [number, number];
export type Sample = [number, number, number, number]; // time, east, north, heading
type Item = { id: string; name: string };
type Catalog = { type: "catalog"; algorithms: Item[]; maps: Item[] };
export type Scene = {
  map_id: string; algorithm: string; size_m: number; cell_m: number; free_count: number;
  rectangles_m: [number, number, number, number][];
  currents: [number, number, number, number][];
  range_m: number; effective_range_m: number; time_limit_s: number;
  cycle_s: number; initial_energy_Wh: number; target_coverage: number;
};
type SearchFrame = {
  type: "frame"; scene?: Scene; track: Sample[]; reason: string | null;
  t_s: number; xy_m: Point; heading_rad: number; energy_left_Wh: number;
  ground_track_m: number; current_mps: Point; covered_count: number;
  valid_observations: number; repeat_observations: number; new_ij: Point[]; qualified_ij: Point[];
  action: number | null; mode: string | null; planning_s: number;
};
export type Run = {
  scene: Scene; frame: SearchFrame; covered: Point[];
  trail: Point[]; history: Point[]; queue: SearchFrame[];
};

export function initialRun(frame: SearchFrame, scene: Scene): Run {
  return { scene, frame, covered: frame.new_ij, trail: [frame.xy_m],
    history: [[frame.t_s, frame.covered_count]], queue: [] };
}

// Only commit measurements at a completed sample. The server's track includes the
// shorter segments at the end of a turn. Keep them when simplifying straight lines.
export function advance(run: Run): Run {
  const [frame, ...queue] = run.queue;
  if (!frame) return run;
  const trail = run.trail.slice();
  frame.track.forEach(([, x, y, heading], i, samples) => {
    if (i % 10 === 0 || i === samples.length - 1 || heading !== samples[i - 1][3]) trail.push([x, y]);
  });
  return { scene: run.scene, frame, queue, trail, covered: run.covered.concat(frame.new_ij),
    history: [...run.history, [frame.t_s, frame.covered_count]] };
}

export function position(run: Run, time: number): Sample {
  const { frame, queue } = run;
  let start: Sample = [frame.t_s, ...frame.xy_m, frame.heading_rad];
  for (const end of queue[0]?.track ?? []) {
    if (end[0] > time) {
      const f = Math.max(0, (time - start[0]) / (end[0] - start[0]));
      const turn = end[3] - start[3];
      return [Math.max(time, start[0]), start[1] + f * (end[1] - start[1]),
        start[2] + f * (end[2] - start[2]), start[3] + f * Math.atan2(Math.sin(turn), Math.cos(turn))];
    }
    start = end;
  }
  return start;
}

export function useSingleSearch(active: boolean) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [request, setRequest] = useState({ map_id: "map-00", algorithm: "GuidedRHCP" });
  const [run, setRun] = useState<Run>();
  const [playing, setPlaying] = useState(false);
  const [single, setSingle] = useState(false);
  const [speed, setSpeed] = useState(50);
  const [busy, setBusy] = useState(false);
  const [time, setTime] = useState(0);
  const [error, setError] = useState("");
  const socket = useRef<WebSocket | null>(null);
  const clock = useRef(0);

  useEffect(() => {
    if (!active) setPlaying(false);
  }, [active]);

  useEffect(() => {
    clock.current = 0;
    setRun(undefined);
    setBusy(false);
    setTime(0);
    setPlaying(false);
    setSingle(false);
    setError("");
    const ws = new WebSocket(wsUrl("/ws/single-search"));
    socket.current = ws;
    const fail = (message: string) => {
      if (socket.current !== ws) return;
      setError(message);
      setPlaying(false);
      setSingle(false);
      setBusy(false);
      socket.current = null;
      ws.close();
    };
    ws.onmessage = (event) => {
      if (socket.current !== ws) return;
      const data: Catalog | SearchFrame | {type: "error"; message: string} = JSON.parse(event.data);
      if (data.type === "error") return fail(data.message);
      if (data.type === "catalog") {
        setCatalog(data);
        const map_id = data.maps.find(m => m.id === request.map_id)?.id ?? data.maps[0]?.id;
        const algorithm = data.algorithms.find(a => a.id === request.algorithm)?.id ?? data.algorithms[0]?.id;
        if (!map_id || !algorithm) return fail("没有可用的地图或规划算法。");
        ws.send(JSON.stringify({ type: "init", map_id, algorithm }));
      } else {
        if (data.scene) setRun(initialRun(data, data.scene));
        else setRun(prev => prev && { ...prev, queue: [...prev.queue, data] });
        setBusy(false);
      }
    };
    ws.onclose = () => fail("单艇服务连接中断。请确认 AquaMARL 后端已更新并启动，再重新连接。");
    return () => { socket.current = null; ws.close(); };
  }, [request]);

  // Each socket owns its own episode. At most one step is being computed and
  // one is being played, even when the browser stops painting a background tab.
  const next = run?.queue[0];
  const frame = run?.frame;
  useEffect(() => {
    const ws = socket.current;
    if (!active || !run || run.frame.reason || busy || error || ws?.readyState !== WebSocket.OPEN) return;
    if (!run.queue.some(item => item.reason) &&
        ((playing && run.queue.length < 2) || (single && !run.queue.length))) {
      setBusy(true);
      ws.send(JSON.stringify({ type: "step" }));
    }
  }, [active, run, playing, single, busy, error]);

  useEffect(() => {
    if (!next || !frame || !active || (!playing && !single)) return;
    const finish = () => {
      clock.current = next.t_s;
      setTime(next.t_s);
      setRun(prev => prev && advance(prev));
      setSingle(false);
      if (next.reason) setPlaying(false);
    };
    if (single || !speed || next.t_s <= frame.t_s) {
      finish();
      return;
    }
    let previous = performance.now();
    let raf: number;
    const update = (now: number) => {
      clock.current += Math.max(0, Math.min(100, now - previous)) * speed / 1000;
      previous = now;
      if (clock.current >= next.t_s) return finish();
      setTime(clock.current);
      raf = requestAnimationFrame(update);
    };
    raf = requestAnimationFrame(update);
    return () => cancelAnimationFrame(raf);
  }, [active, playing, single, speed, frame, next]);

  function reset(map_id?: string, algorithm?: string) {
    setRequest({ map_id: map_id ?? run?.scene.map_id ?? request.map_id,
      algorithm: algorithm ?? run?.scene.algorithm ?? request.algorithm });
  }

  return {
    run, time, catalog, playing, speed, setSpeed, error, reset,
    mapId: run?.scene.map_id ?? request.map_id, algorithm: run?.scene.algorithm ?? request.algorithm,
    toggle: () => setPlaying(v => !v), step: () => setSingle(true), single,
    planning: busy && !next && (playing || single),
  };
}
