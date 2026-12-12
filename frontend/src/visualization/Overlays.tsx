// Data overlays. Each one is drawn from a specific telemetry field, never invented:
//  trails <- position history, targets <- vehicle.target, comm links <- frame.comm_links (delivered messages),
//  sonar <- vehicle.sonar ranges along frame.sonar_beams_body, current arrows <- vehicle.current.
import { useMemo } from "react";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import { Frame } from "../api/client";
import { nedToThree } from "./frames";

export const AGENT_COLORS = ["#4fd1c5", "#f47230", "#a78bfa", "#f2c94c", "#ec4899", "#60a5fa", "#34d399", "#f87171", "#c084fc", "#facc15"];

export function Trails({ history }: { history: Frame[] }) {
  const lines = useMemo(() => {
    if (!history.length) return [];
    const n = history[history.length - 1].vehicles.length;
    return Array.from({ length: n }).map((_, i) =>
      history.filter((f) => f.vehicles[i]).map((f) => nedToThree(f.vehicles[i].position)));
  }, [history, history.length, history[history.length - 1]?.t]);
  return <group>{lines.map((pts, i) => pts.length > 1 &&
    <Line key={i} points={pts} color={AGENT_COLORS[i % AGENT_COLORS.length]} lineWidth={2} transparent opacity={0.85} />)}</group>;
}

export function Targets({ frame, seabedDepthAt }: { frame: Frame; seabedDepthAt: (x: number, y: number) => number }) {
  // waypoint task: one goal per AUV (AUV colour). coverage task: survey points, coloured by the AUV currently covering them.
  const pts = frame.task === "waypoint"
    ? frame.vehicles.map((v, i) => ({ pos: v.target, colour: i, covered: v.distance_to_target < frame.hold_radius }))
    : frame.task_targets.map((t) => ({ pos: t.position, colour: t.covered ? t.nearest_auv : -1, covered: t.covered }));
  return (
    <group>
      {pts.map((t, i) => {
        const p = nedToThree(t.pos);
        const floor = nedToThree([t.pos[0], t.pos[1], seabedDepthAt(t.pos[0], t.pos[1])]);
        const col = t.colour >= 0 ? AGENT_COLORS[t.colour % AGENT_COLORS.length] : "#e2e8f0";
        return (
          <group key={i}>
            <mesh position={p}><octahedronGeometry args={[0.16, 0]} /><meshBasicMaterial color={col} toneMapped={false} /></mesh>
            <mesh position={p}><sphereGeometry args={[frame.hold_radius, 32, 16]} />
              <meshBasicMaterial color={col} transparent opacity={t.covered ? 0.2 : 0.08} depthWrite={false} wireframe={!t.covered} /></mesh>
            <Line points={[p, floor]} color={col} lineWidth={1} dashed dashSize={0.25} gapSize={0.2} transparent opacity={0.5} />
          </group>
        );
      })}
    </group>
  );
}

export function CommLinks({ frame }: { frame: Frame }) {
  return (
    <group>
      {frame.comm_links.filter((l) => l.from < l.to || !frame.comm_links.some((m) => m.from === l.to && m.to === l.from)).map((l, k) => {
        const a = frame.vehicles[l.from], b = frame.vehicles[l.to];
        if (!a || !b) return null;
        const fresh = Math.max(0, 1 - l.age_steps / 5);
        return <Line key={k} points={[nedToThree(a.position), nedToThree(b.position)]} color="#7dd3fc" lineWidth={1.5}
                     dashed dashSize={0.3} gapSize={0.15} transparent opacity={0.25 + 0.6 * fresh} />;
      })}
    </group>
  );
}

export function SonarBeams({ frame }: { frame: Frame }) {
  const R = new THREE.Matrix3();
  return (
    <group>
      {frame.vehicles.map((v, i) => {
        const q = new THREE.Quaternion(v.quaternion[1], v.quaternion[2], v.quaternion[3], v.quaternion[0]);
        const m4 = new THREE.Matrix4().makeRotationFromQuaternion(q); R.setFromMatrix4(m4);   // body->NED
        return frame.sonar_beams_body.map((b, k) => {
          const d = new THREE.Vector3(...b).applyMatrix3(R).multiplyScalar(v.sonar[k]);
          const end = [v.position[0] + d.x, v.position[1] + d.y, v.position[2] + d.z];
          const hit = v.sonar[k] < 9.99;
          return <Line key={`${i}-${k}`} points={[nedToThree(v.position), nedToThree(end)]} color={hit ? "#fbbf24" : "#38bdf8"}
                       lineWidth={1} transparent opacity={hit ? 0.65 : 0.18} />;
        });
      })}
    </group>
  );
}

export function CurrentArrows({ frame }: { frame: Frame }) {
  return (
    <group>
      {frame.vehicles.map((v, i) => {
        const c = nedToThree(v.current); const len = c.length();
        if (len < 0.01) return null;
        const dir = c.clone().normalize();
        const origin = nedToThree(v.position).add(new THREE.Vector3(0, 1.3, 0));
        return <arrowHelper key={i} args={[dir, origin, 0.4 + len * 6, 0x7dd3fc, 0.25, 0.15]} />;
      })}
    </group>
  );
}
