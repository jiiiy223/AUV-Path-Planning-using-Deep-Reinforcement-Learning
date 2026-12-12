// Girona500-style AUV model (procedural; no third-party asset). Built in Three.js "body" coordinates:
// nose = -z, starboard = +x, down = -y (see frames.ts). Pose comes from telemetry (position + quaternion);
// propeller spin and wake follow the measured thruster outputs. Overall envelope ~1.5 x 1.0 x 1.0 m.
import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import * as THREE from "three";
import { Vehicle } from "../api/client";
import { nedToThree, nedQuatToThree } from "./frames";

function hullGeometry(length: number, radius: number) {
  // torpedo profile: hemispherical-ogive nose, cylindrical body, tapered tail
  const pts: THREE.Vector2[] = [];
  const nose = radius * 1.4, tail = radius * 1.8, body = length - nose - tail;
  for (let i = 0; i <= 16; i++) { const a = (i / 16) * Math.PI / 2; pts.push(new THREE.Vector2(radius * Math.sin(a), -length / 2 + nose * (1 - Math.cos(a)))); }
  pts.push(new THREE.Vector2(radius, -length / 2 + nose + body));
  for (let i = 1; i <= 10; i++) { const f = i / 10; pts.push(new THREE.Vector2(radius * (1 - 0.72 * f * f), -length / 2 + nose + body + tail * f)); }
  pts.push(new THREE.Vector2(0.001, length / 2));
  const g = new THREE.LatheGeometry(pts, 48);
  g.rotateX(-Math.PI / 2);   // lathe axis y -> z; nose at -z
  return g;
}

function Thruster({ position, axis, index, v }: { position: [number, number, number]; axis: "x" | "y" | "z"; index: number; v: React.MutableRefObject<Vehicle> }) {
  const prop = useRef<THREE.Group>(null);
  const rot: [number, number, number] = axis === "z" ? [Math.PI / 2, 0, 0] : axis === "y" ? [0, 0, 0] : [0, 0, Math.PI / 2];
  useFrame((_, dt) => { if (prop.current) prop.current.rotation.y += (v.current.thruster_output?.[index] ?? 0) * 60 * dt; });
  return (
    <group position={position} rotation={rot}>
      <mesh castShadow><cylinderGeometry args={[0.075, 0.075, 0.11, 24, 1, true]} /><meshStandardMaterial color="#1b1d20" roughness={0.5} metalness={0.4} side={THREE.DoubleSide} /></mesh>
      <mesh><torusGeometry args={[0.076, 0.008, 8, 24]} /><meshStandardMaterial color="#2a2d31" /></mesh>
      <mesh position={[0, -0.03, 0]}><cylinderGeometry args={[0.022, 0.03, 0.09, 12]} /><meshStandardMaterial color="#3a3d42" metalness={0.6} roughness={0.35} /></mesh>
      <group ref={prop}>
        {[0, 1, 2].map((k) => (
          <mesh key={k} rotation={[0.35, (k * 2 * Math.PI) / 3, 0]} position={[0, 0.01, 0]}>
            <boxGeometry args={[0.13, 0.004, 0.03]} /><meshStandardMaterial color="#c9a227" metalness={0.7} roughness={0.3} />
          </mesh>))}
      </group>
    </group>
  );
}

export function AUV({ vehicle, selected, onSelect, showLabel }: { vehicle: Vehicle; selected: boolean; onSelect: () => void; showLabel: boolean }) {
  const g = useRef<THREE.Group>(null);
  const v = useRef(vehicle); v.current = vehicle;
  const target = useMemo(() => ({ p: new THREE.Vector3(), q: new THREE.Quaternion() }), []);
  const upper = useMemo(() => hullGeometry(1.45, 0.135), []);
  const lower = useMemo(() => hullGeometry(1.5, 0.165), []);
  const yellow = useMemo(() => new THREE.MeshPhysicalMaterial({ color: "#f2c014", roughness: 0.35, clearcoat: 0.6, clearcoatRoughness: 0.3 }), []);
  const lowerMat = useMemo(() => new THREE.MeshPhysicalMaterial({ color: "#e0a910", roughness: 0.4, clearcoat: 0.4 }), []);
  const frameMat = useMemo(() => new THREE.MeshStandardMaterial({ color: "#b8c2c8", metalness: 0.85, roughness: 0.32 }), []);
  const blackMat = useMemo(() => new THREE.MeshStandardMaterial({ color: "#16181b", roughness: 0.6 }), []);
  const contactGlow = useRef<THREE.MeshBasicMaterial>(null);
  const lightTarget = useMemo(() => { const o = new THREE.Object3D(); o.position.set(0, -1.2, -6); return o; }, []);
  useFrame((_, dt) => {
    if (!g.current) return;
    nedToThree(v.current.position, target.p); nedQuatToThree(v.current.quaternion, target.q);
    // telemetry arrives at ~20 Hz: interpolate the rendered pose between frames (no physics here)
    const a = 1 - Math.exp(-dt * 18);
    if (g.current.userData.init) { g.current.position.lerp(target.p, a); g.current.quaternion.slerp(target.q, a); }
    else { g.current.position.copy(target.p); g.current.quaternion.copy(target.q); g.current.userData.init = true; }
    const c = v.current.contact;
    if (contactGlow.current) contactGlow.current.opacity = THREE.MathUtils.lerp(contactGlow.current.opacity, (c.terrain || c.obstacle >= 0 || c.vehicle >= 0) ? 0.45 : 0, 0.2);
  });
  return (
    <group ref={g} onClick={(e) => { e.stopPropagation(); onSelect(); }}>
      {/* hulls: two upper buoyancy hulls, one lower pressure hull */}
      <mesh geometry={upper} material={yellow} position={[-0.3, 0.24, 0]} castShadow />
      <mesh geometry={upper} material={yellow} position={[0.3, 0.24, 0]} castShadow />
      <mesh geometry={lower} material={lowerMat} position={[0, -0.24, 0]} castShadow />
      {/* aluminium frame: fore/aft bulkheads + side rails */}
      {[-0.42, 0.38].map((z) => (
        <group key={z} position={[0, 0, z]}>
          <mesh material={frameMat} castShadow><boxGeometry args={[0.86, 0.06, 0.03]} /></mesh>
          <mesh material={frameMat} position={[-0.3, 0, 0]} castShadow><boxGeometry args={[0.03, 0.55, 0.03]} /></mesh>
          <mesh material={frameMat} position={[0.3, 0, 0]} castShadow><boxGeometry args={[0.03, 0.55, 0.03]} /></mesh>
          <mesh material={frameMat} position={[-0.15, -0.12, 0]} rotation={[0, 0, 0.9]} castShadow><boxGeometry args={[0.03, 0.42, 0.03]} /></mesh>
          <mesh material={frameMat} position={[0.15, -0.12, 0]} rotation={[0, 0, -0.9]} castShadow><boxGeometry args={[0.03, 0.42, 0.03]} /></mesh>
        </group>))}
      <mesh material={frameMat} position={[-0.43, 0, 0]}><boxGeometry args={[0.025, 0.025, 1.05]} /></mesh>
      <mesh material={frameMat} position={[0.43, 0, 0]}><boxGeometry args={[0.025, 0.025, 1.05]} /></mesh>
      {/* thrusters (indices match the dynamics model): 0/1 surge-yaw port/stbd, 2/3 heave bow/stern, 4 sway */}
      <Thruster index={0} axis="z" position={[-0.47, 0.0, 0.52]} v={v} />
      <Thruster index={1} axis="z" position={[0.47, 0.0, 0.52]} v={v} />
      <Thruster index={2} axis="y" position={[0, 0.02, -0.32]} v={v} />
      <Thruster index={3} axis="y" position={[0, 0.02, 0.3]} v={v} />
      <Thruster index={4} axis="x" position={[0, 0.05, -0.05]} v={v} />
      {/* sensors: camera dome, DVL, antenna mast */}
      <mesh position={[0, -0.24, -0.76]}><sphereGeometry args={[0.1, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2]} /><meshStandardMaterial color="#9fd8ff" roughness={0.08} metalness={0.1} transparent opacity={0.55} /></mesh>
      <mesh position={[0, -0.43, 0.1]} material={blackMat}><cylinderGeometry args={[0.07, 0.07, 0.07, 20]} /></mesh>
      <mesh position={[0, 0.42, 0.45]} material={blackMat}><cylinderGeometry args={[0.012, 0.012, 0.28, 8]} /></mesh>
      {/* headlights */}
      {[-0.3, 0.3].map((x) => (
        <group key={x} position={[x, 0.18, -0.72]}>
          <mesh><cylinderGeometry args={[0.03, 0.03, 0.04, 16]} /><meshBasicMaterial color="#fff8e0" toneMapped={false} /></mesh>
        </group>))}
      <primitive object={lightTarget} />
      <spotLight position={[0, 0.1, -0.7]} angle={0.5} penumbra={0.6} intensity={30} distance={14} decay={1.6} color="#fff3d6"
        target={lightTarget} castShadow={false} />
      {/* contact highlight (real contact state from the physics) */}
      <mesh scale={[1.25, 1.3, 1.2]}><sphereGeometry args={[0.62, 24, 16]} /><meshBasicMaterial ref={contactGlow} color="#ff3b30" transparent opacity={0} depthWrite={false} /></mesh>
      {selected && <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -0.6, 0]}><ringGeometry args={[0.95, 1.05, 48]} /><meshBasicMaterial color="#4fd1c5" transparent opacity={0.8} side={THREE.DoubleSide} /></mesh>}
      {showLabel && (
        <Html position={[0, 0.85, 0]} center distanceFactor={9} style={{ pointerEvents: "none" }}>
          <div className={`px-1.5 py-0.5 rounded text-[11px] font-mono whitespace-nowrap border ${selected ? "bg-teal-400/90 text-slate-950 border-teal-200" : "bg-slate-950/70 text-teal-100 border-teal-400/40"}`}>
            {vehicle.id} · {vehicle.depth.toFixed(1)} m
          </div>
        </Html>)}
    </group>
  );
}
