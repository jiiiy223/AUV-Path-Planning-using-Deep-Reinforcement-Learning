import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { EffectComposer, Bloom, Vignette, Noise, SMAA } from "@react-three/postprocessing";
import * as THREE from "three";
import { Environment, Frame } from "../api/client";
import { nedToThree } from "./frames";
import { makeUniforms } from "./shaders";
import { Seabed, Obstacles, WaterVolume, MarineSnow, Seagrass } from "./World";
import { AUV } from "./Vehicle";
import { Trails, Targets, CommLinks, SonarBeams, CurrentArrows } from "./Overlays";

export interface ViewOptions {
  trails: boolean; targets: boolean; comms: boolean; sonar: boolean; current: boolean; collision: boolean;
  labels: boolean; effects: boolean; camera: "orbit" | "follow" | "follow_all" | "top" | "side" | "front";
}
export const DEFAULT_VIEW: ViewOptions = { trails: true, targets: true, comms: true, sonar: false, current: true, collision: false, labels: true, effects: true, camera: "orbit" };

export function makeDepthLookup(env: Environment | null) {
  return (x: number, y: number) => {
    if (!env) return 20;
    const T = env.terrain; const fx = Math.min(Math.max((x - T.xs[0]) / (T.xs[1] - T.xs[0]), 0), T.nx - 1.001);
    const fy = Math.min(Math.max((y - T.ys[0]) / (T.ys[1] - T.ys[0]), 0), T.ny - 1.001);
    const i = Math.floor(fx), j = Math.floor(fy), a = fx - i, b = fy - j, D = T.depth, ny = T.ny;
    return (1 - a) * (1 - b) * D[i * ny + j] + a * (1 - b) * D[(i + 1) * ny + j] + (1 - a) * b * D[i * ny + j + 1] + a * b * D[(i + 1) * ny + j + 1];
  };
}

function CameraRig({ frame, view, selected }: { frame: Frame | null; view: ViewOptions; selected: number }) {
  const { camera, controls } = useThree() as any;
  const goal = useMemo(() => new THREE.Vector3(), []);
  const look = useMemo(() => new THREE.Vector3(), []);
  const last = useRef(view.camera);
  const inited = useRef(false);
  useFrame((_, dt) => {
    if (!frame || !frame.vehicles.length || !controls) return;
    const vs = frame.vehicles.map((v) => nedToThree(v.position));
    const centre = vs.reduce((a, b) => a.add(b), new THREE.Vector3()).multiplyScalar(1 / vs.length);
    if (!inited.current) { controls.target.copy(centre); controls.update(); inited.current = true; }
    const mode = view.camera; const k = 1 - Math.exp(-dt * 3);
    if (mode === "follow" || mode === "follow_all") {
      if (mode === "follow" && frame.vehicles[selected]) {
        const v = frame.vehicles[selected]; const p = nedToThree(v.position);
        const q = new THREE.Quaternion(v.quaternion[2], -v.quaternion[3], -v.quaternion[1], v.quaternion[0]);
        goal.copy(p).add(new THREE.Vector3(0, 1.2, 4.2).applyQuaternion(q)); look.copy(p);
      } else {
        const spread = Math.max(...vs.map((p) => p.distanceTo(centre)), 2.5);
        goal.copy(centre).add(new THREE.Vector3(spread * 1.3, spread * 0.9, spread * 1.7)); look.copy(centre);
      }
      camera.position.lerp(goal, k); controls.target.lerp(look, k); controls.update();
    } else if (mode !== "orbit" && last.current !== mode) {
      const d = 24;
      camera.position.copy(centre).add(mode === "top" ? new THREE.Vector3(0.01, d, 0) : mode === "side" ? new THREE.Vector3(d, 0, 0) : new THREE.Vector3(0, 0, -d));
      controls.target.copy(centre); controls.update();
    }
    last.current = mode;
  });
  return null;
}

function Lights({ env }: { env: Environment }) {
  const D = env.terrain.water_depth;
  return (
    <>
      <hemisphereLight args={["#8fd3e8", "#0a2a33", 0.9]} />
      <directionalLight position={[6, 30, 4]} intensity={2.2} color="#bfe9f2" castShadow
        shadow-mapSize={[2048, 2048]} shadow-camera-left={-25} shadow-camera-right={25} shadow-camera-top={25} shadow-camera-bottom={-25}
        shadow-camera-near={1} shadow-camera-far={D + 40} shadow-bias={-0.0004} />
      <ambientLight intensity={0.15} color="#3a7f99" />
    </>
  );
}

export function UnderwaterScene({ env, frame, history, view, selected, onSelect }: {
  env: Environment | null; frame: Frame | null; history: Frame[]; view: ViewOptions; selected: number; onSelect: (i: number) => void;
}) {
  const uniforms = useMemo(() => makeUniforms(), []);
  const depthAt = useMemo(() => makeDepthLookup(env), [env]);
  const startCam = useMemo<[number, number, number]>(() => {
    const p = frame?.vehicles[0]?.position ?? [0, 0, 8];
    const v = nedToThree(p);
    return [v.x + 9, v.y + 4.5, v.z + 11];
  }, [env?.name]);   // eslint-disable-line
  return (
    <Canvas shadows dpr={[1, 2]} gl={{ antialias: false, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.05 }}
      camera={{ position: startCam, fov: 55, near: 0.05, far: 400 }} onPointerMissed={() => {}}>
      <Suspense fallback={null}>
        {env && (
          <>
            <Lights env={env} />
            <WaterVolume env={env} uniforms={uniforms} />
            <Seabed env={env} uniforms={uniforms} />
            <Obstacles env={env} frame={frame} uniforms={uniforms} showCollision={view.collision} />
            <Seagrass env={env} frame={frame} />
            <MarineSnow env={env} frame={frame} />
          </>
        )}
        {frame && frame.vehicles.map((v, i) => (
          <AUV key={v.id} vehicle={v} selected={i === selected} onSelect={() => onSelect(i)} showLabel={view.labels} />
        ))}
        {frame && view.trails && <Trails history={history} />}
        {frame && view.targets && <Targets frame={frame} seabedDepthAt={depthAt} />}
        {frame && view.comms && <CommLinks frame={frame} />}
        {frame && view.sonar && <SonarBeams frame={frame} />}
        {frame && view.current && <CurrentArrows frame={frame} />}
        <OrbitControls makeDefault enableDamping dampingFactor={0.08} maxDistance={120} />
        <CameraRig frame={frame} view={view} selected={selected} />
        {view.effects && (
          <EffectComposer multisampling={0} frameBufferType={THREE.UnsignedByteType}>
            <SMAA />
            <Bloom intensity={0.55} luminanceThreshold={0.75} luminanceSmoothing={0.2} mipmapBlur />
            <Noise opacity={0.025} />
            <Vignette offset={0.25} darkness={0.75} />
          </EffectComposer>
        )}
      </Suspense>
    </Canvas>
  );
}
