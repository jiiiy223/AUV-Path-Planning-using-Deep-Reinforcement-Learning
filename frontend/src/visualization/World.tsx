// Static/semi-static world: seabed (from the backend height-map), obstacles (from backend shapes,
// poses updated from telemetry for moving obstacles), water atmosphere, light shafts, marine snow
// and seagrass. Every collidable object is drawn from the same data the physics uses.
import { useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Environment, Frame } from "../api/client";
import { nedToThree } from "./frames";
import { underwaterMaterial, UnderwaterUniforms } from "./shaders";

// ------------------------------------------------------------------ seabed
export function Seabed({ env, uniforms }: { env: Environment; uniforms: UnderwaterUniforms }) {
  const geom = useMemo(() => {
    const T = env.terrain; const nx = T.nx, ny = T.ny;
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(nx * ny * 3);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const k = i * ny + j; const v = nedToThree([T.xs[i], T.ys[j], T.depth[k]]);
      pos.set([v.x, v.y, v.z], k * 3);
    }
    const idx: number[] = [];
    for (let i = 0; i < nx - 1; i++) for (let j = 0; j < ny - 1; j++) {
      const a = i * ny + j, b = (i + 1) * ny + j, c = i * ny + j + 1, d = (i + 1) * ny + j + 1;
      idx.push(a, c, b, b, c, d);
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setIndex(idx); g.computeVertexNormals();
    // make sure normals face up (+y)
    const n = g.getAttribute("normal") as THREE.BufferAttribute;
    if (n.getY(0) < 0) { g.setIndex(idx.map((_, q) => idx[q % 3 === 1 ? q + 1 : q % 3 === 2 ? q - 1 : q])); g.computeVertexNormals(); }
    return g;
  }, [env]);
  const seabedType = env.terrain.config?.type ?? "flat";
  const mat = useMemo(() => underwaterMaterial({ roughness: 0.95, metalness: 0.0 }, uniforms, 1,
    new THREE.Color(seabedType === "rocky" ? "#9d9479" : "#cdbb8e"), new THREE.Color("#5e5a50")), [uniforms, seabedType]);
  return <mesh geometry={geom} material={mat} receiveShadow />;
}

// ------------------------------------------------------------------ obstacles
function rockGeometry(r: number, seed: number) {
  // Faceted, multi-octave displaced icosphere. The visual surface stays within [0.86 r, 1.04 r] of the
  // physics sphere, so what you see is what the AUV collides with (to a few cm).
  const g = new THREE.IcosahedronGeometry(r, 4).toNonIndexed();
  const p = g.getAttribute("position") as THREE.BufferAttribute;
  const v = new THREE.Vector3();
  const hash = (x: number, y: number, z: number) => { const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7 + seed * 19.19) * 43758.5453; return s - Math.floor(s); };
  const vnoise = (x: number, y: number, z: number) => {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z); const xf = x - xi, yf = y - yi, zf = z - zi;
    const u = (t: number) => t * t * (3 - 2 * t); let acc = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++)
      acc += hash(xi + a, yi + b, zi + c) * (a ? u(xf) : 1 - u(xf)) * (b ? u(yf) : 1 - u(yf)) * (c ? u(zf) : 1 - u(zf));
    return acc;
  };
  const fbm = (x: number, y: number, z: number) => 0.55 * vnoise(x, y, z) + 0.28 * vnoise(2.1 * x, 2.1 * y, 2.1 * z) + 0.17 * vnoise(4.3 * x, 4.3 * y, 4.3 * z);
  const sx = 1 + (hash(1, 2, 3) - 0.5) * 0.12, sz = 1 + (hash(4, 5, 6) - 0.5) * 0.12;
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const n = v.clone().normalize();
    const f = fbm(n.x * 1.7 + seed, n.y * 1.7, n.z * 1.7);                 // 0..1
    const ridge = 1 - Math.abs(2 * vnoise(n.x * 3.1, n.y * 3.1 + seed, n.z * 3.1) - 1);
    let s = 0.86 + 0.18 * (0.75 * f + 0.25 * ridge);
    s = Math.min(s, 1.04);
    v.copy(n).multiplyScalar(r * s); v.x *= sx; v.z *= sz;
    if (v.y < -0.5 * r) v.y = -0.5 * r + (v.y + 0.5 * r) * 0.15;          // flattened base resting in the sand
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();                                                  // non-indexed -> faceted look
  return g;
}

export function Obstacles({ env, frame, uniforms, showCollision }: { env: Environment; frame: Frame | null; uniforms: UnderwaterUniforms; showCollision: boolean }) {
  const mats = useMemo(() => ({
    rock: underwaterMaterial({ roughness: 1, flatShading: false }, uniforms, 2, new THREE.Color("#777"), new THREE.Color("#6b6658")),
    boulder: underwaterMaterial({ roughness: 1 }, uniforms, 2, new THREE.Color("#777"), new THREE.Color("#5c5a52")),
    concrete: underwaterMaterial({ roughness: 0.92 }, uniforms, 3, new THREE.Color("#8e9294")),
    steel: underwaterMaterial({ roughness: 0.6, metalness: 0.5 }, uniforms, 3, new THREE.Color("#6f7a80")),
    rust: underwaterMaterial({ roughness: 0.85, metalness: 0.3 }, uniforms, 4, new THREE.Color("#444"), new THREE.Color("#3a3530")),
    buoy: new THREE.MeshStandardMaterial({ color: "#ff6a1a", roughness: 0.45, emissive: "#401000" }),
    wire: new THREE.MeshBasicMaterial({ color: "#ff4d6d", wireframe: true, transparent: true, opacity: 0.35 }),
  }), [uniforms]);
  const groups = useRef<(THREE.Group | null)[]>([]);
  const rockGeoms = useMemo(() => env.obstacles.map((o, i) => (o.kind === "sphere" && o.visual !== "buoy" ? rockGeometry(o.size[0], i + 1) : null)), [env]);
  useFrame(() => {
    if (!frame) return;
    frame.obstacle_positions.forEach((p, i) => { const g = groups.current[i]; if (g) nedToThree(p, g.position); });
  });
  return (
    <group>
      {env.obstacles.map((o, i) => {
        const pos = nedToThree(o.position);
        let body: JSX.Element;
        let coll: JSX.Element;
        if (o.kind === "sphere") {
          const r = o.size[0];
          body = o.visual === "buoy"
            ? <group><mesh castShadow material={mats.buoy}><sphereGeometry args={[r, 48, 32]} /></mesh>
                <mesh position={[0, 0, 0]} rotation={[Math.PI / 2, 0, 0]}><torusGeometry args={[r * 1.001, r * 0.08, 12, 48]} /><meshStandardMaterial color="#f4f4f4" /></mesh></group>
            : <mesh castShadow receiveShadow geometry={rockGeoms[i]!} material={o.visual === "boulder" ? mats.boulder : mats.rock} />;
          coll = <mesh material={mats.wire}><sphereGeometry args={[r, 16, 12]} /></mesh>;
        } else if (o.kind === "box") {
          const [lx, ly, lz] = o.size;            // NED extents -> three: x<-E(ly), y<-D(lz), z<-N(lx)
          const mat = o.visual === "wreck_hull" ? mats.rust : o.visual === "platform" ? mats.steel : mats.concrete;
          body = o.visual === "wreck_hull"
            ? <group>
                <mesh castShadow receiveShadow material={mat}><boxGeometry args={[ly * 0.92, lz * 0.75, lx * 0.98]} /></mesh>
                {Array.from({ length: Math.max(3, Math.floor(lx / 1.2)) }).map((_, k, arr) => (
                  <mesh key={k} castShadow material={mat} position={[0, lz * 0.28, -lx * 0.47 + (k * lx * 0.94) / (arr.length - 1)]}>
                    <boxGeometry args={[ly * 0.98, lz * 0.42, 0.12]} /></mesh>))}
                <mesh castShadow material={mat} position={[ly * 0.47, lz * 0.3, 0]}><boxGeometry args={[0.08, lz * 0.38, lx * 0.96]} /></mesh>
                <mesh castShadow material={mat} position={[-ly * 0.47, lz * 0.3, 0]}><boxGeometry args={[0.08, lz * 0.38, lx * 0.96]} /></mesh>
              </group>
            : <mesh castShadow receiveShadow material={mat}><boxGeometry args={[ly, lz, lx]} /></mesh>;
          coll = <mesh material={mats.wire}><boxGeometry args={[ly, lz, lx]} /></mesh>;
        } else {
          const [r, h] = o.size;
          const mat = o.visual === "mast" ? mats.rust : mats.concrete;
          body = <mesh castShadow receiveShadow material={mat}><cylinderGeometry args={[r, r * 1.04, h, 32, 8]} /></mesh>;
          coll = <mesh material={mats.wire}><cylinderGeometry args={[r, r, h, 16, 1]} /></mesh>;
        }
        return (
          <group key={i} ref={(g) => (groups.current[i] = g)} position={pos} rotation={[0, -o.yaw, 0]}>   {/* NED yaw (clockwise from above) -> three y-rotation */}
            {body}{showCollision && coll}
          </group>
        );
      })}
    </group>
  );
}

// ------------------------------------------------------------------ water: background gradient, surface, fog control, light shafts
export function WaterVolume({ env, uniforms }: { env: Environment; uniforms: UnderwaterUniforms }) {
  const { scene, camera } = useThree();
  const D = env.terrain.water_depth;
  const [x0, x1, y0, y1] = env.terrain.bounds;
  const size = Math.max(x1 - x0, y1 - y0) * 3;
  const fog = useMemo(() => new THREE.FogExp2("#0b4f6c", 0.035), []);
  scene.fog = fog;
  const top = new THREE.Color("#2a8fb0"), deep = new THREE.Color("#02121c");
  const bg = useMemo(() => new THREE.Color(), []);
  useFrame(({ clock }) => {
    uniforms.uTime.value = clock.elapsedTime;
    const camDepth = THREE.MathUtils.clamp(-camera.position.y / (D * 1.6), 0, 1);
    bg.copy(top).lerp(deep, Math.pow(camDepth, 0.7));
    fog.color.copy(bg).lerp(new THREE.Color("#0e5a73"), 0.25 * (1 - camDepth));
    fog.density = 0.028 + 0.03 * camDepth;
    scene.background = bg;
  });
  const surfaceMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uTime: uniforms.uTime },
    transparent: true, side: THREE.DoubleSide, depthWrite: false, fog: false,
    vertexShader: `varying vec2 vUv; varying vec3 vP; void main(){ vUv=uv; vP=(modelMatrix*vec4(position,1.0)).xyz; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.0);} `,
    fragmentShader: `uniform float uTime; varying vec3 vP;
      float h(vec2 p){ return sin(p.x*0.9+uTime*0.8)*0.5+sin(p.y*1.3-uTime*0.6)*0.5+sin((p.x+p.y)*2.1+uTime*1.3)*0.25; }
      void main(){ vec2 p=vP.xz*0.6; float e=0.05; float dx=h(p+vec2(e,0.0))-h(p-vec2(e,0.0)); float dz=h(p+vec2(0.0,e))-h(p-vec2(0.0,e));
        float spec = pow(clamp(1.0-length(vec2(dx,dz))*3.0,0.0,1.0), 6.0);
        vec3 col = mix(vec3(0.20,0.55,0.66), vec3(0.85,0.97,1.0), spec);
        gl_FragColor = vec4(col, 0.55+0.35*spec); }`,
  }), [uniforms]);
  // god rays: tall soft cones from the surface, slowly swaying
  const rays = useMemo(() => Array.from({ length: 14 }).map((_, i) => ({
    x: (Math.sin(i * 12.3) * 0.5) * (x1 - x0) * 0.8, z: (Math.cos(i * 7.7) * 0.5) * (y1 - y0) * 0.8,
    r: 1.5 + (i % 4) * 0.8, tilt: 0.12 + (i % 3) * 0.05, phase: i * 1.7,
  })), [x0, x1, y0, y1]);
  const rayMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uTime: uniforms.uTime, uLen: { value: D } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, fog: false,
    vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);} `,
    fragmentShader: `uniform float uTime; varying vec2 vUv;
      void main(){ float edge = sin(vUv.x*3.14159); float fade = pow(vUv.y, 1.6);
        float flick = 0.75+0.25*sin(uTime*0.7+vUv.x*20.0);
        gl_FragColor = vec4(vec3(0.55,0.85,0.95), 0.07*edge*edge*fade*flick); }`,
  }), [uniforms, D]);
  const rayGroup = useRef<THREE.Group>(null);
  useFrame(({ clock }) => {
    rayGroup.current?.children.forEach((c, i) => { c.rotation.z = rays[i].tilt + Math.sin(clock.elapsedTime * 0.15 + rays[i].phase) * 0.05; });
  });
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0]} material={surfaceMat}><planeGeometry args={[size, size, 1, 1]} /></mesh>
      <group ref={rayGroup}>
        {rays.map((r, i) => (
          <mesh key={i} position={[r.x, -D * 0.45, r.z]} material={rayMat}>
            <cylinderGeometry args={[r.r * 1.8, r.r * 0.5, D * 0.95, 24, 1, true]} />
          </mesh>))}
      </group>
    </group>
  );
}

// ------------------------------------------------------------------ marine snow drifting with the ACTUAL surface current
export function MarineSnow({ env, frame }: { env: Environment; frame: Frame | null }) {
  const count = 2600;
  const [x0, x1, y0, y1] = env.terrain.bounds;
  const D = env.terrain.water_depth;
  const { geom, mat } = useMemo(() => {
    const g = new THREE.BufferGeometry(); const p = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) p.set([THREE.MathUtils.randFloat(y0, y1) * 0.6, -Math.random() * D, -THREE.MathUtils.randFloat(x0, x1) * 0.6], i * 3);
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    const m = new THREE.PointsMaterial({ color: "#cfe9ef", size: 0.045, transparent: true, opacity: 0.55, depthWrite: false, sizeAttenuation: true });
    return { geom: g, mat: m };
  }, [x0, x1, y0, y1, D]);
  useFrame((_, dt) => {
    const c = frame?.current_surface ?? [0, 0, 0];
    const v = nedToThree(c);
    const p = geom.getAttribute("position") as THREE.BufferAttribute;
    const W = (y1 - y0) * 0.3, L = (x1 - x0) * 0.3;
    for (let i = 0; i < count; i++) {
      let x = p.getX(i) + (v.x * 0.6) * dt, y = p.getY(i) - 0.02 * dt, z = p.getZ(i) + (v.z * 0.6) * dt;
      if (x > W) x -= 2 * W; if (x < -W) x += 2 * W; if (z > L) z -= 2 * L; if (z < -L) z += 2 * L; if (y < -D) y = 0;
      p.setXYZ(i, x, y, z);
    }
    p.needsUpdate = true;
  });
  return <points geometry={geom} material={mat} />;
}

// ------------------------------------------------------------------ seagrass (cosmetic, non-colliding) bending with the actual current
export function Seagrass({ env, frame }: { env: Environment; frame: Frame | null }) {
  const T = env.terrain;
  const type = T.config?.type ?? "flat";
  const count = type === "rocky" || type === "trench" ? 900 : 2200;
  const mesh = useRef<THREE.InstancedMesh>(null);
  const { geom, mat, uniforms } = useMemo(() => {
    const g = new THREE.PlaneGeometry(0.06, 0.6, 1, 6); g.translate(0, 0.3, 0);
    const u = { uTime: { value: 0 }, uBend: { value: new THREE.Vector2(0, 0) } };
    const m = new THREE.MeshStandardMaterial({ color: "#4c7a3a", side: THREE.DoubleSide, roughness: 0.9 });
    m.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, u);
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nuniform float uTime; uniform vec2 uBend;")
        .replace("#include <begin_vertex>", `#include <begin_vertex>
          float k = transformed.y / 0.6; vec4 wp = instanceMatrix * vec4(0.0,0.0,0.0,1.0);
          float sway = sin(uTime*1.3 + wp.x*0.7 + wp.z*0.5) * 0.08;
          transformed.x += (uBend.x*0.9 + sway) * k*k; transformed.z += (uBend.y*0.9 + sway*0.5) * k*k;`);
    };
    return { geom: g, mat: m, uniforms: u };
  }, []);
  const matrices = useMemo(() => {
    const out: THREE.Matrix4[] = []; const nx = T.nx, ny = T.ny;
    let tries = 0;
    while (out.length < count && tries < count * 20) {
      tries++;
      const i = Math.floor(Math.random() * (nx - 1)), j = Math.floor(Math.random() * (ny - 1));
      const d = T.depth[i * ny + j], d2 = T.depth[Math.min(i + 1, nx - 1) * ny + j];
      if (Math.abs(d - d2) > 0.35) continue;              // only on gentle slopes
      const cluster = Math.sin(T.xs[i] * 0.35) * Math.cos(T.ys[j] * 0.3) > 0.15;
      if (!cluster) continue;
      const v = nedToThree([T.xs[i] + Math.random() * 0.5, T.ys[j] + Math.random() * 0.5, d + 0.05]);
      const m = new THREE.Matrix4().compose(v, new THREE.Quaternion().setFromEuler(new THREE.Euler(0, Math.random() * Math.PI, 0)),
        new THREE.Vector3(1, 0.6 + Math.random() * 1.2, 1));
      out.push(m);
    }
    return out;
  }, [T, count]);
  useFrame(({ clock }) => {
    uniforms.uTime.value = clock.elapsedTime;
    const c = nedToThree(frame?.current_surface ?? [0, 0, 0]);
    uniforms.uBend.value.set(c.x, c.z);
    if (mesh.current && mesh.current.userData.n !== matrices.length) {
      matrices.forEach((m, i) => mesh.current!.setMatrixAt(i, m));
      mesh.current.instanceMatrix.needsUpdate = true; mesh.current.userData.n = matrices.length;
    }
  });
  return <instancedMesh ref={mesh} args={[geom, mat, Math.max(matrices.length, 1)]} />;
}
