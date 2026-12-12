// The ONE place where simulation coordinates are converted for rendering.
//
// Simulation / API frame: NED world (x North, y East, z Down, metres), body frame x fwd / y stbd / z down,
// attitude as quaternion (w, x, y, z) body->NED (ZYX Euler convention in the backend).
// Three.js frame: right-handed, y up.  Mapping C:  three = (E, -D, -N)  i.e.  (x3, y3, z3) = (y, -z, -x).
// A body/world rotation R_ned becomes R_three = C R_ned C^T, so a vehicle model built in Three.js
// "body" coordinates (nose along C*(1,0,0) = (0,0,-1), starboard along +x, down along -y) gets the
// quaternion  q_three = quat(C R_ned C^T).
import * as THREE from "three";

export const C = new THREE.Matrix3().set(
  0, 1, 0,
  0, 0, -1,
  -1, 0, 0,
);

export function nedToThree(p: ArrayLike<number>, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(p[1], -p[2], -p[0]);
}

export function threeToNed(v: THREE.Vector3): [number, number, number] {
  return [-v.z, v.x, -v.y];
}

/** quaternion (w,x,y,z) body->NED  ->  THREE.Quaternion for an object modelled in Three.js body coordinates. */
export function nedQuatToThree(q: ArrayLike<number>, out = new THREE.Quaternion()): THREE.Quaternion {
  // rotate the vector part with C (a proper rotation, det = +1): q' = (w, C v)
  return out.set(q[2], -q[3], -q[1], q[0]);
}

/** Rotation matrix body->NED from ZYX Euler (same formula as the backend), for tests. */
export function eulerToR(phi: number, theta: number, psi: number): number[][] {
  const cph = Math.cos(phi), sph = Math.sin(phi), cth = Math.cos(theta), sth = Math.sin(theta), cps = Math.cos(psi), sps = Math.sin(psi);
  return [
    [cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth],
    [sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph],
    [-sth, cth * sph, cth * cph],
  ];
}
