import { describe, it, expect } from "vitest";
import * as THREE from "three";
import { nedToThree, nedQuatToThree, eulerToR, threeToNed } from "./frames";

function eulerToQuat(phi: number, theta: number, psi: number) {   // same as backend euler_to_quat
  const cy = Math.cos(psi / 2), sy = Math.sin(psi / 2), cp = Math.cos(theta / 2), sp = Math.sin(theta / 2), cr = Math.cos(phi / 2), sr = Math.sin(phi / 2);
  return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy];
}

describe("NED <-> Three.js frames", () => {
  it("maps axes: North -> -z, East -> +x, Down -> -y", () => {
    expect(nedToThree([1, 0, 0]).toArray()).toEqual([0, -0, -1]);
    expect(nedToThree([0, 1, 0]).toArray()).toEqual([1, -0, -0]);
    expect(nedToThree([0, 0, 1]).toArray()).toEqual([0, -1, -0]);
    expect(threeToNed(new THREE.Vector3(2, -3, -4))).toEqual([4, 2, 3]);
  });
  it("rotating a body vector with the converted quaternion equals converting the NED-rotated vector", () => {
    for (let k = 0; k < 200; k++) {
      const phi = (Math.random() - 0.5) * 2, th = (Math.random() - 0.5) * 2, psi = (Math.random() - 0.5) * 6;
      const R = eulerToR(phi, th, psi);
      const qThree = nedQuatToThree(eulerToQuat(phi, th, psi));
      const b = [Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5];
      const ned = [0, 1, 2].map((i) => R[i][0] * b[0] + R[i][1] * b[1] + R[i][2] * b[2]);
      const viaQuat = nedToThree(b).applyQuaternion(qThree);
      const direct = nedToThree(ned);
      expect(viaQuat.distanceTo(direct)).toBeLessThan(1e-9);
    }
  });
  it("yaw +90 deg (nose East) points the model nose toward +x", () => {
    const q = nedQuatToThree(eulerToQuat(0, 0, Math.PI / 2));
    const nose = new THREE.Vector3(0, 0, -1).applyQuaternion(q);
    expect(nose.x).toBeCloseTo(1, 9);
  });
});
