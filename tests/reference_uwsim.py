"""Scalar reference implementation (from the single-agent notebook) used only for validation."""
import math
import numpy as np


class Girona500Dynamics:
    """6-DOF Girona500 model (UWSim parameters), ported from the original repo with fixes:
    - thruster command [-1,1] is multiplied by actuator gain (1500) as in UWSim
    - state (pose, velocity, thruster filter) persists across steps
    - plain ndarrays, no np.matrix
    """
    DT = 0.01  # physics step (s)

    def __init__(self):
        self.mass = 98.0
        self.g = 9.81
        self.radius = 0.286
        self.density = 1000.0
        self.zg = 0.05
        self.ct = 6.835e-5
        self.tau = 0.2
        self.gain = 1500.0
        self.dv = 0.35
        self.dh = 0.4
        self.lin_damp = np.array([0.0, 0.0, 0.0, -130.0, -130.0, -130.0])
        self.quad_damp = np.array([-148.0, -148.0, -148.0, -180.0, -180.0, -180.0])
        Mrb = np.array([
            [98.0, 0.0, 0.0, 0.0, 4.9, 0.0],
            [0.0, 98.0, 0.0, -4.9, 0.0, 0.0],
            [0.0, 0.0, 98.0, 0.0, 0.0, 0.0],
            [0.0, -4.9, 0.0, 8.0, 0.0, 0.0],
            [4.9, 0.0, 0.0, 0.0, 8.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 8.0]])
        Ma = np.diag([49.0, 49.0, 49.0, 0.0, 0.0, 0.0])
        self.M = Mrb + Ma
        self.IM = np.linalg.inv(self.M)
        self.W = self.mass * self.g
        self.reset()

    def reset(self, p0=None, v0=None):
        self.p = np.zeros(6) if p0 is None else np.array(p0, dtype=float)
        self.v = np.zeros(6) if v0 is None else np.array(v0, dtype=float)
        self.y = np.zeros(5)  # first-order thruster filter state

    @staticmethod
    def _skew(x):
        return np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])

    def _thrust(self, du):
        f = self.ct * np.abs(du) * du  # per-thruster force
        t = np.zeros(6)
        t[0] = -(f[0] + f[1])                         # surge
        t[1] = f[4]                                   # sway
        t[2] = -(f[2] + f[3])                         # heave
        t[4] = self.dv * (-f[2] + f[3])               # pitch
        t[5] = self.dh * (-f[0] + f[1])               # yaw
        return t

    def _coriolis(self):
        M, v = self.M, self.v
        s1 = self._skew(M[0:3, 0:3] @ v[0:3] + M[0:3, 3:6] @ v[3:6])
        s2 = self._skew(M[3:6, 0:3] @ v[0:3] + M[3:6, 3:6] @ v[3:6])
        c = np.zeros((6, 6))
        c[0:3, 3:6] = -s1
        c[3:6, 0:3] = -s1
        c[3:6, 3:6] = -s2
        return c

    def _restoring(self):
        r = self.radius
        if self.p[2] < 0.0:
            r = max(self.radius + self.p[2], 0.0)
        F = (4.0 * math.pi * r ** 3 / 3.0) * self.density * self.g
        ph, th = self.p[3], self.p[4]
        W = self.W
        return np.array([(W - F) * math.sin(th),
                         -(W - F) * math.cos(th) * math.sin(ph),
                         -(W - F) * math.cos(th) * math.cos(ph),
                         self.zg * W * math.cos(th) * math.sin(ph),
                         self.zg * W * math.sin(th),
                         0.0])

    def _kinematics(self):
        ph, th, ps = self.p[3], self.p[4], self.p[5]
        cph, sph, cth, sth, cps, sps = math.cos(ph), math.sin(ph), math.cos(th), math.sin(th), math.cos(ps), math.sin(ps)
        R = np.array([
            [cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth],
            [sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph],
            [-sth, cth * sph, cth * cph]])
        cth = cth if abs(cth) > 1e-3 else 1e-3
        T = np.array([[1.0, sph * sth / cth, cph * sth / cth],
                      [0.0, cph, -sph],
                      [0.0, sph / cth, cph / cth]])
        pd = np.empty(6)
        pd[0:3] = R @ self.v[0:3]
        pd[3:6] = T @ self.v[3:6]
        return pd

    def step(self, u):
        """u: 5 thruster commands in [-1, 1]; advances one DT."""
        u = np.clip(u, -1.0, 1.0) * self.gain
        self.y = (self.DT * u + self.tau * self.y) / (self.DT + self.tau)
        t = self._thrust(self.y)
        D = np.diag(self.lin_damp + self.quad_damp * np.abs(self.v))
        cv = (self._coriolis() - D) @ self.v
        v_dot = self.IM @ (t - cv - self._restoring())
        self.v = self.v + v_dot * self.DT
        self.p = self.p + self._kinematics() * self.DT
        self.p[3:6] = (self.p[3:6] + np.pi) % (2 * np.pi) - np.pi


