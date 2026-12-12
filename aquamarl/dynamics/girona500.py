"""Vectorised 6-DOF Girona500 dynamics -- the single authoritative vehicle model of AquaMARL.

Conventions (see docs/COORDINATES.md):
  * World frame: NED (x North, y East, z Down), metres. Sea surface at z = 0, depth = z.
  * Body frame: x forward, y starboard, z down.
  * Attitude: Euler ZYX (yaw psi, pitch theta, roll phi), radians; R = Rz(psi) Ry(theta) Rx(phi).
  * State per vehicle: eta = [x, y, z, phi, theta, psi], nu_r = [u, v, w, p, q, r]
    where nu_r is the velocity RELATIVE TO THE WATER expressed in the body frame (Fossen 2011).
    Ground velocity = J(eta) nu_r + [V_current; 0].
  * Thrusters: 5 commands in [-1, 1].

The model is the UWSim Girona500 model (mass + added mass, Coriolis, linear + quadratic damping,
restoring forces, first-order thruster lag, quadratic thrust law), written for a batch of K
vehicles at once. With zero current and no contact it reproduces the scalar reference
implementation to machine precision (tests/test_dynamics.py).
"""
import numpy as np
from .params import Girona500Params


def _cross(a, b):
    """Row-wise cross product of (K,3) arrays (faster than np.cross for small K)."""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def euler_to_R(phi, theta, psi):
    """Rotation matrices body->NED for arrays of angles; returns (..., 3, 3)."""
    cph, sph, cth, sth, cps, sps = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    R = np.empty(np.shape(phi) + (3, 3))
    R[..., 0, 0] = cps * cth; R[..., 0, 1] = -sps * cph + cps * sth * sph; R[..., 0, 2] = sps * sph + cps * cph * sth
    R[..., 1, 0] = sps * cth; R[..., 1, 1] = cps * cph + sph * sth * sps;  R[..., 1, 2] = -cps * sph + sth * sps * cph
    R[..., 2, 0] = -sth;      R[..., 2, 1] = cth * sph;                    R[..., 2, 2] = cth * cph
    return R


def euler_to_quat(phi, theta, psi):
    """ZYX Euler -> unit quaternion (w, x, y, z), body->NED."""
    cy, sy = np.cos(psi / 2), np.sin(psi / 2)
    cp, sp = np.cos(theta / 2), np.sin(theta / 2)
    cr, sr = np.cos(phi / 2), np.sin(phi / 2)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)


class Girona500Batch:
    """K independent Girona500 vehicles integrated together (explicit Euler, as UWSim)."""

    def __init__(self, n_vehicles, params: Girona500Params = None):
        self.p = params or Girona500Params()
        self.K = n_vehicles
        P = self.p
        self.M = P.M
        self.IM = np.linalg.inv(self.M)
        self.M11, self.M12, self.M21, self.M22 = self.M[:3, :3], self.M[:3, 3:], self.M[3:, :3], self.M[3:, 3:]
        self.lin = np.array(P.linear_damping); self.quad = np.array(P.quadratic_damping)
        self.W = P.mass * P.gravity
        self.zg = P.gravity_center[2]
        self.eta = np.zeros((self.K, 6)); self.nu = np.zeros((self.K, 6)); self.y = np.zeros((self.K, P.n_thrusters))
        self.u_cmd = np.zeros((self.K, P.n_thrusters))
        self.tau_thr = np.zeros((self.K, 6)); self.tau_ext = np.zeros((self.K, 6))

    # ---------------------------------------------------------------- state
    def reset(self, idx=None, eta=None, nu=None):
        idx = np.arange(self.K) if idx is None else np.asarray(idx)
        self.eta[idx] = 0.0 if eta is None else eta
        self.nu[idx] = 0.0 if nu is None else nu
        self.y[idx] = 0.0; self.u_cmd[idx] = 0.0; self.tau_ext[idx] = 0.0

    # ---------------------------------------------------------------- model terms
    def thruster_wrench(self, y):
        P = self.p
        ct = np.where(y >= 0, P.thrust_coeff_fwd, P.thrust_coeff_bwd)
        f = ct * np.abs(y) * y
        t = np.zeros((y.shape[0], 6))
        t[:, 0] = -(f[:, 0] + f[:, 1])
        t[:, 1] = f[:, 4]
        t[:, 2] = -(f[:, 2] + f[:, 3])
        t[:, 4] = P.dv * (-f[:, 2] + f[:, 3])
        t[:, 5] = P.dh * (-f[:, 0] + f[:, 1])
        return t

    def coriolis_times_nu(self, nu):
        v, w = nu[:, :3], nu[:, 3:]
        a = v @ self.M11.T + w @ self.M12.T
        b = v @ self.M21.T + w @ self.M22.T
        out = np.empty_like(nu)
        out[:, :3] = -_cross(a, w)
        out[:, 3:] = -_cross(a, v) - _cross(b, w)
        return out

    def restoring(self, eta):
        P = self.p
        r = np.where(eta[:, 2] < 0.0, np.maximum(P.buoyancy_radius + eta[:, 2], 0.0), P.buoyancy_radius)
        F = (4.0 * np.pi * r ** 3 / 3.0) * P.water_density * P.gravity
        ph, th = eta[:, 3], eta[:, 4]
        W = self.W
        g = np.zeros((eta.shape[0], 6))
        g[:, 0] = (W - F) * np.sin(th)
        g[:, 1] = -(W - F) * np.cos(th) * np.sin(ph)
        g[:, 2] = -(W - F) * np.cos(th) * np.cos(ph)
        g[:, 3] = self.zg * W * np.cos(th) * np.sin(ph)
        g[:, 4] = self.zg * W * np.sin(th)
        return g

    def kinematics(self, eta, nu):
        ph, th = eta[:, 3], eta[:, 4]
        R = euler_to_R(ph, th, eta[:, 5])
        cth = np.where(np.abs(np.cos(th)) > 1e-3, np.cos(th), 1e-3)
        sph, cph, sth = np.sin(ph), np.cos(ph), np.sin(th)
        pd = np.empty_like(nu)
        pd[:, :3] = np.einsum("kij,kj->ki", R, nu[:, :3])
        pd[:, 3] = nu[:, 3] + sph * sth / cth * nu[:, 4] + cph * sth / cth * nu[:, 5]
        pd[:, 4] = cph * nu[:, 4] - sph * nu[:, 5]
        pd[:, 5] = sph / cth * nu[:, 4] + cph / cth * nu[:, 5]
        return pd

    # ---------------------------------------------------------------- integration
    def step(self, u_cmd, current_ned=None, external_wrench=None):
        """Advance all vehicles by one physics step dt.

        u_cmd: (K,5) thruster commands in [-1,1]
        current_ned: (K,3) water velocity in NED at each vehicle (m/s), or None
        external_wrench: (K,6) body-frame wrench (e.g. contact forces), or None
        """
        P = self.p; dt = P.dt
        self.u_cmd = np.clip(u_cmd, -1.0, 1.0)
        u = self.u_cmd * P.actuator_gain
        self.y = (dt * u + P.actuator_tau * self.y) / (dt + P.actuator_tau)
        self.tau_thr = self.thruster_wrench(self.y)
        nu = self.nu
        D = self.lin + self.quad * np.abs(nu)                           # (K,6) diagonal, negative
        force = self.tau_thr - self.coriolis_times_nu(nu) + D * nu - self.restoring(self.eta)
        if external_wrench is not None:
            force = force + external_wrench
            self.tau_ext = external_wrench
        nu_dot = force @ self.IM.T
        self.nu = nu + nu_dot * dt
        eta_dot = self.kinematics(self.eta, self.nu)
        if current_ned is not None:
            eta_dot[:, :3] += current_ned
        self.eta = self.eta + eta_dot * dt
        self.eta[:, 3:] = (self.eta[:, 3:] + np.pi) % (2 * np.pi) - np.pi
        return self.eta

    # ---------------------------------------------------------------- derived quantities
    def rotation(self):
        return euler_to_R(self.eta[:, 3], self.eta[:, 4], self.eta[:, 5])

    def ground_velocity_ned(self, current_ned=None):
        v = np.einsum("kij,kj->ki", self.rotation(), self.nu[:, :3])
        return v if current_ned is None else v + current_ned

    def quaternion(self):
        return euler_to_quat(self.eta[:, 3], self.eta[:, 4], self.eta[:, 5])
