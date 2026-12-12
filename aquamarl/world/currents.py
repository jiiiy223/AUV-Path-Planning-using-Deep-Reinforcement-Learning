"""Ocean current model (per parallel environment).

V(z, t) = profile(z) * speed(t) * dir(t)  +  turbulence
  * base speed/heading/vertical component from the scenario (or sampled per episode)
  * depth profile: 'uniform' | 'linear' (surface value -> `bottom_ratio` x at the seabed)
                   | 'power' (1/7-power law boundary layer above the seabed)
  * slow variation: first-order Gauss-Markov process on speed and heading (Fossen 2011, ch. 8)
  * turbulence: white noise with std `turbulence` (m/s)
The vehicle model treats the current as locally uniform water motion (relative-velocity formulation)."""
import numpy as np


class CurrentField:
    def __init__(self, n_envs, cfg=None, seed=0):
        cfg = dict(cfg or {})
        self.B = n_envs
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.profile = cfg.get("profile", "uniform")
        self.bottom_ratio = float(cfg.get("bottom_ratio", 0.3))
        self.gm_tau = float(cfg.get("variation_time_constant", 0.0))   # s; 0 = constant
        self.gm_speed_std = float(cfg.get("variation_speed_std", 0.0))
        self.gm_heading_std = float(cfg.get("variation_heading_std", 0.0))
        self.turbulence = float(cfg.get("turbulence", 0.0))
        self.reset()

    def reset(self, idx=None, speed=None, heading=None, vertical=None):
        c = self.cfg
        n = self.B if idx is None else len(np.atleast_1d(idx))
        if speed is None:
            if "speed_range" in c:
                speed = self.rng.uniform(*c["speed_range"], n)
            else:
                speed = np.full(n, float(c.get("speed", 0.0)))
        if heading is None:
            heading = self.rng.uniform(-np.pi, np.pi, n) if c.get("random_heading", False) else np.full(n, np.radians(c.get("heading_deg", 0.0)))
        if vertical is None:
            vertical = np.full(n, float(c.get("vertical", 0.0)))
        if idx is None:
            self.speed0, self.heading0, self.vertical = np.broadcast_to(speed, (n,)).astype(float).copy(), np.broadcast_to(heading, (n,)).astype(float).copy(), np.broadcast_to(vertical, (n,)).astype(float).copy()
            self.d_speed = np.zeros(n); self.d_heading = np.zeros(n)
        else:
            self.speed0[idx], self.heading0[idx], self.vertical[idx] = speed, heading, vertical
            self.d_speed[idx] = 0; self.d_heading[idx] = 0

    def advance(self, dt):
        if self.gm_tau > 0:
            a = np.exp(-dt / self.gm_tau); s = np.sqrt(1 - a * a)
            self.d_speed = a * self.d_speed + s * self.gm_speed_std * self.rng.normal(size=self.B)
            self.d_heading = a * self.d_heading + s * self.gm_heading_std * self.rng.normal(size=self.B)

    def surface_vector(self):
        sp = np.maximum(self.speed0 + self.d_speed, 0.0); hd = self.heading0 + self.d_heading
        return np.stack([sp * np.cos(hd), sp * np.sin(hd), self.vertical], -1)          # (B,3) NED

    def at(self, z, seabed_depth, noise=True):
        """Current (B,N,3) at vehicle depths z (B,N) given local seabed depth (B,N)."""
        base = self.surface_vector()[:, None, :]
        if self.profile == "uniform":
            f = np.ones_like(z)
        elif self.profile == "linear":
            f = 1.0 - (1.0 - self.bottom_ratio) * np.clip(z / np.maximum(seabed_depth, 1e-3), 0, 1)
        elif self.profile == "power":
            h = np.clip(seabed_depth - z, 0, None)                                       # height above seabed
            f = np.clip(h / np.maximum(seabed_depth, 1e-3), 0, 1) ** (1 / 7)
        else:
            raise ValueError(self.profile)
        v = base * f[..., None]
        v[..., 2] = base[..., 2]                                                         # vertical part not profiled
        if noise and self.turbulence > 0:
            v = v + self.rng.normal(0, self.turbulence, v.shape)
        return v
