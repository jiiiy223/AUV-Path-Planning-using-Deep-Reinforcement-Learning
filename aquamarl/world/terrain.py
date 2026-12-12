"""Seabed height-map. The SAME grid is used for physics (contacts, altitude, sonar) and is sent to
the dashboard for rendering, so what you see is what the vehicles collide with.

Heights are stored as seabed DEPTH in NED (positive down), on a regular grid over
[x_min, x_max] x [y_min, y_max] (x = North, y = East)."""
import numpy as np

SEABED_TYPES = ["flat", "sandy", "rocky", "hilly", "uneven", "trench", "custom"]


def _spectral_noise(X, Y, rng, n_waves=48, k_min=0.02, k_max=0.6, beta=2.0):
    """Smooth random field by spectral synthesis (sum of random plane waves, power-law spectrum)."""
    k = np.exp(rng.uniform(np.log(k_min), np.log(k_max), n_waves))
    th = rng.uniform(0, 2 * np.pi, n_waves); ph = rng.uniform(0, 2 * np.pi, n_waves)
    amp = k ** (-beta / 2)
    z = np.zeros_like(X)
    for a, kk, t, p in zip(amp, k, th, ph):
        z += a * np.sin(2 * np.pi * kk * (X * np.cos(t) + Y * np.sin(t)) + p)
    return z / (np.abs(z).max() + 1e-9)


class Terrain:
    def __init__(self, bounds=(-30, 30, -30, 30), water_depth=25.0, resolution=0.5, seabed=None):
        self.x_min, self.x_max, self.y_min, self.y_max = map(float, bounds)
        self.water_depth = float(water_depth)
        self.res = float(resolution)
        self.nx = int(round((self.x_max - self.x_min) / self.res)) + 1
        self.ny = int(round((self.y_max - self.y_min) / self.res)) + 1
        self.xs = np.linspace(self.x_min, self.x_max, self.nx)
        self.ys = np.linspace(self.y_min, self.y_max, self.ny)
        self.config = dict(seabed or {"type": "flat"})
        self.depth = self._generate(self.config)              # (nx, ny) seabed depth, m (positive down)

    def _generate(self, cfg):
        t = cfg.get("type", "flat")
        rng = np.random.default_rng(cfg.get("seed", 0))
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        D = self.water_depth
        amp = float(cfg.get("amplitude", {"flat": 0, "sandy": 0.6, "rocky": 3.0, "hilly": 5.0,
                                          "uneven": 2.0, "trench": 2.0}.get(t, 0)))
        if t == "flat":
            h = np.zeros_like(X)
        elif t == "sandy":                                   # gentle undulation + sand ripples
            h = amp * _spectral_noise(X, Y, rng, k_min=0.01, k_max=0.08, beta=3.0)
            ang = rng.uniform(0, np.pi)
            h += 0.12 * np.sin(2 * np.pi * (X * np.cos(ang) + Y * np.sin(ang)) / 1.2)
        elif t == "rocky":                                   # ridged multi-scale noise
            n1 = _spectral_noise(X, Y, rng, k_min=0.02, k_max=0.25, beta=1.6)
            n2 = _spectral_noise(X, Y, rng, k_min=0.2, k_max=0.9, beta=1.2)
            h = amp * (0.7 * (1 - 2 * np.abs(n1)) + 0.3 * n2)
        elif t == "hilly":
            h = amp * _spectral_noise(X, Y, rng, k_min=0.01, k_max=0.06, beta=3.0)
        elif t == "uneven":
            h = amp * _spectral_noise(X, Y, rng, k_min=0.03, k_max=0.4, beta=1.8)
        elif t == "trench":                                  # V/U-shaped valley along a random direction
            ang = rng.uniform(0, np.pi); width = float(cfg.get("width", 8.0)); extra = float(cfg.get("trench_depth", 10.0))
            d = X * np.sin(ang) - Y * np.cos(ang)
            h = -extra * np.exp(-(d / width) ** 2) + amp * _spectral_noise(X, Y, rng, k_min=0.03, k_max=0.3, beta=2.0)
        elif t == "custom":                                  # user height grid (list or .npy path), metres of elevation
            src = cfg["heights"]
            g = np.load(src) if isinstance(src, str) else np.asarray(src, float)
            from scipy.ndimage import zoom
            h = zoom(g, (self.nx / g.shape[0], self.ny / g.shape[1]), order=1)[: self.nx, : self.ny]
        else:
            raise ValueError(f"unknown seabed type {t}; choose from {SEABED_TYPES}")
        return (D - h).astype(np.float64)                    # elevation h raises the seabed (smaller depth)

    # ------------------------------------------------------------------ queries (vectorised)
    def _cell(self, x, y):
        fx = np.clip((x - self.x_min) / self.res, 0, self.nx - 1.000001)
        fy = np.clip((y - self.y_min) / self.res, 0, self.ny - 1.000001)
        i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
        return i, j, fx - i, fy - j

    def depth_at(self, x, y):
        """Seabed depth (NED z of the seabed) at (x, y), bilinear."""
        i, j, a, b = self._cell(np.asarray(x, float), np.asarray(y, float))
        D = self.depth
        return ((1 - a) * (1 - b) * D[i, j] + a * (1 - b) * D[i + 1, j] + (1 - a) * b * D[i, j + 1] + a * b * D[i + 1, j + 1])

    def normal_at(self, x, y):
        """Unit seabed normal in NED pointing into the water (i.e. upward = negative z)."""
        e = self.res
        dzdx = (self.depth_at(x + e, y) - self.depth_at(x - e, y)) / (2 * e)
        dzdy = (self.depth_at(x, y + e) - self.depth_at(x, y - e)) / (2 * e)
        n = np.stack([dzdx, dzdy, -np.ones_like(dzdx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def to_dict(self, max_cells=161):
        """Down-sampled grid for the dashboard (same surface, coarser mesh)."""
        sx = max(1, int(np.ceil(self.nx / max_cells))); sy = max(1, int(np.ceil(self.ny / max_cells)))
        return {"bounds": [self.x_min, self.x_max, self.y_min, self.y_max], "water_depth": self.water_depth,
                "nx": len(self.xs[::sx]), "ny": len(self.ys[::sy]), "xs": self.xs[::sx].round(3).tolist(),
                "ys": self.ys[::sy].round(3).tolist(), "depth": self.depth[::sx, ::sy].round(3).ravel().tolist(),
                "config": self.config}
