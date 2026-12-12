"""Obstacles: spheres (rocks, boulders), oriented boxes (walls, structures, platforms, wreck sections)
and vertical cylinders (pillars). Any obstacle may move (linear oscillation or circular path).

All queries are vectorised over query points; the same shapes are sent to the dashboard, which
renders them (rocks get a visual surface displacement of at most `visual_roughness` x radius)."""
import numpy as np

OBSTACLE_KINDS = ["sphere", "box", "cylinder"]


class Obstacle:
    def __init__(self, kind, position, size, yaw=0.0, motion=None, visual=None, name=None):
        assert kind in OBSTACLE_KINDS, kind
        self.kind, self.p0 = kind, np.asarray(position, float)
        self.size = np.asarray(size if np.ndim(size) else [size], float)   # sphere:[r] box:[lx,ly,lz] cyl:[r,h]
        self.yaw = float(yaw)
        self.motion = motion or None       # {"type":"oscillate","axis":[..],"amplitude":A,"period":T} | {"type":"circle","radius":R,"period":T}
        self.visual = visual or {"sphere": "rock", "box": "structure", "cylinder": "pillar"}[kind]
        self.name = name or kind

    def pose(self, t):
        """Position and velocity (NED) at time t (t may be an array of per-env times)."""
        t = np.asarray(t, float)
        if not self.motion:
            return np.broadcast_to(self.p0, t.shape + (3,)), np.zeros(t.shape + (3,))
        m = self.motion; w = 2 * np.pi / m["period"]
        if m["type"] == "oscillate":
            ax = np.asarray(m["axis"], float); ax = ax / np.linalg.norm(ax)
            s = m["amplitude"] * np.sin(w * t)[..., None]; v = m["amplitude"] * w * np.cos(w * t)[..., None]
            return self.p0 + s * ax, v * ax
        if m["type"] == "circle":
            R = m["radius"]; c = np.cos(w * t); s = np.sin(w * t)
            off = np.stack([R * c, R * s, np.zeros_like(c)], -1); vel = np.stack([-R * w * s, R * w * c, np.zeros_like(c)], -1)
            return self.p0 + off, vel
        raise ValueError(m)

    def to_dict(self):
        return {"kind": self.kind, "position": self.p0.tolist(), "size": self.size.tolist(), "yaw": self.yaw,
                "motion": self.motion, "visual": self.visual, "name": self.name}


def sphere_contacts(ob, pos, P, r):
    """Signed gap between query spheres (centres P (...,3), radius r) and obstacle `ob` at position `pos`
    (broadcastable to P). Returns gap (...) [<0 = penetration] and unit normal from obstacle to point (...,3)."""
    d = P - pos
    if ob.kind == "sphere":
        dist = np.linalg.norm(d, axis=-1)
        n = d / np.maximum(dist, 1e-9)[..., None]
        return dist - ob.size[0] - r, n
    c, s = np.cos(ob.yaw), np.sin(ob.yaw)
    if ob.kind == "box":
        lx = c * d[..., 0] + s * d[..., 1]; ly = -s * d[..., 0] + c * d[..., 1]; lz = d[..., 2]
        loc = np.stack([lx, ly, lz], -1); h = ob.size / 2
        q = np.abs(loc) - h
        outside = np.linalg.norm(np.maximum(q, 0), axis=-1)
        inside = np.minimum(q.max(-1), 0)
        sdf = outside + inside
        # normal: gradient of SDF in local frame
        clamp = np.clip(loc, -h, h)
        nl = np.where((q.max(-1) > 0)[..., None], loc - clamp, 0.0)
        axis = np.argmax(q, -1)
        nin = np.zeros_like(loc); np.put_along_axis(nin, axis[..., None], np.sign(np.take_along_axis(loc, axis[..., None], -1)), -1)
        nl = np.where((q.max(-1) > 0)[..., None], nl, nin)
        nl = nl / np.maximum(np.linalg.norm(nl, axis=-1, keepdims=True), 1e-9)
        n = np.stack([c * nl[..., 0] - s * nl[..., 1], s * nl[..., 0] + c * nl[..., 1], nl[..., 2]], -1)
        return sdf - r, n
    if ob.kind == "cylinder":                              # vertical axis (NED z), centred at pos
        R, H = ob.size[0], ob.size[1]
        rad = np.linalg.norm(d[..., :2], axis=-1); dz = np.abs(d[..., 2]) - H / 2
        qr = rad - R
        outside = np.sqrt(np.maximum(qr, 0) ** 2 + np.maximum(dz, 0) ** 2)
        inside = np.minimum(np.maximum(qr, dz), 0)
        sdf = outside + inside
        nr = d[..., :2] / np.maximum(rad, 1e-9)[..., None]
        side = np.concatenate([nr * np.maximum(qr, 0)[..., None], (np.sign(d[..., 2]) * np.maximum(dz, 0))[..., None]], -1)
        in_n = np.where((qr > dz)[..., None], np.concatenate([nr, np.zeros_like(dz)[..., None]], -1),
                        np.concatenate([np.zeros_like(nr), np.sign(d[..., 2])[..., None]], -1))
        n = np.where((np.maximum(qr, dz) > 0)[..., None], side, in_n)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return sdf - r, n
    raise ValueError(ob.kind)


def ray_distance(ob, pos, O, Dir, max_range):
    """Distance along rays O + t*Dir (unit) to obstacle surface, or max_range if no hit.
    Uses sphere tracing on the exact signed distance functions (robust for all three shapes)."""
    t = np.zeros(O.shape[:-1])
    hit = np.zeros(O.shape[:-1], bool)
    for _ in range(24):
        P = O + t[..., None] * Dir
        g, _ = sphere_contacts(ob, pos, P, 0.0)
        hit |= g < 0.02
        t = np.where(hit, t, t + np.maximum(g, 0.02))
        if (hit | (t > max_range)).all():
            break
    return np.where(hit, np.minimum(t, max_range), max_range)
