"""World: B parallel copies of one scenario, each with N Girona500 vehicles.

One authoritative physics loop: Girona500 6-DOF dynamics (aquamarl.dynamics) integrated at
dt = 0.01 s with (1) the ocean current, (2) contact wrenches from a penalty (spring-damper)
contact model against the seabed height-map, obstacles and other vehicles. The same class is used
headless for training (B large, no events) and by the dashboard backend (B = 1, events logged)."""
import numpy as np
from ..dynamics.girona500 import Girona500Batch, euler_to_R
from ..dynamics.params import Girona500Params
from .terrain import Terrain
from .obstacles import Obstacle, sphere_contacts, ray_distance
from .currents import CurrentField
from .comms import AcousticComms
from . import fastsim

CONTACT_K = 2.0e4      # N/m   penalty stiffness  (omega ~ 12 rad/s with ~150 kg: stable at dt = 0.01)
CONTACT_C = 2.4e3      # N s/m penalty damping    (~0.7 critical)

# sonar / range-finder fan in the body frame (unit vectors): 7 horizontal beams + 1 up
_BEAM_ANGLES = np.radians([-90, -60, -30, 0, 30, 60, 90])
BEAMS_BODY = np.concatenate([np.stack([np.cos(_BEAM_ANGLES), np.sin(_BEAM_ANGLES), np.zeros(7)], -1),
                             [[0.0, 0.0, -1.0]]], 0)
SONAR_RANGE = 10.0


class World:
    def __init__(self, scenario, n_envs=1, n_agents=None, params=None, seed=0, record_events=False, use_numba=True):
        self.scn = scenario
        self.B = n_envs
        self.N = n_agents if n_agents is not None else len(scenario.get("vehicles", [])) or 1
        self.params = params or Girona500Params()
        self.dyn = Girona500Batch(self.B * self.N, self.params)
        w = scenario["world"]
        self.terrain = Terrain(w.get("bounds", (-30, 30, -30, 30)), w.get("water_depth", 25.0),
                               w.get("resolution", 0.5), w.get("seabed", {"type": "flat"}))
        self.obstacles = [Obstacle(**self._settle(o)) for o in scenario.get("obstacles", [])]
        self.current = CurrentField(self.B, scenario.get("current", {}), seed=seed + 1)
        self.comms = AcousticComms(self.B, self.N, scenario.get("comms", {}), seed=seed + 2)
        self.rng = np.random.default_rng(seed)
        self.record_events = record_events
        S = len(self.params.collision_spheres_x)
        self.sph_x = np.array(self.params.collision_spheres_x)
        self.sph_r = self.params.collision_sphere_radius
        self.S = S
        self.t = 0.0
        self.contact = {"terrain": np.zeros((self.B, self.N), bool), "obstacle": np.full((self.B, self.N), -1),
                        "vehicle": np.full((self.B, self.N), -1)}
        self.events = []
        self.collision_count = np.zeros((self.B, self.N), int)
        self._cur = np.zeros((self.B, self.N, 3))
        self.use_numba = use_numba and fastsim.HAVE_NUMBA
        self._pack_static()

    def _pack_static(self):
        P = self.params
        kinds = {"sphere": 0, "box": 1, "cylinder": 2}; mot = {None: 0, "oscillate": 1, "circle": 2}
        O = len(self.obstacles)
        self._o = dict(okind=np.array([kinds[o.kind] for o in self.obstacles], np.int64),
                       op0=np.array([o.p0 for o in self.obstacles], float).reshape(O, 3),
                       osize=np.array([np.pad(o.size, (0, 3 - len(o.size))) for o in self.obstacles], float).reshape(O, 3),
                       oyaw=np.array([o.yaw for o in self.obstacles], float),
                       omot=np.array([mot[o.motion["type"] if o.motion else None] for o in self.obstacles], np.int64),
                       oaxis=np.array([o.motion.get("axis", [1, 0, 0]) if o.motion else [1, 0, 0] for o in self.obstacles], float).reshape(O, 3),
                       oamp=np.array([(o.motion.get("amplitude", o.motion.get("radius", 0.0)) if o.motion else 0.0) for o in self.obstacles], float),
                       operiod=np.array([o.motion["period"] if o.motion else 1.0 for o in self.obstacles], float))
        self._p = dict(M=self.dyn.M, IM=self.dyn.IM, lin=self.dyn.lin, quad=self.dyn.quad, W=float(self.dyn.W), zg=float(self.dyn.zg),
                       buoy_r=float(P.buoyancy_radius), rho=float(P.water_density), g=float(P.gravity),
                       ctf=float(P.thrust_coeff_fwd), ctb=float(P.thrust_coeff_bwd), gain=float(P.actuator_gain),
                       tau=float(P.actuator_tau), dv=float(P.dv), dh=float(P.dh))
        T = self.terrain
        self._g = dict(grid=np.ascontiguousarray(T.depth), x0=T.x_min, y0=T.y_min, res=T.res)

    def _settle(self, o):
        """Obstacles with "on_seabed": true are placed so they rest on (partly embedded in) the seabed."""
        o = dict(o)
        if o.pop("on_seabed", False):
            x, y = o["position"][:2]
            # lowest seabed point under the footprint keeps the object from floating
            sz = o["size"]; ext = sz[0] if o["kind"] != "box" else 0.5 * max(sz[0], sz[1])
            xs = x + np.array([0, ext, -ext, 0, 0]) * 0.8; ys = y + np.array([0, 0, 0, ext, -ext]) * 0.8
            sea = float(self.terrain.depth_at(xs, ys).max())
            if o["kind"] == "sphere":
                z = sea - 0.6 * sz[0]
            elif o["kind"] == "box":
                z = sea - 0.4 * sz[2]
            else:
                z = sea - 0.5 * sz[1] + 0.3
            o["position"] = [x, y, round(z, 3)]
        return o

    # ------------------------------------------------------------------ state accessors (B,N,...)
    @property
    def eta(self):
        return self.dyn.eta.reshape(self.B, self.N, 6)

    @property
    def nu(self):
        return self.dyn.nu.reshape(self.B, self.N, 6)

    @property
    def pos(self):
        return self.eta[..., :3]

    def rotation(self):
        return self.dyn.rotation().reshape(self.B, self.N, 3, 3)

    def ground_velocity(self):
        return self.dyn.ground_velocity_ned(self._cur.reshape(-1, 3)).reshape(self.B, self.N, 3)

    def seabed_depth_under(self):
        p = self.pos
        return self.terrain.depth_at(p[..., 0], p[..., 1])

    def altitude(self):
        return self.seabed_depth_under() - self.pos[..., 2]

    def current_at_vehicles(self):
        return self._cur

    # ------------------------------------------------------------------ reset
    def reset(self, eta0, idx=None):
        """eta0: (B,N,6) initial poses (NED + Euler). Velocities start at zero."""
        self.dyn.reset(eta=np.asarray(eta0, float).reshape(-1, 6))
        self.current.reset()
        self.comms.reset()
        self.t = 0.0
        self.collision_count[:] = 0
        for k in self.contact:
            self.contact[k][:] = False if k == "terrain" else -1
        self._cur = self.current.at(self.pos[..., 2], self.seabed_depth_under())
        self.comms.step(self.pos, self.ground_velocity())

    # ------------------------------------------------------------------ contact model
    def _broadphase(self, control_dt):
        """Per-obstacle lists of flat vehicle indices that could touch it during the next control
        step (exact signed distance at the vehicle centre vs. reach), plus terrain / vehicle sets."""
        reach = np.abs(self.sph_x).max() + self.sph_r + 1.6 * control_dt + 0.3
        K = self.B * self.N
        P = self.pos.reshape(K, 3)
        env_of = np.repeat(np.arange(self.B), self.N)
        cands = []
        for oi, ob in enumerate(self.obstacles):
            op, ov = ob.pose(np.full(self.B, self.t))
            extra = np.linalg.norm(ov, axis=-1)[env_of] * control_dt
            gap, _ = sphere_contacts(ob, op[env_of], P, 0.0)
            idx = np.nonzero(gap < reach + extra)[0]
            if len(idx):
                cands.append((oi, idx))
        ground = np.nonzero(self.altitude().reshape(K) < reach)[0]
        venv = np.zeros(0, int)
        if self.N > 1:
            dv = np.linalg.norm(self.pos[:, :, None] - self.pos[:, None], axis=-1) + np.eye(self.N) * 1e9
            venv = np.nonzero((dv < 2 * reach).any((1, 2)))[0]
        return cands, ground, venv

    def _contact_wrench(self, cands, ground, venv):
        B, N, S, r = self.B, self.N, self.S, self.sph_r
        K = B * N
        R = euler_to_R(self.dyn.eta[:, 3], self.dyn.eta[:, 4], self.dyn.eta[:, 5])      # (K,3,3)
        C = self.dyn.eta[:, None, :3] + R[:, None, :, 0] * self.sph_x[None, :, None]     # (K,S,3)
        V = (np.einsum("kij,kj->ki", R, self.dyn.nu[:, :3]) + self._cur.reshape(-1, 3))[:, None, :]
        F = np.zeros((K, S, 3))
        hit_t = np.zeros(K, bool); hit_o = np.full(K, -1); hit_v = np.full(K, -1)
        if len(ground):
            Cg = C[ground]
            sea = self.terrain.depth_at(Cg[..., 0], Cg[..., 1])
            n = self.terrain.normal_at(Cg[..., 0], Cg[..., 1])
            pen = (Cg[..., 2] + r - sea) * np.abs(n[..., 2])
            vn = (V[ground] * n).sum(-1)
            f = np.where(pen > 0, np.maximum(CONTACT_K * pen - CONTACT_C * vn, 0), 0)
            F[ground] += f[..., None] * n
            hit_t[ground] = (pen > 0).any(-1)
        for oi, idx in cands:
            ob = self.obstacles[oi]
            op, ov = ob.pose(np.full(B, self.t))
            e = idx // N
            gap, n = sphere_contacts(ob, op[e][:, None, :], C[idx], r)
            vn = ((V[idx] - ov[e][:, None, :]) * n).sum(-1)
            pen = -gap
            f = np.where(pen > 0, np.maximum(CONTACT_K * pen - CONTACT_C * vn, 0), 0)
            F[idx] += f[..., None] * n
            hit_o[idx] = np.where((pen > 0).any(-1), oi, hit_o[idx])
        if len(venv):
            Ce = C.reshape(B, N, S, 3)[venv]; Ve = V.reshape(B, N, 1, 3)[venv]
            d = Ce[:, :, :, None, None, :] - Ce[:, None, None, :, :, :]          # (E,N,S,N,S,3)
            dist = np.sqrt((d ** 2).sum(-1))
            self_mask = np.eye(N, dtype=bool)[None, :, None, :, None]
            pen = np.where(self_mask, -1, 2 * r - dist)
            n = d / np.maximum(dist, 1e-9)[..., None]
            vn = ((Ve[:, :, :, None, None, :] - Ve[:, None, None, :, :, :]) * n).sum(-1)
            f = np.where(pen > 0, np.maximum(CONTACT_K * pen - CONTACT_C * vn, 0), 0)
            Fv = np.zeros((B, N, S, 3)); Fv[venv] = (f[..., None] * n).sum((3, 4))
            F += Fv.reshape(K, S, 3)
            pair = (pen > 0).any((2, 4))
            hv = np.full((B, N), -1); hv[venv] = np.where(pair.any(-1), pair.argmax(-1), -1)
            hit_v = hv.reshape(K)
        fb = np.einsum("kji,ksj->ksi", R, F)                                  # R^T F (body frame)
        tq = np.zeros_like(fb)                                                # r_s x f_b with r_s = (x_s,0,0)
        tq[..., 1] = -self.sph_x[None, :] * fb[..., 2]
        tq[..., 2] = self.sph_x[None, :] * fb[..., 1]
        W = np.concatenate([fb.sum(1), tq.sum(1)], -1)
        return W, hit_t.reshape(B, N), hit_o.reshape(B, N), hit_v.reshape(B, N)

    # ------------------------------------------------------------------ main step
    def step(self, u, control_dt=0.1):
        """Apply thruster commands u (B,N,5) for one control period."""
        n_sub = max(1, int(round(control_dt / self.params.dt)))
        if self.use_numba:
            return self._step_numba(u, control_dt, n_sub)
        cands, ground, venv = self._broadphase(control_dt)
        any_contact = bool(cands) or len(ground) > 0 or len(venv) > 0
        u = np.asarray(u, float).reshape(self.B * self.N, 5)
        prev = {k: v.copy() for k, v in self.contact.items()}
        acc_t = np.zeros((self.B, self.N), bool); acc_o = np.full((self.B, self.N), -1); acc_v = np.full((self.B, self.N), -1)
        cur = self._cur.reshape(-1, 3)
        for _ in range(n_sub):
            W = None
            if any_contact:
                W, ht, ho, hv = self._contact_wrench(cands, ground, venv)
                acc_t |= ht; acc_o = np.where(ho >= 0, ho, acc_o); acc_v = np.where(hv >= 0, hv, acc_v)
            self.dyn.step(u, cur, W)
            self.t += self.params.dt
        return self._finish_step(control_dt, prev, acc_t, acc_o, acc_v)

    def _step_numba(self, u, control_dt, n_sub):
        K = self.B * self.N
        u = np.ascontiguousarray(np.asarray(u, float).reshape(K, 5))
        prev = {k: v.copy() for k, v in self.contact.items()}
        ht = np.zeros(K, np.bool_); ho = np.full(K, -1, np.int64); hv = np.full(K, -1, np.int64)
        ext = np.zeros((K, 6))
        d = self.dyn
        self.t = fastsim.integrate(d.eta, d.nu, d.y, u, np.ascontiguousarray(self._cur.reshape(K, 3)), n_sub,
                                   float(self.params.dt), float(self.t), self.N, **self._p, **self._g, **self._o,
                                   sph_x=self.sph_x.astype(float), sph_r=float(self.sph_r), kc=CONTACT_K, cc=CONTACT_C,
                                   hit_t=ht, hit_o=ho, hit_v=hv, tau_ext_out=ext)
        d.u_cmd = np.clip(u, -1, 1); d.tau_ext = ext; d.tau_thr = d.thruster_wrench(d.y)
        acc_t, acc_o, acc_v = ht.reshape(self.B, self.N), ho.reshape(self.B, self.N), hv.reshape(self.B, self.N)
        return self._finish_step(control_dt, prev, acc_t, acc_o, acc_v)

    def _finish_step(self, control_dt, prev, acc_t, acc_o, acc_v):
        self.current.advance(control_dt)
        self._cur = self.current.at(self.pos[..., 2], self.seabed_depth_under())
        self.contact = {"terrain": acc_t, "obstacle": acc_o, "vehicle": acc_v}
        new = (acc_t & ~prev["terrain"]) | ((acc_o >= 0) & (prev["obstacle"] < 0)) | ((acc_v >= 0) & (prev["vehicle"] < 0))
        self.collision_count += new
        if self.record_events and new.any():
            for b, i in zip(*np.nonzero(new)):
                kind = "terrain" if acc_t[b, i] else "obstacle" if acc_o[b, i] >= 0 else "vehicle"
                other = None if kind == "terrain" else int(acc_o[b, i] if kind == "obstacle" else acc_v[b, i])
                self.events.append({"t": round(self.t, 3), "env": int(b), "agent": int(i), "type": kind, "other": other,
                                    "position": self.pos[b, i].round(3).tolist()})
        self.comms.step(self.pos, self.ground_velocity())
        return new

    # ------------------------------------------------------------------ sensing
    def sonar(self):
        """Ranges (B,N,8) along BEAMS_BODY (7 horizontal fan + up), clipped to SONAR_RANGE; includes
        terrain, obstacles, the sea surface and other vehicles (as their collision spheres)."""
        B, N = self.B, self.N
        if self.use_numba:
            O = len(self.obstacles)
            opos = np.array([ob.pose(self.t)[0] for ob in self.obstacles], float).reshape(O, 3)
            out = np.zeros((B * N, len(BEAMS_BODY)))
            fastsim.sonar(self.dyn.eta, BEAMS_BODY, SONAR_RANGE, N, self._g["grid"], self._g["x0"], self._g["y0"], self._g["res"],
                          self._o["okind"], opos, self._o["osize"], self._o["oyaw"], self.sph_r + 0.35, out)
            return out.reshape(B, N, -1)
        R = self.rotation()
        D = np.einsum("bnij,kj->bnki", R, BEAMS_BODY)                           # (B,N,K,3) world dirs
        O = np.broadcast_to(self.pos[:, :, None, :], D.shape)
        rng_ = np.full(D.shape[:-1], SONAR_RANGE)
        # terrain + surface by marching
        ts = np.linspace(0.25, SONAR_RANGE, 40)
        P = O[..., None, :] + ts[:, None] * D[..., None, :]                     # (B,N,K,T,3)
        below = P[..., 2] >= self.terrain.depth_at(P[..., 0], P[..., 1])
        above = P[..., 2] <= 0.0
        hit = below | above
        first = np.where(hit.any(-1), ts[np.argmax(hit, -1)], SONAR_RANGE)
        rng_ = np.minimum(rng_, first)
        Pf = self.pos.reshape(-1, 3); env_of = np.repeat(np.arange(B), N)
        Of, Df, rf = O.reshape(B * N, -1, 3), D.reshape(B * N, -1, 3), rng_.reshape(B * N, -1)
        for ob in self.obstacles:
            op, _ = ob.pose(np.full(B, self.t))
            gap, _ = sphere_contacts(ob, op[env_of], Pf, 0.0)
            idx = np.nonzero(gap < SONAR_RANGE)[0]
            if len(idx):
                rf[idx] = np.minimum(rf[idx], ray_distance(ob, op[env_of[idx]][:, None, :], Of[idx], Df[idx], SONAR_RANGE))
        rng_ = rf.reshape(B, N, -1)
        if N > 1:                                                               # other vehicles as spheres
            rel = self.pos[:, None, :, :] - self.pos[:, :, None, :]                 # (B,i,j,3)
            proj = np.einsum("bikd,bijd->bikj", D, rel)
            perp2 = (rel ** 2).sum(-1)[:, :, None, :] - proj ** 2
            rr = self.sph_r + 0.35
            tt = proj - np.sqrt(np.maximum(rr ** 2 - perp2, 0))
            ok = (perp2 < rr ** 2) & (proj > 0) & ~np.eye(N, dtype=bool)[:, None, :]
            rng_ = np.minimum(rng_, np.where(ok, np.maximum(tt, 0), SONAR_RANGE).min(-1))
        return rng_

    # ------------------------------------------------------------------ helpers
    def free_point(self, rng, region, clearance=1.2, min_altitude=1.5, min_depth=1.5, avoid=(), avoid_dist=1.5, tries=500):
        """Random point in region [[x0,x1],[y0,y1],[z0,z1]] that is clear of obstacles/seabed/given points."""
        region = np.asarray(region, float)
        for _ in range(tries):
            p = rng.uniform(region[:, 0], region[:, 1])
            sea = self.terrain.depth_at(p[0], p[1])
            if p[2] < min_depth or sea - p[2] < min_altitude:
                continue
            if any(sphere_contacts(ob, ob.pose(0.0)[0], p, clearance)[0] < 0 for ob in self.obstacles):
                continue
            if any(np.linalg.norm(p - a) < avoid_dist for a in avoid):
                continue
            return p
        raise RuntimeError("could not find a free point; enlarge the region or reduce obstacles")

    def describe(self):
        return {"name": self.scn.get("name"), "terrain": self.terrain.to_dict(),
                "obstacles": [o.to_dict() for o in self.obstacles], "current": self.scn.get("current", {}),
                "comms": self.comms.stats(), "n_agents": self.N}
