"""Vectorised RL tasks on top of the authoritative World (B parallel episodes x N AUVs).

Tasks
  * "waypoint": every AUV must reach and hold its own goal (single-agent study = N = 1).
  * "coverage": N AUVs must split up over N survey points and hold there (MARL study).
Both run on any scenario (terrain, obstacles, currents, acoustic comms) with the full 6-DOF
Girona500 model and real contacts. Observations use only on-board sensing (DVL, IMU, depth,
altitude, sonar fan) plus what arrives over the acoustic modem."""
import itertools
import numpy as np
from ..world.world import World, BEAMS_BODY, SONAR_RANGE


def build_discrete_actions():
    acts = [[0, 0, 0, 0, 0]]
    for k in (1.0, 0.5):
        acts += [[-k, -k, 0, 0, 0], [k, k, 0, 0, 0],       # surge fwd / back
                 [0, 0, 0, 0, k], [0, 0, 0, 0, -k],       # sway stbd / port
                 [0, 0, -k, -k, 0], [0, 0, k, k, 0]]      # heave down / up
    acts += [[-0.5, 0.5, 0, 0, 0], [0.5, -0.5, 0, 0, 0]]  # yaw stbd / port
    return np.array(acts, dtype=np.float64)


DISCRETE_ACTIONS = build_discrete_actions()
N_DISCRETE = len(DISCRETE_ACTIONS)
POS_SCALE = 5.0


class AUVTaskEnv:
    def __init__(self, scenario, task="coverage", n_envs=16, n_agents=3, action_type="discrete",
                 control_dt=0.2, episode_seconds=20.0, hold_radius=None, safe_dist=2.0,
                 obs_noise=0.0, comms=None, current=None, seed=0, record_events=False):
        scn = dict(scenario)
        if comms is not None:
            scn["comms"] = {**scn.get("comms", {}), **comms}
        if current is not None:
            scn["current"] = {**scn.get("current", {}), **current}
        self.scn = scn
        self.task = task
        self.B, self.N = n_envs, n_agents
        self.M = n_agents
        self.world = World(scn, n_envs, n_agents, seed=seed, record_events=record_events)
        self.action_type = action_type
        self.dt = control_dt
        self.T = int(round(episode_seconds / control_dt))
        self.hold_radius = hold_radius if hold_radius is not None else (0.25 if task == "waypoint" else 0.5)
        self.safe_dist = safe_dist
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng(seed)
        self.region = np.asarray(scn["task_region"], float)
        self.spawn = np.asarray(scn["spawn_region"], float)
        self.center = self.region.mean(1)
        self.water_depth = self.world.terrain.water_depth
        self.perms = np.array(list(itertools.permutations(range(self.N)))) if self.N <= 6 else None
        self.obs_dim = 25 + 4 * self.M + 8 * (self.N - 1) + (self.N if self.N > 1 else 0)
        self.state_dim = 13 * self.N + 3 * self.M + 3
        self.n_actions = N_DISCRETE

    # ------------------------------------------------------------------ episodes
    def sample_episodes(self, n, rng=None):
        rng = self.rng if rng is None else rng
        w, out = self.world, []
        ccfg = self.world.current.cfg
        sp = ccfg.get("speed_range", [ccfg.get("speed", 0.0)] * 2)
        fixed_heading = None if ccfg.get("random_heading", False) else np.radians(ccfg.get("heading_deg", 0.0))
        for _ in range(n):
            for attempt in range(200):          # resample the whole group if a placement gets stuck
                try:
                    starts = []
                    for _ in range(self.N):
                        starts.append(w.free_point(rng, self.spawn, clearance=1.0, avoid=starts, avoid_dist=1.8, tries=60))
                    goals = []
                    for _ in range(self.M):
                        goals.append(w.free_point(rng, self.region, clearance=1.5, avoid=goals + starts, avoid_dist=1.8, tries=200))
                    break
                except RuntimeError:
                    if attempt == 199:
                        raise
            out.append({"starts": np.array(starts), "yaws": rng.uniform(-np.pi, np.pi, self.N),
                        "targets": np.array(goals), "current_speed": rng.uniform(*sp),
                        "current_heading": rng.uniform(-np.pi, np.pi) if fixed_heading is None else fixed_heading,
                        "seed": int(rng.integers(2 ** 31))})
        return out

    def reset(self, episodes=None):
        if episodes is None:
            episodes = self.sample_episodes(self.B)
        assert len(episodes) == self.B
        eta = np.zeros((self.B, self.N, 6))
        eta[..., :3] = np.stack([e["starts"] for e in episodes])
        eta[..., 5] = np.stack([e["yaws"] for e in episodes])
        self.targets = np.stack([e["targets"] for e in episodes]).astype(float)
        if all("seed" in e for e in episodes):      # reproducible stochastic parts (turbulence, packet loss, noise)
            seeds = [e["seed"] for e in episodes]
            self.world.current.rng = np.random.default_rng(seeds + [1])
            self.world.comms.rng = np.random.default_rng(seeds + [2])
            self.noise_rng = np.random.default_rng(seeds + [3])
        else:
            self.noise_rng = self.rng
        self.world.reset(eta)
        self.world.current.reset(speed=np.array([e["current_speed"] for e in episodes]),
                                 heading=np.array([e["current_heading"] for e in episodes]))
        self.world._cur = self.world.current.at(self.world.pos[..., 2], self.world.seabed_depth_under())
        self.t = 0
        self.last_u = np.zeros((self.B, self.N, 5))
        self.phi = self._potential()
        return self._obs(), self._state()

    # ------------------------------------------------------------------ geometry helpers
    def _dist_matrix(self):
        return np.linalg.norm(self.world.pos[:, :, None, :] - self.targets[:, None, :, :], axis=-1)   # (B,N,M)

    def _assignment_cost(self, d):
        if self.perms is not None:
            return d[:, np.arange(self.N)[None, :], self.perms].sum(-1).min(-1)
        from scipy.optimize import linear_sum_assignment
        return np.array([d[b][linear_sum_assignment(d[b])].sum() for b in range(self.B)])

    def _potential(self):
        d = self._dist_matrix()
        if self.task == "waypoint":
            return -np.diagonal(d, axis1=1, axis2=2)          # (B,N) own goal i
        return -self._assignment_cost(d)                     # (B,)

    # ------------------------------------------------------------------ step
    def step(self, actions):
        if self.action_type == "discrete":
            u = DISCRETE_ACTIONS[np.asarray(actions, int)]
        else:
            u = np.clip(np.asarray(actions, float).reshape(self.B, self.N, 5), -1, 1)
        new_contacts = self.world.step(u, self.dt)
        self.last_u = u
        self.t += 1
        w = self.world
        in_contact = w.contact["terrain"] | (w.contact["obstacle"] >= 0) | (w.contact["vehicle"] >= 0)
        d = self._dist_matrix()
        effort = (u ** 2).sum(-1)                                                    # (B,N)
        info = {"new_contacts": new_contacts, "in_contact": in_contact, "energy": np.abs(u).sum(-1)}
        if self.task == "waypoint":
            own = np.diagonal(d, axis1=1, axis2=2)                                   # (B,N)
            phi = -own
            hold = np.clip(1 - own / self.hold_radius, 0, None)
            r = 10 * (phi - self.phi) + 2 * hold - 0.05 * own - 0.01 * effort - 1.0 * in_contact - 5.0 * new_contacts
            reward = r.mean(1) if self.N > 1 else r[:, 0]
            info.update(dist=own, covered=own < self.hold_radius, agent_reward=r)
        else:
            mind = d.min(1)                                                          # (B,M)
            phi = -self._assignment_cost(d)
            hold = np.clip(1 - mind / self.hold_radius, 0, None).sum(-1) / self.M
            pd = np.linalg.norm(w.pos[:, :, None] - w.pos[:, None], axis=-1) + np.eye(self.N) * 1e3
            prox = np.clip(1 - pd / self.safe_dist, 0, None).sum((1, 2)) / 2
            reward = (5 * (phi - self.phi) + 2 * hold + 0.02 * phi - 1.0 * prox
                      - 1.0 * in_contact.sum(1) - 5.0 * new_contacts.sum(1) - 0.005 * effort.sum(1))
            info.update(min_dist=mind, covered=mind < self.hold_radius, min_pair=pd.min((1, 2)) if self.N > 1 else np.full(self.B, np.inf))
        self.phi = phi
        done = self.t >= self.T
        return self._obs(), self._state(), reward.astype(np.float32), done, info

    # ------------------------------------------------------------------ observations
    def _to_body(self, v, R):
        return np.einsum("bnji,bn...j->bn...i", R, v)

    def _obs(self):
        w, B, N, M = self.world, self.B, self.N, self.M
        R = w.rotation()
        eta, nu = w.eta, w.nu
        vg_b = self._to_body(w.ground_velocity(), R)                                   # DVL
        alt = np.clip(w.altitude(), 0, 10) / 10
        own = np.concatenate([vg_b / 1.5, nu[..., 3:], np.sin(eta[..., 3:5]), np.cos(eta[..., 3:5]),
                              (eta[..., 2] / self.water_depth)[..., None], alt[..., None],
                              w.dyn.y.reshape(B, N, 5) / w.params.actuator_gain], -1)  # 17
        sonar = w.sonar() / SONAR_RANGE                                                 # 8
        # targets sorted by own distance, + nearest teammate distance as known over comms
        rel = self.targets[:, None, :, :] - w.pos[:, :, None, :]                        # (B,N,M,3)
        dist = np.linalg.norm(rel, axis=-1)
        order = np.argsort(dist, -1)
        rel_s = np.take_along_axis(rel, order[..., None], 2)
        known = w.comms.known[..., :3]                                                  # (B,i,j,3)
        valid = np.isfinite(w.comms.age) & ~np.eye(N, dtype=bool)[None]
        mate_t = np.linalg.norm(known[:, :, :, None, :] - self.targets[:, None, None, :, :], axis=-1)   # (B,i,j,M)
        mate_t = np.where(valid[..., None], mate_t, 4 * POS_SCALE).min(2)              # (B,i,M)
        mate_t = np.take_along_axis(mate_t, order, 2)
        tgt = np.concatenate([self._to_body(rel_s, R) / POS_SCALE,
                              np.minimum(mate_t, 4 * POS_SCALE)[..., None] / POS_SCALE], -1).reshape(B, N, 4 * M)
        parts = [own, sonar, tgt]
        if N > 1:
            relm = known - w.pos[:, :, None, :]                                         # (B,i,j,3)
            relv = w.comms.known[..., 3:] - w.ground_velocity()[:, :, None, :]
            dm = np.where(valid, np.linalg.norm(relm, axis=-1), np.inf)
            o2 = np.argsort(dm, -1)[..., : N - 1]
            relm = np.take_along_axis(relm, o2[..., None], 2); relv = np.take_along_axis(relv, o2[..., None], 2)
            val = np.take_along_axis(valid, o2, 2)
            age = np.clip(np.take_along_axis(np.where(valid, w.comms.age, 1e3), o2, 2) * self.dt / 5.0, 0, 1)
            mates = np.concatenate([self._to_body(relm, R) / POS_SCALE, self._to_body(relv, R) / 1.5,
                                    age[..., None], val[..., None].astype(float)], -1) * val[..., None]
            parts += [mates.reshape(B, N, 8 * (N - 1)), np.broadcast_to(np.eye(N), (B, N, N))]
        o = np.concatenate(parts, -1)
        if self.obs_noise > 0:
            o = o + self.noise_rng.normal(0, self.obs_noise, o.shape)
        return o.astype(np.float32)

    def _state(self):
        w = self.world
        eta, nu = w.eta, w.nu
        per = np.concatenate([(eta[..., :3] - self.center) / POS_SCALE, np.sin(eta[..., 5:6]), np.cos(eta[..., 5:6]),
                              eta[..., 3:5], nu[..., :3] / 1.5, nu[..., 3:]], -1).reshape(self.B, -1)
        return np.concatenate([per, ((self.targets - self.center) / POS_SCALE).reshape(self.B, -1),
                               w.current.surface_vector() / 0.3], -1).astype(np.float32)
