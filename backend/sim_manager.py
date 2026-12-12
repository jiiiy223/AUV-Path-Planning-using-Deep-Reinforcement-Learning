"""Simulation orchestrator: owns the authoritative simulation (one AUVTaskEnv with n_envs = 1),
runs it in a background thread at real time x speed, applies each AUV's controller, records
telemetry, and publishes frames to WebSocket subscribers. The frontend never computes physics."""
import copy, os, threading, time
import numpy as np
from aquamarl.world.scenario import load_scenario, validate
from aquamarl.envs.tasks import AUVTaskEnv
from aquamarl.world.world import BEAMS_BODY
from .controllers import pd_autopilot, LoadedPolicy


class SimulationManager:
    def __init__(self, storage, model_dir):
        self.storage = storage
        self.model_dir = model_dir
        self.lock = threading.RLock()
        self.status = "idle"           # idle | running | paused | stopped
        self.speed = 1.0
        self.subscribers = []          # callables(frame)
        self.frames = []
        self.run_id = None
        self.policy = None
        self.frame_hz = 20.0
        self._thread = None
        self._stop = threading.Event()
        self.load("rocky_reef", n_agents=3)

    # ------------------------------------------------------------------ session construction
    def load(self, scenario, n_agents=None, agents=None, control_dt=0.2, task="coverage"):
        self._halt_thread()
        with self.lock:
            if self.run_id:
                self._save_run("aborted")
            self.scenario = scenario if isinstance(scenario, dict) else load_scenario(scenario)
            validate(self.scenario)
            n = len(agents) if agents else (n_agents or 3)
            self.task, self.control_dt = task, control_dt
            self.env = AUVTaskEnv(self.scenario, task=task, n_envs=1, n_agents=n, action_type="continuous",
                                  control_dt=control_dt, episode_seconds=1e9, record_events=True)
            ep = self.env.sample_episodes(1, np.random.default_rng(0))[0]
            if agents:
                ep["starts"] = np.array([a["position"] for a in agents], float)
                ep["yaws"] = np.array([np.radians(a.get("yaw_deg", 0.0)) for a in agents])
                ep["targets"] = np.array([a.get("target", a["position"]) for a in agents], float)
            self.agents = agents or [{"id": f"auv{i}", "position": ep["starts"][i].round(2).tolist(),
                                      "yaw_deg": float(np.degrees(ep["yaws"][i]).round(1)),
                                      "target": ep["targets"][i].round(2).tolist(), "controller": "autopilot"}
                                     for i in range(n)]
            for a in self.agents:
                a.setdefault("controller", "autopilot"); a.setdefault("manual", [0, 0, 0, 0, 0])
            self.episode = ep
            self._reset_env()
            self.status = "idle"
            self._publish(self.frame())

    def _reset_env(self):
        ep = dict(self.episode)
        ep["starts"] = np.array([a["position"] for a in self.agents], float)
        ep["yaws"] = np.array([np.radians(a.get("yaw_deg", 0.0)) for a in self.agents])
        ep["targets"] = np.array([a["target"] for a in self.agents], float)
        self.env.reset([ep])
        self.env.world.events = []
        self.frames = []
        self._last_event = 0

    def rebuild_with_agents(self, agents):
        """Changing the number of AUVs rebuilds the session (each AUV keeps its own config/state)."""
        self.load(self.scenario, agents=agents, control_dt=self.control_dt, task=self.task)

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        with self.lock:
            if self.status == "running":
                return
            if self.status in ("idle", "stopped"):
                if self.status == "stopped":
                    self._reset_env()
                self.run_id = self.storage.start_run(self.scenario["name"], self.env.N,
                                                     {"scenario": self.scenario, "agents": self.agents, "control_dt": self.control_dt})
            self.status = "running"
            if self._thread is None:
                self._stop = threading.Event()
                self._thread = threading.Thread(target=self._loop, args=(self._stop,), daemon=True)
                self._thread.start()

    def pause(self):
        with self.lock:
            if self.status == "running":
                self.status = "paused"

    def resume(self):
        with self.lock:
            if self.status == "paused":
                self.status = "running"

    def stop(self):
        self._halt_thread()
        with self.lock:
            if self.status in ("running", "paused"):
                self.status = "stopped"
                self._save_run("stopped")

    def reset(self):
        self._halt_thread()
        with self.lock:
            was = self.status
            if was in ("running", "paused"):
                self._save_run("reset")
            self._reset_env()
            self.status = "idle"
            self._publish(self.frame())

    def _halt_thread(self):
        """Stop the loop thread (call WITHOUT holding self.lock)."""
        self._stop.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5)
        self._thread = None

    def _save_run(self, status):
        if self.run_id:
            self.storage.finish_run(self.run_id, self.frames, self.env.world.events, status)
            self.run_id = None

    # ------------------------------------------------------------------ control + loop
    def set_policy(self, file):
        if file is None:
            with self.lock:
                self.policy = None
                for a in self.agents:
                    if a["controller"] == "policy":
                        a["controller"] = "autopilot"
            return
        pol = LoadedPolicy(os.path.join(self.model_dir, file))
        if True:
            if pol.task != self.task or pol.n_agents != self.env.N or abs(pol.control_dt - self.control_dt) > 1e-9:
                # the policy defines the task layout it was trained on: rebuild the session to match
                agents = self.agents[: pol.n_agents]
                while len(agents) < pol.n_agents:
                    agents.append(dict(agents[-1], id=f"auv{len(agents)}"))
                self.task, self.control_dt = pol.task, pol.control_dt
                self.load(self.scenario, agents=agents, control_dt=pol.control_dt, task=pol.task)
            with self.lock:
                self.policy = pol
                for a in self.agents:
                    a["controller"] = "policy"

    def _controls(self):
        env = self.env
        N = env.N
        u = np.zeros((N, 5))
        modes = [a["controller"] for a in self.agents]
        if "autopilot" in modes:
            ap = pd_autopilot(env.world, env.targets[0])
        if "policy" in modes and self.policy is not None:
            pu = self.policy.thrust(env._obs())[0]
        for i, m in enumerate(modes):
            if m == "manual":
                u[i] = np.clip(self.agents[i]["manual"], -1, 1)
            elif m == "autopilot":
                u[i] = ap[i]
            elif m == "policy" and self.policy is not None:
                u[i] = pu[i]
        return u

    def step_once(self):
        with self.lock:
            u = self._controls()
            self.env.step(u[None])
            f = self.frame()
            self.frames.append(self._record(f))
        self._publish(f)
        return f

    def _loop(self, stop_ev):
        next_t = time.perf_counter()
        last_pub = 0.0
        while not stop_ev.is_set():
            if self.status != "running":
                time.sleep(0.05); next_t = time.perf_counter(); continue
            with self.lock:
                if stop_ev.is_set():
                    break
                u = self._controls()
                self.env.step(u[None])
                f = self.frame()
                self.frames.append(self._record(f))
            now = time.perf_counter()
            if now - last_pub >= 1.0 / self.frame_hz:
                self._publish(f); last_pub = now
            next_t += self.control_dt / max(self.speed, 1e-3)
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()

    # ------------------------------------------------------------------ telemetry
    def frame(self):
        env, w = self.env, self.env.world
        eta, nu = w.eta[0], w.nu[0]
        q = w.dyn.quaternion().reshape(1, -1, 4)[0]
        vg = w.ground_velocity()[0]
        cur = w.current_at_vehicles()[0]
        sonar = w.sonar()[0]
        links = w.comms.link[0]; age = w.comms.age[0]
        new_events = w.events[self._last_event:]; self._last_event = len(w.events)
        D = np.linalg.norm(eta[:, None, :3] - env.targets[0][None], axis=-1)          # (AUV, target)
        radius = env.hold_radius
        task_targets = [{"index": m, "position": env.targets[0, m].round(3).tolist(), "nearest_auv": int(D[:, m].argmin()),
                         "distance": round(float(D[:, m].min()), 3), "covered": bool(D[:, m].min() < radius)}
                        for m in range(env.M)]
        vehicles = []
        for i, a in enumerate(self.agents):
            # waypoint task: each AUV has its own goal; coverage task: any AUV may take any survey point
            dist = float(D[i, i]) if self.task == "waypoint" else float(D[i].min())
            vehicles.append({
                "id": a["id"], "index": i, "controller": a["controller"],
                "position": eta[i, :3].round(4).tolist(), "euler": eta[i, 3:].round(5).tolist(),
                "quaternion": q[i].round(6).tolist(), "nu": nu[i].round(4).tolist(), "ground_velocity": vg[i].round(4).tolist(),
                "depth": round(float(eta[i, 2]), 3), "altitude": round(float(w.altitude()[0, i]), 3),
                "thrusters": w.dyn.u_cmd.reshape(-1, 5)[i].round(3).tolist(),
                "thruster_output": (w.dyn.y.reshape(-1, 5)[i] / w.params.actuator_gain).round(3).tolist(),
                "contact": {"terrain": bool(w.contact["terrain"][0, i]), "obstacle": int(w.contact["obstacle"][0, i]),
                            "vehicle": int(w.contact["vehicle"][0, i])},
                "collisions": int(w.collision_count[0, i]),
                "target": env.targets[0, i].round(3).tolist(), "distance_to_target": round(dist, 3),
                "nearest_target": int(D[i].argmin()),
                "current": cur[i].round(4).tolist(), "sonar": sonar[i].round(3).tolist()})
        comm = [{"from": int(j), "to": int(i), "age_steps": float(age[i, j])}
                for i in range(env.N) for j in range(env.N) if i != j and np.isfinite(age[i, j]) and age[i, j] <= 5]
        return {"t": round(w.t, 3), "status": self.status, "task_targets": task_targets, "hold_radius": radius, "speed": self.speed, "run_id": self.run_id,
                "scenario": self.scenario["name"], "task": self.task, "control_dt": self.control_dt,
                "vehicles": vehicles, "comm_links": comm, "comm_delivered_now": [[int(j), int(i)] for i, j in zip(*np.nonzero(links))],
                "current_surface": w.current.surface_vector()[0].round(4).tolist(), "events": new_events,
                "obstacle_positions": [o.pose(w.t)[0].round(3).tolist() for o in w.obstacles],
                "policy": os.path.basename(self.policy.path) if self.policy else None, "sonar_beams_body": BEAMS_BODY.tolist()}

    @staticmethod
    def _record(f):
        V = f["vehicles"]
        return {"t": f["t"], "position": [v["position"] for v in V], "euler": [v["euler"] for v in V],
                "nu": [v["nu"] for v in V], "thrusters": [v["thrusters"] for v in V],
                "distance_to_target": [v["distance_to_target"] for v in V], "altitude": [v["altitude"] for v in V]}

    def _publish(self, frame):
        for cb in list(self.subscribers):
            try:
                cb(frame)
            except Exception:
                pass

    def environment(self):
        d = self.env.world.describe()
        d["scenario"] = {k: v for k, v in self.scenario.items() if k not in ("obstacles",)}
        d["vehicle_geometry"] = {"collision_spheres_x": list(self.env.world.params.collision_spheres_x),
                                 "collision_sphere_radius": self.env.world.params.collision_sphere_radius}
        return d
