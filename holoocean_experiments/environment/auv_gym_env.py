"""
AUVNavigationEnv - HoloOcean AUV navigation with a (virtual) distance sensor.

Observation (21 values, independent of the number of obstacles):
    3  unit vector from the AUV to the goal
    1  distance to goal / 25
    3  AUV velocity / 2
   14  range-sensor readings: distance to the nearest obstacle along 14 world-frame
       directions (+-X, +-Y, +-Z and the 8 diagonals), encoded as 1 - d / 10 m
       (1.0 = touching, 0.0 = nothing within 10 m)

The range sensor is computed from the obstacle boxes (exact ray-box intersection),
so the policy never sees obstacle coordinates - only what a range sensor would see.
Obstacle layouts are randomised every episode (layout="random") and always verified
to contain a collision-free route to the goal. layout="fixed" uses the hand-made
12-obstacle scene (centre obstacle blocks the straight path).

DYNAMIC MODE (dynamic=True): some obstacles move (constant velocity, bouncing inside the arena),
and a constant horizontal ocean current pushes the AUV (emulated as a thruster bias). The
observation then also contains the previous range reading (35 values) so the network can see
whether an obstacle is approaching. Moving obstacles are drawn as orange wire-frame boxes
(HoloOcean props cannot be moved), but sensing and collisions always use their true positions.
The current is NOT given to the agent; it can only feel it through its velocity.

NOTE: the 14 rays are in the WORLD frame and the thruster actions are world-axis
moves at the tested initial orientation (same assumption as before).
"""
import subprocess
import sys
import time
from collections import deque

import gymnasium as gym
import holoocean
import numpy as np


class AUVNavigationEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    # ------------------------------------------------------------------
    # HAND-MADE FIXED SCENE (offsets from the AUV start, metres)
    # ------------------------------------------------------------------
    FIXED_OFFSETS = [
        [4.0, -8.5, -2.5],
        [4.0, -4.5,  2.5],
        [4.0,  4.5, -2.5],
        [4.0,  8.5,  2.5],

        [10.0, -8.0,  2.5],
        [10.0,  0.0,  0.0],   # centre obstacle on the direct path
        [10.0,  0.0,  3.0],   # second obstacle 3 m above it
        [10.0,  8.0, -2.5],

        [16.0, -8.5, -2.5],
        [16.0, -4.5,  2.5],
        [16.0,  4.5, -2.5],
        [16.0,  8.5,  2.5],
    ]

    FIXED_SCALES = [
        [1.5, 1.5, 1.5], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5],
        [1.5, 1.5, 1.5], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [1.5, 1.5, 1.5],
        [1.5, 1.5, 1.5], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5], [1.5, 1.5, 1.5],
    ]

    def __init__(self, show_viewport=True, real_time=False,
                 layout="random", blocker_probability=0.5,
                 range_noise_std=0.0, dropout_prob=0.0,
                 dynamic=False, moving_obstacles=3, max_obstacle_speed=0.5, current_max=0.1):

        super().__init__()

        if layout not in ("random", "fixed"):
            raise ValueError("layout must be 'random' or 'fixed'")

        # real_time=False -> simulator runs as fast as it can; show_viewport=False -> no window
        self.show_viewport = show_viewport
        self.real_time = real_time

        self.layout = layout

        # Dynamic mode
        self.dynamic = dynamic
        self.num_moving = moving_obstacles          # how many obstacles move
        self.max_obstacle_speed = max_obstacle_speed  # m/s (speeds are drawn from 0.2 .. this)
        self.current_max = current_max              # max current speed in m/s (random per episode)
        self.ticks_per_sec = 30.0

        # Simulator start-up robustness (HoloOcean sometimes times out waiting for the engine)
        self.launch_retries = 3          # attempts per reset
        self.launch_retry_wait = 10.0    # seconds to wait before retrying
        self.relaunch_delay = 3.0        # seconds after closing the old simulator
        self.thrust_per_mps = 5.0 / 0.3             # thruster units per m/s (from the +-5 -> ~0.3 m/s test)
        self.dyn_lo = np.array([3.0, -9.5, -3.8])   # moving obstacles bounce inside this box
        self.dyn_hi = np.array([17.0, 9.5, 3.8])    # (relative to the AUV start)
        self.ray_history = dynamic                  # add previous range reading to the observation
        # Optional sensor imperfections (0 = perfect sensor). Typical: 0.15 m noise, 2% dropout.
        self.range_noise_std = range_noise_std   # Gaussian noise on every ray reading (metres)
        self.dropout_prob = dropout_prob         # chance a ray misses (reads 'nothing in range')
        self.blocker_probability = blocker_probability   # chance the centreline is blocked

        self.scenario = "PierHarbor-Hovering"
        self.agent_name = "auv0"

        # Episode settings
        self.max_steps = 500
        self.action_repeat = 30
        self.goal_threshold = 1.0
        self.goal_offset = np.array([20.0, 0.0, 0.0], dtype=np.float32)

        # --------------------------------------------------
        # RANGE SENSOR (14 world-frame rays)
        # --------------------------------------------------
        axes = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
        diagonals = [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        diagonals = np.array(diagonals, dtype=np.float64) / np.sqrt(3.0)
        self.ray_directions = np.vstack([np.array(axes, dtype=np.float64), diagonals])
        self.num_rays = len(self.ray_directions)
        self.sensor_range = 10.0

        # --------------------------------------------------
        # SAFETY / REWARD SETTINGS
        # --------------------------------------------------
        self.collision_distance = 0.5      # AUV centre closer than this to a box surface = collision
        self.safety_distance = 2.0         # small penalty ramp between 2.0 m and 0.5 m
        self.proximity_penalty_scale = 1.0 # max extra penalty per step (at 0.5 m)
        self.out_of_bounds_penalty = 50.0

        # Arena (relative to start). Leaving it ends the episode.
        self.arena_min = np.array([-4.0, -14.0, -7.0], dtype=np.float32)
        self.arena_max = np.array([26.0,  14.0,  7.0], dtype=np.float32)

        # --------------------------------------------------
        # RANDOM LAYOUT SETTINGS
        # --------------------------------------------------
        self.min_obstacles = 6
        self.max_obstacles = 10
        self.min_centre_spacing = 3.5
        self.start_goal_clearance = 3.0    # box surfaces at least this far from start and goal
        self.route_clearance = 1.0         # a route must keep >= 1 m from every box surface
        self.max_layout_attempts = 100

        self._build_route_grid()

        # --------------------------------------------------
        # ACTIONS / OBSERVATION
        # --------------------------------------------------
        self.actions = [
            np.array([0, 0, 0, 0, -5, 0, -5, 0], dtype=np.float32),  # +X
            np.array([0, 0, 0, 0,  5, 0,  5, 0], dtype=np.float32),  # -X
            np.array([0, 0, 0, 0,  0, 5,  0, 5], dtype=np.float32),  # +Y
            np.array([0, 0, 0, 0,  0,-5,  0,-5], dtype=np.float32),  # -Y
            np.array([5, 5, 5, 5, 0, 0, 0, 0], dtype=np.float32),    # +Z
            np.array([-5,-5,-5,-5, 0, 0, 0, 0], dtype=np.float32),   # -Z
            np.zeros(8, dtype=np.float32),                           # Stop
        ]
        self.action_space = gym.spaces.Discrete(7)

        self.obs_dim = 7 + self.num_rays * (2 if self.ray_history else 1)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        # --------------------------------------------------
        # STATE
        # --------------------------------------------------
        self.context = None
        self.env = None
        self.state = None

        self.start = None
        self.goal = None

        self.obstacle_positions = []   # absolute centres (list of arrays)
        self.obstacle_scales = []      # full box extents (list of lists)
        self._centres_abs = np.zeros((0, 3))
        self._halves = np.zeros((0, 3))
        self.layout_info = {}

        self._velocities = np.zeros((0, 3))
        self._moving = np.zeros(0, dtype=bool)
        self.current = np.zeros(3)
        self._prev_ray_obs = None

        self.step_count = 0

    # ======================================================
    # GEOMETRY HELPERS
    # ======================================================

    @staticmethod
    def _box_distance_many(points, centres, halves):
        """Distance from each point to the nearest axis-aligned box surface (0 inside)."""
        points = np.asarray(points, dtype=np.float64)
        q = np.abs(points[:, None, :] - centres[None, :, :]) - halves[None, :, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=2)
        inside = np.minimum(q.max(axis=2), 0.0)
        return (outside + inside).min(axis=1)

    def _min_clearance(self, position):
        return float(self._box_distance_many(
            np.asarray(position, dtype=np.float64)[None, :],
            self._centres_abs, self._halves)[0])

    def _ray_distances(self, position):
        """Exact ray / axis-aligned-box intersection for all rays and boxes."""
        p = np.asarray(position, dtype=np.float64)
        D = self.ray_directions                       # (R, 3)
        lo = (self._centres_abs - self._halves)[:, None, :]   # (B, 1, 3)
        hi = (self._centres_abs + self._halves)[:, None, :]

        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / D
            t1 = (lo - p) * inv[None]
            t2 = (hi - p) * inv[None]

        tmin_axis = np.minimum(t1, t2)
        tmax_axis = np.maximum(t1, t2)

        zero = (D == 0.0)[None]                       # (1, R, 3)
        inside_slab = (p >= lo) & (p <= hi)           # (B, 1, 3)
        tmin_axis = np.where(zero, np.where(inside_slab, -np.inf, np.inf), tmin_axis)
        tmax_axis = np.where(zero, np.where(inside_slab, np.inf, -np.inf), tmax_axis)

        tmin = tmin_axis.max(axis=2)                  # (B, R)
        tmax = tmax_axis.min(axis=2)
        hit = tmax >= np.maximum(tmin, 0.0)
        dist = np.where(hit, np.maximum(tmin, 0.0), np.inf)

        return np.minimum(dist.min(axis=0), self.sensor_range)

    # ======================================================
    # ROUTE-EXISTS CHECK (coarse 3-D grid, 0.5 m cells)
    # ======================================================

    def _build_route_grid(self, step=0.5):
        xs = np.arange(-3.0, 23.0 + 1e-6, step)
        ys = np.arange(-12.0, 12.0 + 1e-6, step)
        zs = np.arange(-5.0, 5.0 + 1e-6, step)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        self._grid_shape = X.shape
        self._grid_pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        self._start_index = (
            int(np.argmin(np.abs(xs))), int(np.argmin(np.abs(ys))), int(np.argmin(np.abs(zs)))
        )
        goal_dist = np.linalg.norm(self._grid_pts - self.goal_offset[None, :], axis=1)
        self._goal_mask = (goal_dist < self.goal_threshold).reshape(self._grid_shape)
        self._neighbours = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    def _route_exists(self, centres_rel, halves):
        d = self._box_distance_many(self._grid_pts, centres_rel, halves)
        free = (d >= self.route_clearance).reshape(self._grid_shape)

        s = self._start_index
        goal_cells = self._goal_mask & free
        if not free[s] or not goal_cells.any():
            return False

        nx, ny, nz = self._grid_shape
        visited = np.zeros(self._grid_shape, dtype=bool)
        visited[s] = True
        queue = deque([s])

        while queue:
            i, j, k = queue.popleft()
            if goal_cells[i, j, k]:
                return True
            for di, dj, dk in self._neighbours:
                a, b, c = i + di, j + dj, k + dk
                if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz \
                        and free[a, b, c] and not visited[a, b, c]:
                    visited[a, b, c] = True
                    queue.append((a, b, c))
        return False

    # ======================================================
    # LAYOUT GENERATION
    # ======================================================

    def _generate_random_layout(self, rng):
        """Returns (centres_rel, scales, attempts) or None if no valid layout was found."""
        goal = self.goal_offset.astype(np.float64)

        for attempt in range(1, self.max_layout_attempts + 1):

            centres, scales = [], []

            # Sometimes block the straight line so the AUV must learn to detour
            if rng.random() < self.blocker_probability:
                centres.append(np.array([rng.uniform(8.5, 11.5),
                                         rng.uniform(-0.8, 0.8),
                                         rng.uniform(-0.8, 0.8)]))
                scales.append(rng.uniform(1.8, 2.6, size=3))

            target = int(rng.integers(self.min_obstacles, self.max_obstacles + 1))
            tries = 0
            while len(centres) < target and tries < 400:
                tries += 1
                c = np.array([rng.uniform(3.0, 17.0),
                              rng.uniform(-9.0, 9.0),
                              rng.uniform(-3.5, 3.5)])
                if any(np.linalg.norm(c - other) < self.min_centre_spacing for other in centres):
                    continue
                centres.append(c)
                scales.append(rng.uniform(1.5, 2.5, size=3))

            C = np.array(centres)
            S = np.array(scales)
            H = S / 2.0

            if self._box_distance_many(np.zeros((1, 3)), C, H)[0] < self.start_goal_clearance:
                continue
            if self._box_distance_many(goal[None, :], C, H)[0] < self.start_goal_clearance:
                continue
            if not self._route_exists(C, H):
                continue

            return C, S, attempt

        return None

    def _create_obstacle_layout(self, rng):

        used_layout = self.layout
        attempts = 0

        if self.layout == "random":
            result = self._generate_random_layout(rng)
            if result is None:
                print("WARNING: no valid random layout found - using the fixed layout")
                used_layout = "fixed"
            else:
                centres_rel, scales, attempts = result

        if used_layout == "fixed":
            centres_rel = np.array(self.FIXED_OFFSETS, dtype=np.float64)
            scales = np.array(self.FIXED_SCALES, dtype=np.float64)

        self._centres_abs = centres_rel + self.start.astype(np.float64)[None, :]
        self._halves = scales / 2.0
        self.obstacle_positions = [c.astype(np.float32) for c in self._centres_abs]
        self.obstacle_scales = [s.tolist() for s in scales]

        self._init_dynamics(rng)

        route_ok = self._route_exists(centres_rel, self._halves)
        straight_clearance = self._straight_path_clearance()

        self.layout_info = {
            "layout": used_layout,
            "num_obstacles": len(self.obstacle_positions),
            "route_exists": bool(route_ok),
            "straight_path_clearance": straight_clearance,
            "attempts": attempts,
            "moving": int(self._moving.sum()),
            "current": self.current.tolist(),
        }

        print(
            f"Layout: {used_layout} | obstacles: {len(self.obstacle_positions)} | "
            f"route exists: {route_ok} | straight-path clearance: {straight_clearance:.2f} m"
            + (f" | moving: {int(self._moving.sum())} | current: "
               f"{np.linalg.norm(self.current):.2f} m/s" if self.dynamic else "")
        )

    def _straight_path_clearance(self):
        ts = np.linspace(0.0, 1.0, 81)
        pts = self.start[None, :] + ts[:, None] * (self.goal - self.start)[None, :]
        return float(self._box_distance_many(pts, self._centres_abs, self._halves).min())

    # ======================================================
    # SCENE
    # ======================================================

    def _set_destination(self):
        self.goal = self.start + self.goal_offset

    def _create_scene(self):

        for i, (location, scale) in enumerate(zip(self.obstacle_positions, self.obstacle_scales)):
            if self._moving[i]:
                continue          # moving obstacles are drawn as wire-frames instead
            self.env.spawn_prop(
                prop_type="box",
                location=location.tolist(),
                scale=scale,
                sim_physics=False,
                material="cobblestone",
                tag=f"obstacle_{i + 1}"
            )

        self._draw_moving()

        self.env.draw_point(self.goal.tolist(), color=[0, 255, 0], thickness=40, lifetime=0)
        self.env.draw_box(center=self.goal.tolist(), extent=[1.5, 1.5, 1.5],
                          color=[0, 255, 0], thickness=8, lifetime=0)

    # ======================================================
    # SIMULATOR LAUNCH (with retries)
    # ======================================================

    @staticmethod
    def _kill_stale_simulators():
        """Kill leftover HoloOcean processes (Windows) that can block a new launch."""
        if sys.platform.startswith("win"):
            for name in ("Holodeck-Win64-Shipping.exe", "Holodeck.exe"):
                subprocess.run(["taskkill", "/F", "/IM", name], capture_output=True)

    def _make_context(self):
        try:
            return holoocean.make(
                self.scenario,
                show_viewport=self.show_viewport,
                frames_per_sec=self.real_time
            )
        except TypeError as error:
            print(f"WARNING: speed options not supported ({error}); using defaults")
            return holoocean.make(self.scenario)

    def _launch_simulator(self):
        last_error = None
        for attempt in range(1, self.launch_retries + 1):
            try:
                context = self._make_context()
                return context, context.__enter__()
            except Exception as error:          # e.g. TimeoutError: Timed out waiting for engine
                last_error = error
                print(f"WARNING: simulator failed to start (attempt {attempt}/"
                      f"{self.launch_retries}): {error!r}", flush=True)
                self._kill_stale_simulators()
                time.sleep(self.launch_retry_wait)
        raise RuntimeError(f"Simulator failed to start after {self.launch_retries} attempts") \
            from last_error

    # ======================================================
    # RESET
    # ======================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)
        options = options or {}

        # options={"layout_seed": k} gives a reproducible layout (used for evaluation)
        layout_seed = options.get("layout_seed")
        rng = np.random.default_rng(layout_seed) if layout_seed is not None else self.np_random

        if self.context is not None:
            try:
                self.context.__exit__(None, None, None)
            except Exception as error:
                print(f"WARNING: error while closing the simulator: {error!r}")
            self.context = None
            self.env = None
            time.sleep(self.relaunch_delay)     # let the engine release its resources

        self.context, self.env = self._launch_simulator()

        self._prev_ray_obs = None
        self.state = self.env.tick()
        self.start = self.state["PoseSensor"][:3, 3].astype(np.float32)

        self._set_destination()
        self._create_obstacle_layout(rng)
        self._create_scene()

        self.step_count = 0

        observation = self._get_obs(self.state)

        info = {
            "position": self.start.copy(),
            "goal": self.goal.copy(),
            "obstacle_count": len(self.obstacle_positions),
            "goal_distance_from_start": float(np.linalg.norm(self.goal - self.start)),
            "layout_seed": layout_seed,
            **self.layout_info,
        }

        return observation, info

    # ======================================================
    # DYNAMICS (moving obstacles + ocean current)
    # ======================================================

    def _init_dynamics(self, rng):
        n = len(self._centres_abs)
        self._velocities = np.zeros((n, 3))
        self._moving = np.zeros(n, dtype=bool)
        self.current = np.zeros(3)

        if not self.dynamic:
            return

        count = min(self.num_moving, n)
        for i in rng.choice(n, size=count, replace=False):
            direction = rng.normal(size=3) * np.array([0.4, 1.0, 0.6])   # mostly sideways / vertical
            direction /= np.linalg.norm(direction)
            self._velocities[i] = direction * rng.uniform(0.2, self.max_obstacle_speed)
            self._moving[i] = True

        if self.current_max > 0.0:
            angle = rng.uniform(0.0, 2.0 * np.pi)
            speed = rng.uniform(0.0, self.current_max)
            self.current = np.array([speed * np.cos(angle), speed * np.sin(angle), 0.0])

    def _advance_obstacles(self, dt):
        if not self._moving.any():
            return
        relative = self._centres_abs - self.start.astype(np.float64)[None, :]
        moving = self._moving
        relative[moving] += self._velocities[moving] * dt

        outside = ((relative < self.dyn_lo) | (relative > self.dyn_hi)) & moving[:, None]
        self._velocities[outside] *= -1.0          # bounce
        relative[moving] = np.clip(relative[moving], self.dyn_lo, self.dyn_hi)

        self._centres_abs = relative + self.start.astype(np.float64)[None, :]

    def _with_current(self, thrusters):
        """Emulate a horizontal current as a constant thruster bias (HoloOcean API-independent)."""
        if not np.any(self.current):
            return thrusters
        bias = np.zeros(8, dtype=np.float32)
        k = self.thrust_per_mps
        bias[4] += -k * self.current[0]
        bias[6] += -k * self.current[0]
        bias[5] += k * self.current[1]
        bias[7] += k * self.current[1]
        return thrusters + bias

    def _draw_moving(self):
        if not self.show_viewport or not self._moving.any():
            return
        lifetime = self.action_repeat / self.ticks_per_sec
        for i in np.where(self._moving)[0]:
            self.env.draw_box(center=self._centres_abs[i].tolist(),
                              extent=self._halves[i].tolist(),
                              color=[255, 140, 0], thickness=6, lifetime=lifetime)

    # ======================================================
    # OBSERVATION
    # ======================================================

    def _apply_sensor_noise(self, rays):
        rng = self.np_random
        noisy = np.array(rays, dtype=np.float64)
        if self.range_noise_std > 0.0:
            noisy = noisy + rng.normal(0.0, self.range_noise_std, size=noisy.shape)
        if self.dropout_prob > 0.0:
            missed = rng.random(noisy.shape) < self.dropout_prob
            noisy = np.where(missed, self.sensor_range, noisy)
        return np.clip(noisy, 0.0, self.sensor_range)

    def _get_position(self, state):
        return state["PoseSensor"][:3, 3].astype(np.float32)

    def _get_obs(self, state):

        position = self._get_position(state)

        to_goal = self.goal - position
        goal_distance = float(np.linalg.norm(to_goal))
        goal_direction = to_goal / max(goal_distance, 1e-6)

        velocity = np.asarray(state["VelocitySensor"], dtype=np.float32).reshape(-1)[:3] / 2.0

        rays = self._ray_distances(position)
        if self.range_noise_std > 0.0 or self.dropout_prob > 0.0:
            rays = self._apply_sensor_noise(rays)
        ray_obs = 1.0 - rays / self.sensor_range      # 1 = touching, 0 = nothing in range

        parts = [goal_direction, [min(goal_distance / 25.0, 1.0)], velocity, ray_obs]
        if self.ray_history:
            previous = self._prev_ray_obs if self._prev_ray_obs is not None else ray_obs
            parts.append(previous)
        self._prev_ray_obs = np.array(ray_obs, copy=True)

        observation = np.concatenate(parts).astype(np.float32)

        return np.clip(observation, -1.0, 1.0)

    # ======================================================
    # STEP
    # ======================================================

    def step(self, action):

        self.step_count += 1
        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        previous_distance = np.linalg.norm(self.goal - self._get_position(self.state))

        command = self._with_current(self.actions[action])
        for _ in range(self.action_repeat):
            self.env.act(self.agent_name, command)
            self.state = self.env.tick()
            self._advance_obstacles(1.0 / self.ticks_per_sec)

        self._draw_moving()

        position = self._get_position(self.state)
        distance = float(np.linalg.norm(self.goal - position))

        progress = float(previous_distance - distance)
        reward = 10.0 * progress - 0.01

        clearance = self._min_clearance(position)

        # Small penalty that grows as the AUV gets close to an obstacle
        if clearance < self.safety_distance:
            fraction = (self.safety_distance - clearance) / (
                self.safety_distance - self.collision_distance)
            reward -= self.proximity_penalty_scale * float(np.clip(fraction, 0.0, 1.0))

        terminated = False

        goal_reached = distance < self.goal_threshold
        collision = clearance < self.collision_distance
        relative = position - self.start
        out_of_bounds = bool(np.any(relative < self.arena_min) or np.any(relative > self.arena_max))

        if goal_reached:
            reward += 100.0
            terminated = True
        elif collision:
            reward -= 100.0
            terminated = True
        elif out_of_bounds:
            reward -= self.out_of_bounds_penalty
            terminated = True

        truncated = self.step_count >= self.max_steps

        info = {
            "position": position.copy(),
            "goal": self.goal.copy(),
            "distance_to_goal": distance,
            "progress": progress,
            "collision": bool(collision and not goal_reached),
            "out_of_bounds": bool(out_of_bounds and not goal_reached and not collision),
            "minimum_obstacle_clearance": clearance,
            "goal_reached": bool(goal_reached),
            "step": self.step_count,
            "current": self.current.copy(),
        }

        return self._get_obs(self.state), float(reward), terminated, truncated, info

    # ======================================================
    # CLOSE
    # ======================================================

    def close(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
            self.context = None
            self.env = None
            self.state = None


# ==========================================================
# ENVIRONMENT TEST
# ==========================================================

if __name__ == "__main__":

    env = AUVNavigationEnv()

    try:
        observation, info = env.reset()

        print("\n========== AUV ENVIRONMENT ==========")
        print("Start:", info["position"])
        print("Goal:", info["goal"])
        print("Obstacles:", info["obstacle_count"], "| route exists:", info["route_exists"])
        print("Observation shape:", observation.shape)
        print("Range sensor readings (1 = touching):", np.round(observation[7:], 2))

        print("\nRunning random-action test...\n")
        for step in range(20):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            print(f"Step {step + 1:02d} | action {action} | reward {reward:7.3f} | "
                  f"goal dist {info['distance_to_goal']:5.2f} m | "
                  f"clearance {info['minimum_obstacle_clearance']:5.2f} m | "
                  f"collision {info['collision']}")
            if terminated or truncated:
                print("\nEpisode ended.")
                break
    finally:
        env.close()