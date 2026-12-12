"""Standard interfaces over AUVTaskEnv (same engine, same rules):

* AquaMARLParallelEnv -- PettingZoo ParallelEnv (one episode, dict-based API, .state() for CTDE).
* SB3VecEnv           -- Stable-Baselines3 VecEnv for single-agent training (N = 1), batched.
"""
import functools
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .tasks import AUVTaskEnv, N_DISCRETE

try:
    from pettingzoo import ParallelEnv
except Exception:          # pragma: no cover
    ParallelEnv = object


class AquaMARLParallelEnv(ParallelEnv):
    metadata = {"name": "aquamarl_v0", "render_modes": []}

    def __init__(self, scenario, task="coverage", n_agents=3, action_type="discrete", **kw):
        self.core = AUVTaskEnv(scenario, task=task, n_envs=1, n_agents=n_agents, action_type=action_type, **kw)
        self.possible_agents = [f"auv_{i}" for i in range(n_agents)]
        self.agents = []
        self._action_type = action_type

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Box(-np.inf, np.inf, (self.core.obs_dim,), np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(N_DISCRETE) if self._action_type == "discrete" else spaces.Box(-1, 1, (5,), np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
        eps = [options["episode"]] if options and "episode" in options else None
        obs, self._s = self.core.reset(eps)
        self.agents = list(self.possible_agents)
        return {a: obs[0, i] for i, a in enumerate(self.agents)}, {a: {} for a in self.agents}

    def step(self, actions):
        if self._action_type == "discrete":
            act = np.array([[actions[a] for a in self.possible_agents]], int)
        else:
            act = np.array([[actions[a] for a in self.possible_agents]], float)
        obs, self._s, r, done, info = self.core.step(act)
        names = self.possible_agents
        rewards = {a: float(r[0]) for a in names}
        trunc = {a: bool(done) for a in names}
        term = {a: False for a in names}
        infos = {a: {"in_contact": bool(info["in_contact"][0, i])} for i, a in enumerate(names)}
        o = {a: obs[0, i] for i, a in enumerate(names)}
        if done:
            self.agents = []
        return o, rewards, term, trunc, infos

    def state(self):
        return self._s[0]

    def comm_links(self):
        return self.core.world.comms.link[0].copy()


try:
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
except Exception:          # pragma: no cover
    VecEnv = object


class SB3VecEnv(VecEnv):
    """B parallel single-agent episodes (N = 1). All episodes have the same fixed length and are
    reset together; the final observation is returned in info['terminal_observation'] and the
    episode end is flagged as a time-limit truncation (correct bootstrapping in SB3)."""

    def __init__(self, scenario, n_envs=16, task="waypoint", action_type="continuous", **kw):
        self.core = AUVTaskEnv(scenario, task=task, n_envs=n_envs, n_agents=1, action_type=action_type, **kw)
        obs_space = spaces.Box(-np.inf, np.inf, (self.core.obs_dim,), np.float32)
        act_space = spaces.Box(-1, 1, (5,), np.float32) if action_type == "continuous" else spaces.Discrete(N_DISCRETE)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = None
        self._ep_ret = np.zeros(n_envs); self._ep_len = 0

    def reset(self):
        obs, _ = self.core.reset()
        self._ep_ret[:] = 0; self._ep_len = 0
        return obs[:, 0]

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        a = self._actions[:, None] if self.core.action_type == "discrete" else self._actions[:, None, :]
        obs, _, r, done, info = self.core.step(a)
        self._ep_ret += r; self._ep_len += 1
        obs = obs[:, 0]
        dones = np.full(self.num_envs, done)
        infos = [{} for _ in range(self.num_envs)]
        if done:
            for i in range(self.num_envs):
                infos[i] = {"terminal_observation": obs[i], "TimeLimit.truncated": True,
                            "episode": {"r": float(self._ep_ret[i]), "l": self._ep_len, "t": 0.0}}
            obs = self.reset()
        return obs, r, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kw):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.core.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs
