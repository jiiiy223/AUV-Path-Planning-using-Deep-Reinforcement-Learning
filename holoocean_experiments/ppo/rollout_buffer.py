import numpy as np


class RolloutBuffer:
    """Stores one PPO rollout and computes GAE advantages (NumPy only).

    `dones[t] = 1` means the episode ended right after step t (goal, collision,
    out-of-bounds or time limit), so the next stored state belongs to a new episode.
    For time-limit truncation the caller adds gamma * V(next_state) to the reward
    before storing, so the value is not treated as zero.
    """

    def __init__(self, n_steps, obs_dim):
        self.n_steps = int(n_steps)
        self.obs = np.zeros((self.n_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.n_steps, dtype=np.int64)
        self.logprobs = np.zeros(self.n_steps, dtype=np.float32)
        self.rewards = np.zeros(self.n_steps, dtype=np.float32)
        self.values = np.zeros(self.n_steps, dtype=np.float32)
        self.dones = np.zeros(self.n_steps, dtype=np.float32)
        self.advantages = np.zeros(self.n_steps, dtype=np.float32)
        self.returns = np.zeros(self.n_steps, dtype=np.float32)
        self.ptr = 0

    def reset(self):
        self.ptr = 0

    def add(self, obs, action, logprob, reward, value, done):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = int(action)
        self.logprobs[i] = float(logprob)
        self.rewards[i] = float(reward)
        self.values[i] = float(value)
        self.dones[i] = float(done)
        self.ptr += 1

    def compute_gae(self, last_value, gamma=0.99, lam=0.95):
        advantage = 0.0
        for t in reversed(range(self.ptr)):
            next_value = last_value if t == self.ptr - 1 else self.values[t + 1]
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * non_terminal - self.values[t]
            advantage = delta + gamma * lam * non_terminal * advantage
            self.advantages[t] = advantage
        self.returns[:self.ptr] = self.advantages[:self.ptr] + self.values[:self.ptr]

    def get(self):
        n = self.ptr
        return {
            "obs": self.obs[:n],
            "actions": self.actions[:n],
            "logprobs": self.logprobs[:n],
            "advantages": self.advantages[:n],
            "returns": self.returns[:n],
        }

    def __len__(self):
        return self.ptr