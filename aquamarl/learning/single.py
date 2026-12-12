"""Single-agent learners for the waypoint task: PPO (Stable-Baselines3, continuous thrust) and
D3QN (dueling double DQN, discrete manoeuvres), ported from the PPO-vs-D3QN notebook and batched
over the parallel episodes of AUVTaskEnv."""
import time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from ..envs.tasks import N_DISCRETE


class DuelingQNet(nn.Module):
    def __init__(self, obs_dim, n_actions=N_DISCRETE, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x):
        h = self.body(x); a = self.adv(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


class D3QN:
    name = "D3QN"

    def __init__(self, obs_dim, lr=3e-4, gamma=0.99, buffer=300_000, batch=256, tau=0.005, hidden=128):
        self.q, self.qt = DuelingQNet(obs_dim, hidden=hidden), DuelingQNet(obs_dim, hidden=hidden)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.batch, self.tau, self.cap = gamma, batch, tau, buffer
        self.s = np.zeros((buffer, obs_dim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(buffer, np.int64); self.r = np.zeros(buffer, np.float32)
        self.i = self.n = 0

    @torch.no_grad()
    def policy(self, obs):
        """obs (B,1,obs_dim) -> actions (B,1)."""
        return self.q(torch.as_tensor(obs)).argmax(-1).numpy()

    def learn(self):
        idx = np.random.randint(0, self.n, self.batch)
        s, a, r, s2 = (torch.as_tensor(x[idx]) for x in (self.s, self.a, self.r, self.s2))
        with torch.no_grad():
            a2 = self.q(s2).argmax(1, keepdim=True)
            y = r + self.gamma * self.qt(s2).gather(1, a2).squeeze(1)     # time-limit ends: always bootstrap
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.qt.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)

    def train(self, env, total_steps, eval_fn=None, eval_every=None, log=print, learning_starts=10_000,
              updates_per_step=1, eps_start=1.0, eps_end=0.05, eps_frac=0.3):
        obs, _ = env.reset(); steps, nxt, curve, t0 = 0, eval_every, [], time.time()
        while steps < total_steps:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * steps / (eps_frac * total_steps))
            a = self.policy(obs)
            rnd = np.random.rand(*a.shape) < eps
            a[rnd] = np.random.randint(0, N_DISCRETE, rnd.sum())
            obs2, _, r, done, _ = env.step(a)
            k = env.B; idx = (self.i + np.arange(k)) % self.cap
            self.s[idx], self.a[idx], self.r[idx], self.s2[idx] = obs[:, 0], a[:, 0], r, obs2[:, 0]
            self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)
            obs = env.reset()[0] if done else obs2
            steps += env.B
            if self.n >= learning_starts:
                for _ in range(updates_per_step):
                    self.learn()
            if eval_fn and steps >= nxt:
                nxt += eval_every
                curve.append((steps, *eval_fn(self)))
                log(f"  [D3QN] {steps:>8d} steps | success {curve[-1][1]:6.1%} | error {curve[-1][2]:.3f} m | eps {eps:.2f} | {time.time()-t0:.0f}s")
        return curve
