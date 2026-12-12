"""MARL algorithms (ported unchanged from the MARL benchmark notebook): MAPPO, QMIX, VDN, IQL.
They work on any object with the AUVTaskEnv interface: reset() -> (obs, state);
step(actions) -> (obs, state, reward, done, info); attributes B, T, N, obs_dim, state_dim."""
import time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from ..envs.tasks import N_DISCRETE


def mlp(i, o, h=128, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.ReLU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ======================= MAPPO =======================
class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(), x.var(), x.size
        d = bm - self.mean; tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(self.var) + 1e-8)


class MAPPO:
    """Shared decentralised actor pi(a_i|o_i); centralised critic V(s); value normalisation."""
    name = "MAPPO"

    def __init__(self, obs_dim, state_dim, n_agents, lr=5e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=5, minibatches=4, ent_coef=0.01, vf_coef=0.5, hidden=128):
        self.actor = mlp(obs_dim, N_DISCRETE, hidden)
        self.critic = mlp(state_dim, 1, hidden)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr, eps=1e-5)
        self.N, self.gamma, self.lam, self.clip = n_agents, gamma, lam, clip
        self.epochs, self.mb, self.ent, self.vf = epochs, minibatches, ent_coef, vf_coef
        self.ret_rms = RunningMeanStd()

    @torch.no_grad()
    def act(self, obs, greedy=False):
        logits = self.actor(torch.as_tensor(obs))
        if greedy:
            return logits.argmax(-1).numpy(), None
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return a.numpy(), dist.log_prob(a).numpy()

    @torch.no_grad()
    def value(self, state):
        return self.critic(torch.as_tensor(state)).squeeze(-1).numpy() * self.ret_rms.std + self.ret_rms.mean

    def train(self, env, total_steps, eval_fn=None, eval_every=None, log=print):
        T, B = env.T, env.B
        curve, next_eval, steps, t0 = [], eval_every, 0, time.time()
        while steps < total_steps:
            obs, state = env.reset()
            O = np.zeros((T, B, self.N, obs.shape[-1]), np.float32); S = np.zeros((T + 1, B, state.shape[-1]), np.float32)
            A = np.zeros((T, B, self.N), np.int64); LP = np.zeros((T, B, self.N), np.float32); R = np.zeros((T, B), np.float32)
            for t in range(T):
                a, lp = self.act(obs)
                O[t], S[t], A[t], LP[t] = obs, state, a, lp
                obs, state, r, done, _ = env.step(a)
                R[t] = r
            S[T] = state
            V = self.value(S.reshape(-1, S.shape[-1])).reshape(T + 1, B)
            # GAE; episode end is a time limit -> bootstrap from V(s_T)
            adv = np.zeros((T, B), np.float32); g = 0
            for t in reversed(range(T)):
                delta = R[t] + self.gamma * V[t + 1] - V[t]
                g = delta + self.gamma * self.lam * g; adv[t] = g
            ret = adv + V[:T]
            self.ret_rms.update(ret)
            self._update(O, S[:T], A, LP, adv, ret)
            steps += T * B
            if eval_fn and steps >= next_eval:
                next_eval += eval_every
                curve.append((steps, *eval_fn(self)))
                log(f"  [MAPPO] {steps:>8d} steps | success {curve[-1][1]:6.1%} | coverage {curve[-1][2]:5.1%} | collisions/ep {curve[-1][3]:.2f} | {time.time()-t0:.0f}s")
        return curve

    def _update(self, O, S, A, LP, adv, ret):
        T, B, N = A.shape
        obs = torch.as_tensor(O.reshape(T * B, N, -1)); st = torch.as_tensor(S.reshape(T * B, -1))
        act = torch.as_tensor(A.reshape(T * B, N)); oldlp = torch.as_tensor(LP.reshape(T * B, N))
        adv_t = torch.as_tensor(adv.reshape(T * B)); adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_n = torch.as_tensor(((ret - self.ret_rms.mean) / self.ret_rms.std).reshape(T * B))
        idx = np.arange(T * B)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for mb in np.array_split(idx, self.mb):
                logits = self.actor(obs[mb]); dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(act[mb]); ratio = torch.exp(lp - oldlp[mb])
                a = adv_t[mb].unsqueeze(-1)
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                vl = F.mse_loss(self.critic(st[mb]).squeeze(-1), ret_n[mb])
                loss = pl + self.vf * vl - self.ent * dist.entropy().mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 10.0)
                self.opt.step()

    def policy(self, obs):
        return self.act(obs, greedy=True)[0]


# ======================= Value factorisation: IQL / VDN / QMIX =======================
class QMixer(nn.Module):
    """Monotonic mixing network (Rashid et al., 2018): weights from hypernetworks, |w| >= 0."""
    def __init__(self, n_agents, state_dim, embed=32):
        super().__init__()
        self.N, self.E = n_agents, embed
        self.hw1 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, n_agents * embed))
        self.hb1 = nn.Linear(state_dim, embed)
        self.hw2 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, embed))
        self.hb2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):                                    # q (B,N), s (B,S)
        w1 = torch.abs(self.hw1(s)).view(-1, self.N, self.E)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.hb1(s))
        w2 = torch.abs(self.hw2(s)).view(-1, self.E, 1)
        return torch.bmm(h.unsqueeze(1), w2).squeeze(-1).squeeze(-1) + self.hb2(s).squeeze(-1)


class VDNMixer(nn.Module):
    def forward(self, q, s):
        return q.sum(-1)


class ValueFactorisation:
    """mixer='qmix' | 'vdn' | 'iql'.  Shared agent Q-network (parameter sharing), Double-Q targets,
    soft target updates, epsilon-greedy, team reward, CTDE."""

    def __init__(self, obs_dim, state_dim, n_agents, mixer="qmix", lr=5e-4, gamma=0.99, buffer=300_000,
                 batch=256, tau=0.005, hidden=128):
        self.name = {"qmix": "QMIX", "vdn": "VDN", "iql": "IQL"}[mixer]
        self.kind = mixer
        self.q, self.qt = mlp(obs_dim, N_DISCRETE, hidden), mlp(obs_dim, N_DISCRETE, hidden)
        self.mix = QMixer(n_agents, state_dim) if mixer == "qmix" else VDNMixer()
        self.mixt = QMixer(n_agents, state_dim) if mixer == "qmix" else VDNMixer()
        self.qt.load_state_dict(self.q.state_dict()); self.mixt.load_state_dict(self.mix.state_dict())
        self.params = list(self.q.parameters()) + list(self.mix.parameters())
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.N, self.gamma, self.batch, self.tau, self.cap = n_agents, gamma, batch, tau, buffer
        self.o = np.zeros((buffer, n_agents, obs_dim), np.float32); self.o2 = np.zeros_like(self.o)
        self.s = np.zeros((buffer, state_dim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros((buffer, n_agents), np.int64); self.r = np.zeros(buffer, np.float32)
        self.i = self.n = 0

    def _add(self, o, s, a, r, o2, s2):
        k = len(r); idx = (self.i + np.arange(k)) % self.cap
        self.o[idx], self.s[idx], self.a[idx], self.r[idx], self.o2[idx], self.s2[idx] = o, s, a, r, o2, s2
        self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)

    @torch.no_grad()
    def policy(self, obs):
        return self.q(torch.as_tensor(obs)).argmax(-1).numpy()

    def act(self, obs, eps):
        a = self.policy(obs)
        rnd = np.random.rand(*a.shape) < eps
        a[rnd] = np.random.randint(0, N_DISCRETE, rnd.sum())
        return a

    def learn(self):
        idx = np.random.randint(0, self.n, self.batch)
        o, s, a, r = map(torch.as_tensor, (self.o[idx], self.s[idx], self.a[idx], self.r[idx]))
        o2, s2 = torch.as_tensor(self.o2[idx]), torch.as_tensor(self.s2[idx])
        qa = self.q(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)                 # (b,N)
        with torch.no_grad():
            a2 = self.q(o2).argmax(-1, keepdim=True)                             # Double-Q: online selects
            q2 = self.qt(o2).gather(-1, a2).squeeze(-1)                          # target evaluates
        if self.kind == "iql":       # each agent regresses on the team reward independently
            y = r.unsqueeze(-1) + self.gamma * q2
            loss = F.smooth_l1_loss(qa, y)
        else:
            q_tot = self.mix(qa, s)
            with torch.no_grad():
                y = r + self.gamma * self.mixt(q2, s2)
            loss = F.smooth_l1_loss(q_tot, y)
        self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.params, 10.0); self.opt.step()
        with torch.no_grad():
            for net, tgt in ((self.q, self.qt), (self.mix, self.mixt)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)

    def train(self, env, total_steps, eval_fn=None, eval_every=None, log=print, learning_starts=10_000,
              train_every=1, eps_start=1.0, eps_end=0.05, eps_frac=0.4):
        curve, next_eval, steps, t0 = [], eval_every, 0, time.time()
        obs, state = env.reset()
        while steps < total_steps:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * steps / (eps_frac * total_steps))
            a = self.act(obs, eps)
            obs2, state2, r, done, _ = env.step(a)
            self._add(obs, state, a, r, obs2, state2)   # time-limit ends are not terminal: always bootstrap
            obs, state = (env.reset() if done else (obs2, state2))
            steps += env.B
            self._k = getattr(self, "_k", 0) + 1
            if self.n >= learning_starts and self._k % train_every == 0:
                self.learn()
            if eval_fn and steps >= next_eval:
                next_eval += eval_every
                curve.append((steps, *eval_fn(self)))
                log(f"  [{self.name:5s}] {steps:>8d} steps | success {curve[-1][1]:6.1%} | coverage {curve[-1][2]:5.1%} | collisions/ep {curve[-1][3]:.2f} | eps {eps:.2f} | {time.time()-t0:.0f}s")
        return curve


