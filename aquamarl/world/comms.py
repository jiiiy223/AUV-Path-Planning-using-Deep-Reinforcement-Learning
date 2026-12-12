"""Acoustic communication layer (vectorised over parallel environments).

Each AUV broadcasts its state (position, ground velocity) every `period_steps` control steps.
A message from j reaches i if they are within `range_m` at send time and it is not lost
(Bernoulli `loss_prob`); it arrives `delay_steps` later. Receivers keep the latest delivered
message per sender and its age. Modes: 'none' | 'range' | 'full' (perfect, no range limit).

The dashboard draws links from `link_mask` (messages delivered this step / recently), so drawn
links are the actual communication state."""
import numpy as np


class AcousticComms:
    def __init__(self, n_envs, n_agents, cfg=None, seed=0):
        cfg = dict(cfg or {})
        self.B, self.N = n_envs, n_agents
        self.mode = cfg.get("mode", "range")
        self.range = float(cfg.get("range_m", 8.0))
        self.period = max(1, int(cfg.get("period_steps", 1)))
        self.delay = max(0, int(cfg.get("delay_steps", 0)))
        self.loss = float(cfg.get("loss_prob", 0.0))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        B, N = self.B, self.N
        self.t = 0
        self.known = np.zeros((B, N, N, 6))       # i's latest knowledge of j: pos(3), vel(3)
        self.age = np.full((B, N, N), np.inf)     # steps since that message was SENT
        self.link = np.zeros((B, N, N), bool)     # delivered at the last step
        self.pending = []                          # list of (arrival_step, mask (B,N,N), payload (B,N,6))
        self.sent = 0; self.delivered = 0

    def step(self, pos, vel):
        """pos, vel: (B,N,3) true sender states at this control step."""
        B, N = self.B, self.N
        self.t += 1
        self.age += 1
        self.link[:] = False
        if self.mode != "none" and self.t % self.period == 0:
            d = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=-1)         # (B, i, j)
            ok = ~np.eye(N, dtype=bool)[None]
            if self.mode == "range":
                ok = ok & (d <= self.range)
            sent = np.broadcast_to(ok, (B, N, N))
            ok = sent & (self.rng.random((B, N, N)) >= self.loss)
            self.sent += int(sent.sum())
            self.pending.append((self.t + self.delay, ok.copy(), np.concatenate([pos, vel], -1).copy()))
        keep = []
        for arr, mask, payload in self.pending:
            if arr <= self.t:
                src = np.broadcast_to(payload[:, None, :, :], (B, N, N, 6))
                self.known = np.where(mask[..., None], src, self.known)
                self.age = np.where(mask, self.delay, self.age)
                self.link |= mask
                self.delivered += int(mask.sum())
            else:
                keep.append((arr, mask, payload))
        self.pending = keep
        return self.link

    def stats(self):
        return {"mode": self.mode, "range_m": self.range, "period_steps": self.period, "delay_steps": self.delay,
                "loss_prob": self.loss, "sent": self.sent, "delivered": self.delivered}
