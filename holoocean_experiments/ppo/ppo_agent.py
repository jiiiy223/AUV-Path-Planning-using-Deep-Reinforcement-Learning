import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def checkpoint_state_dim(path):
    """Number of observation inputs a saved model expects."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint["model"]["actor.0.weight"].shape[1])


def _layer(in_features, out_features, gain):
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    """Separate policy (actor) and value (critic) networks."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        root2 = float(np.sqrt(2.0))

        self.actor = nn.Sequential(
            _layer(obs_dim, hidden, root2), nn.Tanh(),
            _layer(hidden, hidden, root2), nn.Tanh(),
            _layer(hidden, n_actions, 0.01),
        )
        self.critic = nn.Sequential(
            _layer(obs_dim, hidden, root2), nn.Tanh(),
            _layer(hidden, hidden, root2), nn.Tanh(),
            _layer(hidden, 1, 1.0),
        )


class PPOAgent:
    """Proximal Policy Optimisation (clipped objective, GAE) for discrete actions."""

    def __init__(
        self,
        obs_dim=21,
        n_actions=7,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        epochs=6,
        minibatch_size=128,
        max_grad_norm=0.5,
        target_kl=0.03,
        hidden=128,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.base_lr = learning_rate

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("PPO device:", self.device)

        self.model = ActorCritic(obs_dim, n_actions, hidden).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-5)

    # ------------------------------------------------------------------
    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _tensor(self, state):
        return torch.as_tensor(np.asarray(state, dtype=np.float32),
                               device=self.device).unsqueeze(0)

    @torch.no_grad()
    def select_action(self, state, deterministic=False):
        """Returns (action, log-probability, value estimate)."""
        x = self._tensor(state)
        dist = Categorical(logits=self.model.actor(x))
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        logprob = dist.log_prob(action)
        value = self.model.critic(x).squeeze(-1)
        return int(action.item()), float(logprob.item()), float(value.item())

    @torch.no_grad()
    def value(self, state):
        return float(self.model.critic(self._tensor(state)).squeeze(-1).item())

    # ------------------------------------------------------------------
    def update(self, buffer):
        data = buffer.get()
        obs = torch.as_tensor(data["obs"], device=self.device)
        actions = torch.as_tensor(data["actions"], device=self.device)
        old_logprobs = torch.as_tensor(data["logprobs"], device=self.device)
        returns = torch.as_tensor(data["returns"], device=self.device)
        advantages = torch.as_tensor(data["advantages"], device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = obs.shape[0]
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "kl": [], "clipfrac": []}
        stopped_early = False

        for _ in range(self.epochs):
            permutation = torch.randperm(n, device=self.device)
            epoch_kl = []

            for start in range(0, n, self.minibatch_size):
                idx = permutation[start:start + self.minibatch_size]

                dist = Categorical(logits=self.model.actor(obs[idx]))
                new_logprobs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                log_ratio = new_logprobs - old_logprobs[idx]
                ratio = log_ratio.exp()

                mb_adv = advantages[idx]
                loss_1 = -mb_adv * ratio
                loss_2 = -mb_adv * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                policy_loss = torch.max(loss_1, loss_2).mean()

                values = self.model.critic(obs[idx]).squeeze(-1)
                value_loss = 0.5 * ((values - returns[idx]) ** 2).mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1.0).abs() > self.clip_range).float().mean().item()

                epoch_kl.append(approx_kl)
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["kl"].append(approx_kl)
                stats["clipfrac"].append(clipfrac)

            # Stop this update early if the policy moved too far
            if self.target_kl and np.mean(epoch_kl) > 1.5 * self.target_kl:
                stopped_early = True
                break

        result = {k: float(np.mean(v)) for k, v in stats.items()}
        result["stopped_early"] = stopped_early
        return result

    # ------------------------------------------------------------------
    def save(self, path, extra=None):
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "extra": extra or {},
            },
            path,
        )
        print("Model saved:", path)

    def load(self, path, load_optimizer=True):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        print("Model loaded:", path)
        return checkpoint.get("extra", {})