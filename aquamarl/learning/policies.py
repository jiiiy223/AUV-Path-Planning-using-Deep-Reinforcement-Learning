"""Load trained models from models/ and turn them into policy functions obs (B,N,obs_dim) -> thruster commands (B,N,5)."""
import json, os
import numpy as np
import torch
from ..envs.tasks import DISCRETE_ACTIONS, N_DISCRETE
from .marl import mlp
from .single import DuelingQNet


class LoadedPolicy:
    def __init__(self, path):
        self.path = path
        meta_path = os.path.splitext(path)[0] + ".json"
        self.meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        self.algo = self.meta.get("algo")
        self.task = self.meta.get("task", "coverage")
        self.n_agents = int(self.meta.get("n_agents", 3))
        self.action_type = self.meta.get("action_type", "discrete")
        self.control_dt = self.meta.get("env", {}).get("control_dt", 0.2)
        self.episode_seconds = self.meta.get("env", {}).get("episode_seconds", 20.0)
        if path.endswith(".zip"):
            from stable_baselines3 import PPO
            self.model = PPO.load(path, device="cpu"); self.kind = "sb3"
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            net = DuelingQNet(ck["obs_dim"]) if ck.get("net_type") == "dueling" else mlp(ck["obs_dim"], N_DISCRETE)
            net.load_state_dict(ck["net"]); net.eval()
            self.model = net; self.kind = "torch"

    @torch.no_grad()
    def actions(self, obs):
        """obs (B,N,obs_dim) -> env actions: discrete indices (B,N) or continuous (B,N,5)."""
        if self.kind == "sb3":
            B, N, D = obs.shape
            a, _ = self.model.predict(obs.reshape(B * N, D), deterministic=True)
            return np.clip(a, -1, 1).reshape(B, N, 5)
        return self.model(torch.as_tensor(obs)).argmax(-1).numpy()

    def thrust(self, obs):
        """obs (B,N,obs_dim) -> thruster commands (B,N,5)."""
        a = self.actions(obs)
        return a if self.kind == "sb3" else DISCRETE_ACTIONS[a]


def list_models(model_dir):
    out = []
    if not os.path.isdir(model_dir):
        return out
    for f in sorted(os.listdir(model_dir)):
        if f.endswith((".pt", ".zip")):
            meta_p = os.path.join(model_dir, os.path.splitext(f)[0] + ".json")
            meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
            out.append({"file": f, "algo": meta.get("algo"), "scenario": meta.get("scenario"), "task": meta.get("task"),
                        "n_agents": meta.get("n_agents"), "steps": meta.get("steps"),
                        "final_success": (meta.get("curve") or [[None, None]])[-1][1]})
    return out
