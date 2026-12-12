"""Batched evaluation on fixed, seeded episodes. Works for both tasks and any policy:
policy_fn(obs (B,N,obs_dim)) -> actions (B,N) [discrete] or (B,N,5) [continuous]."""
import numpy as np
from ..envs.tasks import AUVTaskEnv


def evaluate(scenario, policy_fn, episodes, task="coverage", n_agents=3, action_type="discrete",
             hold_seconds=5.0, record=False, env_controller=None, **env_kw):
    """policy_fn(obs) -> actions; or env_controller(env) -> thrust (B,N,5) for privileged/classical controllers."""
    if env_controller is not None:
        action_type = "continuous"
    if isinstance(scenario, str):
        from ..world.scenario import load_scenario
        scenario = load_scenario(scenario)
    env = AUVTaskEnv(scenario, task=task, n_envs=len(episodes), n_agents=n_agents, action_type=action_type, **env_kw)
    obs, _ = env.reset(episodes)
    B, T, N = env.B, env.T, env.N
    hold = int(round(hold_seconds / env.dt))
    D = np.zeros((T, B, env.M)); contact = np.zeros((T, B, N), bool); newc = np.zeros((T, B, N), bool)
    minpair = np.full((T, B), np.inf); energy = np.zeros(B); traj = np.zeros((T + 1, B, N, 6)); traj[0] = env.world.eta
    for t in range(T):
        obs, _, r, done, info = env.step(env_controller(env) if env_controller is not None else policy_fn(obs))
        D[t] = info["dist"] if task == "waypoint" else info["min_dist"]
        contact[t], newc[t] = info["in_contact"], info["new_contacts"]
        if task == "coverage" and N > 1:
            minpair[t] = info["min_pair"]
        energy += info["energy"].sum(-1); traj[t + 1] = env.world.eta
    last = D[-hold:].mean(0)                                  # (B,M)
    covered = D < env.hold_radius
    full = covered.all(-1)
    out = {"success": (last < env.hold_radius).all(-1), "final_error": last.mean(-1),
           "coverage": covered[-hold:].mean((0, 2)),
           "time_to_goal_s": np.where(full.any(0), full.argmax(0) * env.dt, np.nan),
           "contact_steps": contact.any(-1).sum(0), "collisions": newc.sum((0, 2)),
           "collision_free": ~newc.any((0, 2)), "min_separation": minpair.min(0), "energy": energy}
    if record:
        out.update(traj=traj, dists=D, targets=env.targets.copy())
    return out


def summary_single(res):
    """(success rate, mean final error m, collisions/episode) -- used in single-agent learning curves."""
    return (float(res["success"].mean()), float(np.nanmean(res["final_error"])), float(res["collisions"].mean()))


def summary_marl(res):
    """(success rate, coverage, collisions/episode) -- matches the MARL learners' log format."""
    return (float(res["success"].mean()), float(res["coverage"].mean()), float(res["collisions"].mean()))
