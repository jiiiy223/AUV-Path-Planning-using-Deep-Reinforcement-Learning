"""Classical reference controllers (same laws as the notebook baselines).

pd_from_obs  -- decentralised PD on each AUV's OWN observation (goal = nearest target in obs), any task.
oracle       -- centralised: optimal AUV->target assignment (Hungarian) from the true state + PD (coverage upper reference).
"""
import numpy as np
from ..envs.tasks import POS_SCALE


def _pd_to_thrust(e_body, v_body, kp, kd):
    f = kp * e_body - kd * v_body
    cmd = np.sign(f) * np.sqrt(np.minimum(np.abs(f), 1.0))         # invert F ~ |u|u
    u = np.zeros(e_body.shape[:-1] + (5,))
    u[..., 0] = u[..., 1] = -cmd[..., 0]; u[..., 2] = u[..., 3] = -cmd[..., 2]; u[..., 4] = cmd[..., 1]
    return u


def pd_from_obs(obs, kp=2.0, kd=2.0):
    """obs (B,N,obs_dim) -> thrust (B,N,5). Uses the DVL ground velocity and the nearest target (body frame)."""
    v_body = obs[..., 0:3] * 1.5
    e_body = obs[..., 25:28] * POS_SCALE
    return _pd_to_thrust(e_body, v_body, kp, kd)


def oracle(env, kp=2.0, kd=2.0):
    """Centralised oracle for AUVTaskEnv (any B): Hungarian assignment each step + PD in the body frame."""
    from scipy.optimize import linear_sum_assignment
    w = env.world
    R = w.rotation(); pos = w.pos; vg = w.ground_velocity()
    goal = np.zeros_like(pos)
    for b in range(env.B):
        if env.task == "waypoint":
            goal[b] = env.targets[b]
        else:
            ri, ci = linear_sum_assignment(np.linalg.norm(pos[b][:, None] - env.targets[b][None], axis=-1))
            goal[b, ri] = env.targets[b, ci]
    e_body = np.einsum("bnji,bnj->bni", R, goal - pos)
    v_body = np.einsum("bnji,bnj->bni", R, vg)
    return _pd_to_thrust(e_body, v_body, kp, kd)
