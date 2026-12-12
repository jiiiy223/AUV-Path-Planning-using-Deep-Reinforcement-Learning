"""Per-AUV controllers used by the simulation manager.

* idle      -- zero thrust
* manual    -- thruster commands set through the API (5 values in [-1, 1])
* autopilot -- classical PD position controller with heading-free 3-axis station keeping
               (uses DVL ground velocity; same law as the PD baseline in the notebooks)
* policy    -- a trained network from models/ (MAPPO/QMIX/VDN/IQL/D3QN .pt, PPO .zip)
"""
import numpy as np
from aquamarl.learning.policies import LoadedPolicy, list_models   # noqa: F401  (re-exported)


def pd_autopilot(world, targets, kp=2.0, kd=2.0, max_cmd=1.0):
    """targets (N,3) NED; returns (N,5) thruster commands for env 0."""
    R = world.rotation()[0]
    e = targets - world.pos[0]
    v = world.ground_velocity()[0]
    f = kp * e - kd * v
    fb = np.einsum("nji,nj->ni", R, f)
    cmd = np.sign(fb) * np.sqrt(np.minimum(np.abs(fb), 1.0)) * max_cmd
    u = np.zeros((len(targets), 5))
    u[:, 0] = u[:, 1] = -cmd[:, 0]; u[:, 2] = u[:, 3] = -cmd[:, 2]; u[:, 4] = cmd[:, 1]
    # hold heading: small yaw damping
    u[:, 0] += 0.3 * world.nu[0][:, 5]; u[:, 1] -= 0.3 * world.nu[0][:, 5]
    return np.clip(u, -1, 1)


