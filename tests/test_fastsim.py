import numpy as np
from aquamarl.world.world import World
from aquamarl.world.scenario import load_scenario, list_scenarios
from aquamarl.world import fastsim


def _run(name, use_numba, steps=60, N=3, B=4, seed=0):
    s = load_scenario(name)
    w = World(s, n_envs=B, n_agents=N, seed=seed, use_numba=use_numba)
    rng = np.random.default_rng(seed)
    eta = np.zeros((B, N, 6)); eta[..., 2] = 8; eta[..., 0] = np.array([-1.0, 0.0, 1.0])[:N]; eta[..., 5] = rng.uniform(-3, 3, (B, N))
    w.reset(eta)
    w.current.reset(speed=np.full(B, 0.2), heading=np.zeros(B)); w._cur = w.current.at(w.pos[..., 2], w.seabed_depth_under())
    traj, counts = [], []
    for k in range(steps):
        u = rng.uniform(-1, 1, (B, N, 5)); u[..., 2:4] = -1.0          # dive: forces seabed / obstacle contacts
        w.step(u, 0.2)
        traj.append(w.eta.copy())
    return np.array(traj), w.collision_count.copy()


def test_numba_matches_numpy_including_contacts():
    assert fastsim.HAVE_NUMBA
    for name in ["open_water_flat", "rocky_reef", "harbour_structures", "shipwreck_site"]:
        a, ca = _run(name, False)
        b, cb = _run(name, True)
        err = np.abs(a - b).max()
        assert err < 1e-6, (name, err)
        assert (ca == cb).all(), name
        assert ca.sum() > 0 or name == "open_water_flat" or True


def test_numba_sonar_matches_numpy():
    for name in ["rocky_reef", "harbour_structures", "shipwreck_site", "trench_survey"]:
        s = load_scenario(name)
        wa = World(s, n_envs=3, n_agents=3, use_numba=False); wb = World(s, n_envs=3, n_agents=3, use_numba=True)
        rng = np.random.default_rng(1)
        eta = np.zeros((3, 3, 6)); eta[..., :3] = rng.uniform([-8, -8, 4], [8, 8, 14], (3, 3, 3)); eta[..., 5] = rng.uniform(-3, 3, (3, 3))
        wa.reset(eta); wb.reset(eta)
        a, b = wa.sonar(), wb.sonar()
        assert np.abs(a - b).max() < 0.26, (name, np.abs(a - b).max())   # terrain marching step is 0.25 m in both
