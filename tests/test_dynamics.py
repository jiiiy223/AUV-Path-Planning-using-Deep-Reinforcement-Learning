import numpy as np
from aquamarl.dynamics.girona500 import Girona500Batch, euler_to_R, euler_to_quat
from tests.reference_uwsim import Girona500Dynamics


def test_matches_scalar_reference():
    rng = np.random.default_rng(0)
    K = 4
    batch = Girona500Batch(K)
    refs = [Girona500Dynamics() for _ in range(K)]
    eta0 = np.zeros((K, 6)); eta0[:, 2] = 5.0; eta0[:, 5] = rng.uniform(-3, 3, K)
    batch.reset(eta=eta0)
    for k, r in enumerate(refs):
        r.reset(p0=eta0[k])
    u = rng.uniform(-1, 1, (K, 5))
    worst = 0.0
    for t in range(3000):
        if t % 100 == 0:
            u = rng.uniform(-1, 1, (K, 5))
        batch.step(u)
        for k, r in enumerate(refs):
            r.step(u[k])
            worst = max(worst, np.abs(r.p - batch.eta[k]).max(), np.abs(r.v - batch.nu[k]).max())
    assert worst < 1e-9, worst


def test_rotation_and_quaternion_consistent():
    rng = np.random.default_rng(1)
    a = rng.uniform(-1.2, 1.2, (50, 3))
    R = euler_to_R(a[:, 0], a[:, 1], a[:, 2])
    q = euler_to_quat(a[:, 0], a[:, 1], a[:, 2])
    w, x, y, z = q.T
    Rq = np.stack([np.stack([1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)], -1),
                   np.stack([2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)], -1),
                   np.stack([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)], -1)], -2)
    assert np.abs(R - Rq).max() < 1e-12
    assert np.abs(np.einsum("kij,kil->kjl", R, R) - np.eye(3)).max() < 1e-12


def test_current_carries_vehicle():
    b = Girona500Batch(1); b.reset(eta=np.array([[0, 0, 5, 0, 0, 0.7]]))
    for _ in range(1000):
        b.step(np.zeros((1, 5)), current_ned=np.array([[0.2, -0.1, 0.0]]))
    assert np.allclose(b.eta[0, :2], [2.0, -1.0], atol=1e-6)      # pure drift, no relative motion
    assert np.abs(b.nu[0, :2]).max() < 1e-9


def test_basic_manoeuvres():
    for cmd, axis, sign in [([-1, -1, 0, 0, 0], 0, 1), ([0, 0, 0, 0, 1], 1, 1), ([0, 0, -1, -1, 0], 2, 1)]:
        b = Girona500Batch(1); b.reset(eta=np.array([[0, 0, 5, 0, 0, 0]]))
        for _ in range(500):
            b.step(np.array([cmd], float))
        d = b.eta[0, :3] - [0, 0, 5]
        assert sign * d[axis] > 3.0 and abs(d[axis]) == np.abs(d).max()
    b = Girona500Batch(1); b.reset(eta=np.array([[0, 0, 5, 0, 0, 0]]))
    for _ in range(300):
        b.step(np.array([[-1, 1, 0, 0, 0]], float))
    assert b.eta[0, 5] > 0.2 and np.abs(b.eta[0, :2]).max() < 0.05
