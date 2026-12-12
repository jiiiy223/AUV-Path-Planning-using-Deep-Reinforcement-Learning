import numpy as np, copy
from aquamarl.world.world import World, SONAR_RANGE
from aquamarl.world.scenario import load_scenario, list_scenarios


def mk(name="harbour_structures", N=1, B=1, **over):
    s = load_scenario(name)
    s.update(over)
    return World(s, n_envs=B, n_agents=N, record_events=True)


def test_all_scenarios_load_and_step():
    for name in list_scenarios():
        w = World(load_scenario(name), n_envs=2, n_agents=3)
        eta = np.zeros((2, 3, 6)); eta[..., 2] = 6; eta[:, :, 0] = [-1.5, 0, 1.5]
        w.reset(eta)
        for _ in range(5):
            w.step(np.random.uniform(-1, 1, (2, 3, 5)), 0.2)
        assert np.isfinite(w.eta).all()
        s = w.sonar(); assert s.shape == (2, 3, 8) and (s <= SONAR_RANGE).all()


def test_wall_stops_vehicle_and_logs_event():
    w = mk()   # quay wall: box centred at x=10, thickness 1 -> face at x=9.5
    w.current.cfg = {}; w.current.reset(speed=np.zeros(1), heading=np.zeros(1))
    eta = np.zeros((1, 1, 6)); eta[0, 0, :3] = [0, -3, 7.0]
    w.reset(eta); w.current.reset(speed=np.zeros(1), heading=np.zeros(1))
    worst = 0.0
    for k in range(110):                     # 11 s full forward thrust toward +x (north): hits at ~6 s
        w.step(np.array([[[-1, -1, 0, 0, 0]]]), 0.1)
        R = w.rotation()[0, 0]
        worst = max(worst, max((w.pos[0, 0] + R[:, 0] * x)[0] for x in (-0.35, 0.0, 0.35)) + 0.40)
    assert 9.4 < worst < 9.58, worst          # face at x = 9.5; < 8 cm transient penetration at a 1.4 m/s impact
    assert any(e["type"] == "obstacle" for e in w.events)
    # a fresh vehicle facing the wall from 4 m away: forward sonar beam reads ~4 m minus nothing
    w2 = mk(); e2 = np.zeros((1, 1, 6)); e2[0, 0, :3] = [5.5, -3, 7.0]; w2.reset(e2)
    assert abs(w2.sonar()[0, 0, 3] - 4.0) < 0.1


def test_seabed_contact_keeps_vehicle_above_ground():
    w = mk("rocky_reef")
    eta = np.zeros((1, 1, 6)); eta[0, 0, :3] = [12, 12, 8]
    w.reset(eta); w.current.reset(speed=np.zeros(1), heading=np.zeros(1))
    for _ in range(150):                     # dive at full thrust
        w.step(np.array([[[0, 0, -1, -1, 0]]]), 0.1)
    assert w.altitude()[0, 0] > 0.2           # the hull (r=0.4) rests on the seabed
    assert any(e["type"] == "terrain" for e in w.events)


def test_vehicle_vehicle_collision_detected():
    w = mk("open_water_flat", N=2)
    eta = np.zeros((1, 2, 6)); eta[0, 0, :3] = [-3, 0, 6]; eta[0, 1, :3] = [3, 0, 6]; eta[0, 1, 5] = np.pi
    w.reset(eta); w.current.reset(speed=np.zeros(1), heading=np.zeros(1))
    for _ in range(80):
        w.step(np.array([[[-1, -1, 0, 0, 0], [-1, -1, 0, 0, 0]]]), 0.1)
    assert any(e["type"] == "vehicle" for e in w.events)
    assert np.linalg.norm(w.pos[0, 0] - w.pos[0, 1]) > 1.2   # they did not pass through each other


def test_comms_range_and_loss():
    s = load_scenario("open_water_flat")
    s["comms"] = {"mode": "range", "range_m": 5.0, "loss_prob": 0.0}
    w = World(s, n_envs=1, n_agents=3)
    eta = np.zeros((1, 3, 6)); eta[0, :, 2] = 6; eta[0, :, 0] = [0, 3, 12]
    w.reset(eta)
    L = w.comms.link[0]
    assert L[0, 1] and L[1, 0] and not L[0, 2] and not L[2, 0]
    assert np.allclose(w.comms.known[0, 0, 1, :3], w.pos[0, 1])
    s["comms"] = {"mode": "range", "range_m": 50.0, "loss_prob": 0.5}
    w = World(s, n_envs=64, n_agents=3)
    w.reset(np.tile(eta, (64, 1, 1)))
    for _ in range(50):
        w.step(np.zeros((64, 3, 5)), 0.1)
    rate = w.comms.delivered / w.comms.sent
    assert 0.45 < rate < 0.55


def test_current_profile():
    s = load_scenario("trench_survey")
    w = World(s, n_envs=1, n_agents=1)
    w.current.reset(speed=np.array([0.4]), heading=np.array([0.0]))
    v = w.current.at(np.array([[1.0, 5.0, 9.0]]), np.array([[10.0, 10.0, 10.0]]), noise=False)
    sp = np.linalg.norm(v[0], axis=-1)
    assert sp[0] > sp[1] > sp[2] > 0          # power law: weaker near the seabed
