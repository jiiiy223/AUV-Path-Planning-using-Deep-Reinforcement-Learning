import time, json
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["AQUAMARL_DATA"] = str(tmp_path_factory.mktemp("aquamarl_data"))
    from backend.app import app
    with TestClient(app) as c:
        yield c


def test_lifecycle_and_telemetry(client):
    s = client.get("/api/status").json()
    assert s["engine"]["dynamics"].startswith("Girona500")
    client.post("/api/scenarios/harbour_structures/load", json={"n_agents": 2})
    f0 = client.get("/api/telemetry").json()
    assert len(f0["vehicles"]) == 2
    client.post("/api/simulation/speed", json={"speed": 10})
    client.post("/api/simulation/start"); time.sleep(1.5)
    client.post("/api/simulation/pause")
    t1 = client.get("/api/telemetry").json()["t"]; time.sleep(0.4)
    assert client.get("/api/telemetry").json()["t"] == t1          # paused: time frozen
    assert t1 > 2.0                                                 # ~10x real time
    client.post("/api/simulation/resume"); time.sleep(0.3)
    assert client.get("/api/telemetry").json()["t"] > t1
    st = client.post("/api/simulation/stop").json()
    assert st["status"] == "stopped"
    runs = client.get("/api/experiments").json()
    rid = runs[0]["id"]
    assert runs[0]["n_frames"] > 10
    csv = client.get(f"/api/experiments/{rid}/export?fmt=csv")
    assert csv.status_code == 200 and csv.text.startswith("t,agent,x,y,z")
    assert client.get(f"/api/experiments/{rid}/export?fmt=npz").status_code == 200


def test_agents_independent_and_websocket(client):
    client.post("/api/simulation/reset")
    client.post("/api/scenarios/open_water_flat/load", json={"n_agents": 2})
    ids = [a["id"] for a in client.get("/api/agents").json()]
    client.patch(f"/api/agents/{ids[0]}", json={"controller": "manual", "manual": [-1, -1, 0, 0, 0]})   # full ahead
    client.patch(f"/api/agents/{ids[1]}", json={"controller": "idle"})
    p0 = [a["state"]["position"] for a in client.get("/api/agents").json()]
    for _ in range(30):
        client.post("/api/simulation/step")
    p1 = [a["state"]["position"] for a in client.get("/api/agents").json()]
    moved = [sum((a - b) ** 2 for a, b in zip(x, y)) ** 0.5 for x, y in zip(p0, p1)]
    assert moved[0] > 2.0 and moved[1] < 1.5                          # different commands -> different motion
    with client.websocket_connect("/ws/telemetry") as ws:
        msg = json.loads(ws.receive_text())
        assert msg["vehicles"][0]["position"] == p1[0]
    r = client.post("/api/agents", json={"position": [3, 3, 6], "target": [0, 0, 6]})
    assert len(r.json()) == 3
    client.delete("/api/agents/auv2")
    assert len(client.get("/api/agents").json()) == 2


def test_environment_update_and_scenario_save(client):
    env = client.get("/api/environment").json()
    assert env["terrain"]["nx"] > 10 and "obstacles" in env
    r = client.post("/api/environment", json={"current": {"speed": 0.25, "heading_deg": 90}})
    assert r.status_code == 200
    assert abs(client.get("/api/telemetry").json()["current_surface"][1] - 0.25) < 1e-6
    assert client.post("/api/scenarios/current/save?name=my_test_scn").status_code == 200
    assert any(s["name"] == "my_test_scn" for s in client.get("/api/scenarios").json())
    bad = client.post("/api/environment", json={"water_depth": -5})
    assert bad.status_code == 422
