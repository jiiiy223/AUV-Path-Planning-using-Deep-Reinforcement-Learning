"""用单艇仿真器的默认冻结场景核对网页逐步推送的结果。"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[2] / "single_UUV_simu"
    if not root.is_dir():
        pytest.skip("单艇集成测试需要同级的 single_UUV_simu")
    monkeypatch.setenv("SINGLE_UUV_ROOT", str(root))
    monkeypatch.setenv("AQUAMARL_DATA", str(tmp_path))
    from backend.app import app
    with TestClient(app) as session:
        yield session


def init(ws, algorithm="Greedy", map_id="map-00"):
    ws.send_json({"type": "init", "map_id": map_id, "algorithm": algorithm})
    return ws.receive_json()


def step(ws):
    ws.send_json({"type": "step"})
    return ws.receive_json()


def test_missing_single_simulator_isolated(client, monkeypatch, tmp_path):
    monkeypatch.setenv("SINGLE_UUV_ROOT", str(tmp_path / "missing"))
    with client.websocket_connect("/ws/single-search") as ws:
        error = ws.receive_json()
        assert error["type"] == "error" and "single_UUV_simu" in error["message"]
    assert client.get("/api/status").status_code == 200


def test_search_sessions_and_reset(client):
    with client.websocket_connect("/ws/single-search") as a, client.websocket_connect("/ws/single-search") as b:
        catalog = a.receive_json()
        assert catalog == b.receive_json()
        assert catalog["type"] == "catalog"
        assert {m["id"] for m in catalog["maps"]} == {"map-00", "map-11", "map-25"}
        assert {m["id"] for m in catalog["algorithms"]} == {"Greedy", "RHCP", "GuidedRHCP", "LawnMower"}
        assert step(a)["type"] == "error"
        assert init(a, "unknown")["type"] == "error"
        assert init(a, map_id="unknown")["type"] == "error"

        first = init(a)
        assert first["type"] == "frame"
        assert first["t_s"] == 0 and first["xy_m"] == [250, 250] and first["track"] == []
        assert first["new_ij"] == first["qualified_ij"]
        assert first["covered_count"] == len(first["new_ij"]) == 9
        scene = first["scene"]
        assert scene["free_count"] == 2408 and len(scene["rectangles_m"]) == 3
        assert scene["range_m"] == 220 and scene["effective_range_m"] == pytest.approx(152.37, abs=.01)
        assert scene["currents"] and all(len(vector) == 4 for vector in scene["currents"])
        assert init(b, "LawnMower", "map-25")["scene"]["free_count"] == 2340

        frame = step(a)
        assert frame["t_s"] == 50 and frame["action"] == 8
        assert frame["track"][-1] == pytest.approx([50, *frame["xy_m"], frame["heading_rad"]])
        assert len(frame["track"]) == 51  # 50 个积分步，转弯结束时多一段
        assert frame["xy_m"] == pytest.approx([329.04097434, 179.03156775])
        assert frame["current_mps"] == pytest.approx([.133216379, -.055529654])
        assert frame["ground_track_m"] == pytest.approx(106.90641321)
        assert frame["energy_left_Wh"] == pytest.approx(7994.77814372)
        assert sorted(frame["new_ij"]) == [[2, 0], [3, 0], [4, 1], [4, 2]]
        assert (frame["covered_count"], frame["repeat_observations"]) == (13, 4)
        assert step(b)["t_s"] == 50
        for planner in ("RHCP", "GuidedRHCP"):
            reset = init(a, planner, "map-11")
            assert reset["scene"]["algorithm"] == planner
            assert reset["t_s"] == reset["ground_track_m"] == 0
            assert reset["scene"]["free_count"] == 2384
            assert step(a)["t_s"] == 50


def test_greedy_coverage_through_recovery(client):
    """按网页收到的增量还原地图，含最后一次未抵达采样时刻的短指令。"""
    with client.websocket_connect("/ws/single-search") as ws:
        ws.receive_json()
        frame = init(ws)
        covered = set(map(tuple, frame["new_ij"]))
        for _ in range(476):
            frame = step(ws)
            covered.update(map(tuple, frame["new_ij"]))
            assert len(covered) == frame["covered_count"]
            if frame["reason"]:
                break
        assert frame["reason"] == "no_safe_action"
        assert len(covered) == 985
        assert frame["t_s"] == pytest.approx(23770.457222)
        assert frame["new_ij"] == frame["qualified_ij"] == []
        assert frame["track"][-1][0] == pytest.approx(frame["t_s"])
        assert frame["energy_left_Wh"] == pytest.approx(5761.7063424)
        assert step(ws)["type"] == "error"
        assert init(ws)["covered_count"] == 9
