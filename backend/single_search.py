"""单艇搜索适配层。每个 WebSocket 独占一个回合，推进与采样均由原模拟器执行。"""

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

from fastapi import WebSocket, WebSocketDisconnect


_IMPORT_LOCK = Lock()
_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "single_UUV_simu"
log = logging.getLogger("aquamarl.single_search")


def _load_simulator(root):
    """只在打开单艇页面时加载同级项目，兼容其以项目根为起点的绝对导入。"""
    if not (root / "experiments" / "initialize.py").is_file():
        raise FileNotFoundError("缺少 single_UUV_simu")
    with _IMPORT_LOCK:
        sys.path.insert(0, str(root))
        try:
            from env.episode import Episode
            from experiments.initialize import METHODS, initialize_run
        finally:
            sys.path.remove(str(root))
    return Episode, METHODS, initialize_run


def _scene(ep, algorithm):
    env = ep.env
    grid, sonar = env.grid, env.sonar
    spacing = grid.size_m / 13
    coords = [(i + 0.5) * spacing for i in range(13)]
    radius = sonar.range_m
    if sonar.decay > 0:
        radius *= min(1., math.sqrt(-math.log(sonar.threshold) / sonar.decay))
    return {
        "map_id": env.map_id, "algorithm": algorithm,
        "size_m": grid.size_m, "cell_m": grid.cell_size_m, "free_count": ep.free_count,
        "rectangles_m": grid.rectangles_m,
        "currents": [[x, y, *env.currents.actual(x, y)] for y in coords for x in coords],
        "range_m": sonar.range_m, "effective_range_m": radius,
        "time_limit_s": env.time_limit_s, "cycle_s": env.motion.cycle_s,
        "initial_energy_Wh": env.state.energy_Wh, "target_coverage": env.target_coverage,
    }


class SearchSession:
    def __init__(self):
        root = Path(os.environ.get("SINGLE_UUV_ROOT", _DEFAULT_ROOT)).expanduser().resolve()
        self.episode_class, methods, self.initialize_run = _load_simulator(root)
        self.algorithms = {key: name for name, (key, _) in methods.items()}
        self.config_path = root / "config" / "main.json"
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        maps = self.config_path.parent / self.config["frozen_maps"]
        self.maps = {m["id"]: m["class"] for m in json.loads(maps.read_text(encoding="utf-8"))}
        self.ep = None

    def catalog(self):
        return {
            "type": "catalog",
            "maps": [{"id": key, "name": name} for key, name in self.maps.items()],
            "algorithms": [{"id": key, "name": name} for key, name in self.algorithms.items()],
        }

    def command(self, request):
        if not isinstance(request, dict):
            raise ValueError("请发送 JSON 对象")
        if request.get("type") == "init":
            map_id, algorithm = request.get("map_id"), request.get("algorithm")
            if not isinstance(map_id, str) or map_id not in self.maps:
                raise ValueError("请选择有效的单艇地图")
            if not isinstance(algorithm, str) or algorithm not in self.algorithms:
                raise ValueError("请选择有效的规划算法")
            env, choose, finish = self.initialize_run(
                map_id, self.algorithms[algorithm], self.config_path, config=self.config)
            self.ep = self.episode_class(env)
            self.choose, self.finish, self.algorithm = choose, finish, algorithm
            self.ground_track_m = 0.
            return {**self._frame(0, []), "scene": _scene(self.ep, algorithm)}
        if request.get("type") != "step":
            raise ValueError("不支持的单艇仿真指令")
        if self.ep is None:
            raise ValueError("请先初始化单艇仿真")
        if self.ep.reason is not None:
            raise ValueError("本次搜索已结束，请重置后再开始")
        return self._step()

    def _step(self):
        ep = self.ep
        first_event = len(ep.events)
        view = ep.planner_input()
        start = perf_counter()
        action, details = self.choose(view)
        planning_s = perf_counter() - start
        mode = details.get("mode") or details.get("phase") or self.algorithm.lower()
        if action is None:
            mode = "recovery"

        # 一次规划可能触发多条短恢复指令，按实际执行顺序保留所有积分段。
        track = []
        executed = None
        t = ep.t_s
        for executed, motion in ep.execute_plan(action, details.get("terminal_reason", "no_safe_action")):
            self.ground_track_m += math.fsum(math.dist(s.start_xy, s.end_xy) for s in motion.segments)
            for segment in motion.segments:
                t += segment.duration_s
                track.append([t, *segment.end_xy, segment.end_heading_rad])
            t = ep.t_s
            if motion.segments:
                track[-1][0] = t
        if ep.reason and self.finish:
            self.finish(ep.planner_input(), ep.reason)
        return self._frame(first_event, track, executed, mode, planning_s)

    def _frame(self, first_event, track, action=None, mode=None, planning_s=0.):
        ep = self.ep
        # 途中耗尽能量或终止时没有新采样，不能重复发送上周期的达标格。
        sample = next((e for e in ep.events[first_event:] if e["event"] == "sample"), {})
        return {
            "type": "frame", "t_s": ep.t_s, "xy_m": ep.state.xy_m,
            "heading_rad": ep.state.heading_rad, "energy_left_Wh": ep.state.energy_Wh,
            "ground_track_m": self.ground_track_m,
            "current_mps": ep.env.currents.actual(*ep.state.xy_m),
            "covered_count": ep.covered.bit_count(),
            "valid_observations": ep.valid_observations, "repeat_observations": ep.repeat_observations,
            "new_ij": sample.get("new_ij", []), "qualified_ij": sample.get("qualified_ij", []),
            "action": action, "mode": mode, "planning_s": planning_s, "reason": ep.reason,
            "track": track,
        }


async def single_search(ws: WebSocket):
    """每次请求最多计算一个决策周期，前端按播放或单步进度请求下一帧。"""
    await ws.accept()
    try:
        try:
            session = await asyncio.to_thread(SearchSession)
        except (ImportError, OSError, ValueError, KeyError, TypeError):
            log.exception("单艇模拟器初始化失败")
            await ws.send_json({"type": "error", "message": "无法加载 single_UUV_simu，请检查同级目录、SINGLE_UUV_ROOT 和配置文件"})
            await ws.close()
            return
        await ws.send_json(session.catalog())
        while True:
            message = await ws.receive_text()
            try:
                response = await asyncio.to_thread(session.command, json.loads(message))
            except json.JSONDecodeError:
                response = {"type": "error", "message": "请发送有效的 JSON 指令"}
            except ValueError as exc:
                response = {"type": "error", "message": str(exc)}
            except Exception:
                log.exception("单艇搜索执行失败")
                response = {"type": "error", "message": "单艇仿真计算失败，请重置后重试"}
            await ws.send_json(response)
    except WebSocketDisconnect:
        pass
