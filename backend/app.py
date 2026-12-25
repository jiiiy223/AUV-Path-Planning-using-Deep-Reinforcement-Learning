"""AquaMARL backend: REST + WebSocket API around the authoritative simulation.

Run:  uvicorn backend.app:app --port 8000      (from the project root)
Docs: http://localhost:8000/docs  (OpenAPI, generated from the models below)"""
import asyncio, json, os, logging
from typing import List, Optional
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from aquamarl.world.scenario import list_scenarios, load_scenario, validate
from .sim_manager import SimulationManager
from .single_search import single_search
from .storage import Storage
from .controllers import list_models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("AQUAMARL_DATA", os.path.join(ROOT, "experiments"))
USER_SCN = os.path.join(DATA, "scenarios")
MODELS = os.environ.get("AQUAMARL_MODELS", os.path.join(ROOT, "models"))
os.makedirs(USER_SCN, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("aquamarl")

APP_NAME = os.environ.get("AQUAMARL_NAME", "AquaMARL")
app = FastAPI(title=f"{APP_NAME} API", version="0.1.0",
              description="Multi-agent underwater robotics simulation platform (Girona500 6-DOF dynamics).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
storage = Storage(DATA)
sim = SimulationManager(storage, MODELS)


# ------------------------------------------------------------------ websocket fan-out
class Hub:
    def __init__(self):
        self.clients = {"telemetry": set(), "simulation": set(), "environment": set()}
        self.loop = None
        self.latest = None

    def push(self, frame):            # called from the simulation thread
        self.latest = frame
        if self.loop is None:
            return
        for ch in ("telemetry", "simulation"):
            msg = frame if ch == "telemetry" else {k: frame[k] for k in ("t", "status", "speed", "run_id", "scenario", "events")}
            for ws in list(self.clients[ch]):
                asyncio.run_coroutine_threadsafe(_safe_send(ws, msg, self.clients[ch]), self.loop)

    async def broadcast_env(self, data):
        for ws in list(self.clients["environment"]):
            await _safe_send(ws, data, self.clients["environment"])


async def _safe_send(ws, msg, group):
    try:
        await ws.send_text(json.dumps(msg))
    except Exception:
        group.discard(ws)


hub = Hub()
sim.subscribers.append(hub.push)


@app.on_event("startup")
async def _startup():
    hub.loop = asyncio.get_running_loop()
    log.info("%s backend ready; scenario=%s", APP_NAME, sim.scenario["name"])


@app.on_event("shutdown")
def _shutdown():
    sim.stop()


# ------------------------------------------------------------------ schemas
class AgentIn(BaseModel):
    id: Optional[str] = None
    position: List[float] = Field(..., min_length=3, max_length=3, description="NED metres, z = depth")
    yaw_deg: float = 0.0
    target: Optional[List[float]] = Field(None, min_length=3, max_length=3)
    controller: str = Field("autopilot", pattern="^(idle|manual|autopilot|policy)$")


class AgentPatch(BaseModel):
    target: Optional[List[float]] = Field(None, min_length=3, max_length=3)
    controller: Optional[str] = Field(None, pattern="^(idle|manual|autopilot|policy)$")
    manual: Optional[List[float]] = Field(None, min_length=5, max_length=5)
    position: Optional[List[float]] = Field(None, min_length=3, max_length=3)
    yaw_deg: Optional[float] = None


class EnvironmentPatch(BaseModel):
    current: Optional[dict] = None
    comms: Optional[dict] = None
    seabed: Optional[dict] = None
    water_depth: Optional[float] = None
    obstacles: Optional[list] = None


class SpeedIn(BaseModel):
    speed: float = Field(..., gt=0, le=20)


class PolicyIn(BaseModel):
    file: Optional[str] = None


class LoadIn(BaseModel):
    n_agents: int = Field(3, ge=1, le=20)


# ------------------------------------------------------------------ status / simulation
@app.get("/api/status")
def status():
    f = sim.frame()
    return {"app": APP_NAME, "status": sim.status, "t": f["t"], "speed": sim.speed, "scenario": sim.scenario["name"],
            "n_agents": sim.env.N, "task": sim.task, "control_dt": sim.control_dt, "run_id": sim.run_id,
            "policy": f["policy"], "engine": {"dynamics": "Girona500 6-DOF (UWSim parameters)", "physics_dt": sim.env.world.params.dt,
                                               "numba": sim.env.world.use_numba}}


@app.post("/api/simulation/start")
def sim_start():
    sim.start(); return status()


@app.post("/api/simulation/pause")
def sim_pause():
    sim.pause(); return status()


@app.post("/api/simulation/resume")
def sim_resume():
    sim.resume(); return status()


@app.post("/api/simulation/stop")
def sim_stop():
    sim.stop(); return status()


@app.post("/api/simulation/reset")
def sim_reset():
    sim.reset(); return status()


@app.post("/api/simulation/step")
def sim_step():
    if sim.status == "running":
        raise HTTPException(409, "pause the simulation before single-stepping")
    return sim.step_once()


@app.post("/api/simulation/speed")
def sim_speed(body: SpeedIn):
    sim.speed = body.speed; return status()


# ------------------------------------------------------------------ scenarios
@app.get("/api/scenarios")
def scenarios():
    return list(list_scenarios([USER_SCN]).values())


@app.get("/api/scenarios/{name}")
def scenario(name: str):
    try:
        return load_scenario(name, [USER_SCN])
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/api/scenarios")
def save_scenario(body: dict):
    try:
        validate(body)
    except ValueError as e:
        raise HTTPException(422, str(e))
    path = os.path.join(USER_SCN, body["name"] + ".json")
    json.dump(body, open(path, "w"), indent=1)
    return {"saved": path}


@app.post("/api/scenarios/{name}/duplicate")
def duplicate_scenario(name: str, new_name: str):
    s = load_scenario(name, [USER_SCN]); s["name"] = new_name
    return save_scenario(s)


@app.post("/api/scenarios/{name}/load")
async def load(name: str, body: LoadIn = LoadIn()):
    try:
        sim.load(load_scenario(name, [USER_SCN]), n_agents=body.n_agents)
    except KeyError as e:
        raise HTTPException(404, str(e))
    await hub.broadcast_env({"type": "environment_changed", "scenario": name})
    return status()


@app.post("/api/scenarios/current/save")
def save_current(name: str):
    s = dict(sim.scenario); s["name"] = name
    s["vehicles"] = [{"id": a["id"], "position": a["position"], "yaw": np.radians(a["yaw_deg"])} for a in sim.agents]
    return save_scenario(s)


# ------------------------------------------------------------------ agents
@app.get("/api/agents")
def agents():
    f = sim.frame()
    return [{**a, "state": v} for a, v in zip(sim.agents, f["vehicles"])]


@app.get("/api/agents/{agent_id}")
def agent(agent_id: str):
    for a in agents():
        if a["id"] == agent_id:
            return a
    raise HTTPException(404, "no such agent")


@app.post("/api/agents")
async def add_agent(body: AgentIn):
    new = [dict(a) for a in sim.agents]
    d = body.model_dump()
    d["id"] = d["id"] or f"auv{len(new)}"
    if any(a["id"] == d["id"] for a in new):
        raise HTTPException(409, "id already exists")
    d["target"] = d["target"] or d["position"]
    new.append(d)
    sim.rebuild_with_agents(new)
    await hub.broadcast_env({"type": "agents_changed"})
    return agents()


@app.delete("/api/agents/{agent_id}")
async def delete_agent(agent_id: str):
    new = [dict(a) for a in sim.agents if a["id"] != agent_id]
    if len(new) == len(sim.agents):
        raise HTTPException(404, "no such agent")
    if not new:
        raise HTTPException(409, "at least one AUV is required")
    sim.rebuild_with_agents(new)
    await hub.broadcast_env({"type": "agents_changed"})
    return agents()


@app.patch("/api/agents/{agent_id}")
def patch_agent(agent_id: str, body: AgentPatch):
    with sim.lock:
        for i, a in enumerate(sim.agents):
            if a["id"] == agent_id:
                if body.target is not None:
                    a["target"] = body.target; sim.env.targets[0, i] = body.target
                if body.controller is not None:
                    if body.controller == "policy" and sim.policy is None:
                        raise HTTPException(409, "load a policy first (POST /api/policy)")
                    a["controller"] = body.controller
                if body.manual is not None:
                    a["manual"] = body.manual
                if body.position is not None:
                    a["position"] = body.position
                if body.yaw_deg is not None:
                    a["yaw_deg"] = body.yaw_deg
                return a
    raise HTTPException(404, "no such agent")


# ------------------------------------------------------------------ environment
@app.get("/api/environment")
def environment():
    return sim.environment()


@app.post("/api/environment")
async def update_environment(body: EnvironmentPatch):
    s = dict(sim.scenario)
    s["world"] = dict(s["world"])
    if body.current is not None:
        s["current"] = body.current
    if body.comms is not None:
        s["comms"] = body.comms
    if body.seabed is not None:
        s["world"]["seabed"] = body.seabed
    if body.water_depth is not None:
        s["world"]["water_depth"] = body.water_depth
    if body.obstacles is not None:
        s["obstacles"] = body.obstacles
    try:
        validate(s)
        sim.load(s, agents=[dict(a) for a in sim.agents], control_dt=sim.control_dt, task=sim.task)
    except Exception as e:
        raise HTTPException(422, f"invalid environment: {e}")
    await hub.broadcast_env({"type": "environment_changed"})
    return sim.environment()


# ------------------------------------------------------------------ policies
@app.get("/api/policies")
def policies():
    return list_models(MODELS)


@app.post("/api/policy")
async def set_policy(body: PolicyIn):
    try:
        sim.set_policy(body.file)
    except FileNotFoundError:
        raise HTTPException(404, "model not found")
    await hub.broadcast_env({"type": "agents_changed"})
    return status()


# ------------------------------------------------------------------ telemetry / experiments
@app.get("/api/telemetry")
def telemetry():
    return sim.frame()


@app.get("/api/experiments")
def experiments():
    return storage.list_runs()


@app.get("/api/experiments/{rid}")
def experiment(rid: str):
    r = storage.get_run(rid)
    if not r:
        raise HTTPException(404, "no such run")
    return r


@app.get("/api/experiments/{rid}/export")
def export(rid: str, fmt: str = "csv"):
    if fmt not in ("csv", "json", "npz"):
        raise HTTPException(422, "fmt must be csv, json or npz")
    if not os.path.exists(storage.npz_path(rid)):
        raise HTTPException(404, "run has no saved telemetry (stop the run first)")
    data, mime = storage.export(rid, fmt)
    return Response(data, media_type=mime, headers={"Content-Disposition": f"attachment; filename={rid}.{fmt}"})


# ------------------------------------------------------------------ websockets
app.add_api_websocket_route("/ws/single-search", single_search)


async def _ws(ws: WebSocket, ch: str):
    await ws.accept()
    hub.clients[ch].add(ws)
    if ch == "telemetry":
        await ws.send_text(json.dumps(sim.frame()))
    try:
        while True:
            await ws.receive_text()       # keep-alive / ignore client messages
    except WebSocketDisconnect:
        hub.clients[ch].discard(ws)


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    await _ws(ws, "telemetry")


@app.websocket("/ws/simulation")
async def ws_simulation(ws: WebSocket):
    await _ws(ws, "simulation")


@app.websocket("/ws/environment")
async def ws_environment(ws: WebSocket):
    await _ws(ws, "environment")


# ------------------------------------------------------------------ built dashboard (optional)
DIST = os.path.join(ROOT, "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(DIST, "index.html"))

    @app.get("/favicon.svg")
    def favicon():
        return FileResponse(os.path.join(DIST, "favicon.svg"))
