# Architecture

## Components
| component | module | responsibility |
|---|---|---|
| Vehicle dynamics | `aquamarl/dynamics` | Girona500 6-DOF model and parameters (single authoritative model) |
| World | `aquamarl/world/world.py` (+ `fastsim.py`) | B parallel copies of a scenario: terrain, obstacles, contacts, currents, sonar, comms, collision events |
| Scenarios | `aquamarl/world/scenario.py`, `scenarios/*.json` | load / validate / list JSON scenario files (built-in + user) |
| Tasks | `aquamarl/envs/tasks.py` | vectorised RL tasks (waypoint, coverage): observations, rewards, global state, episode sampling |
| Adapters | `aquamarl/envs/adapters.py` | PettingZoo ParallelEnv, Stable-Baselines3 VecEnv |
| Learners | `aquamarl/learning` | MAPPO, QMIX, VDN, IQL, D3QN, PPO (SB3); evaluation; experiment utilities |
| Simulation orchestrator | `backend/sim_manager.py` | owns the live simulation (one AUVTaskEnv, B = 1); lifecycle; per-AUV controllers (idle/manual/PD/policy); background thread at real time × speed; telemetry frames |
| API | `backend/app.py` | REST + WebSockets, validation (pydantic), static dashboard |
| Storage | `backend/storage.py` | SQLite (runs, collision events) + compressed NumPy telemetry per run; CSV/JSON/NPZ export |
| Dashboard | `frontend/src` | pages, 3D scene, charts; renders backend state only |

## Data flow
```mermaid
sequenceDiagram
  participant UI as Dashboard (browser)
  participant API as FastAPI
  participant SM as SimulationManager (thread)
  participant W as World / Girona500 (Numba)
  UI->>API: POST /api/simulation/start
  API->>SM: start()
  loop every control step (0.2 s / speed)
    SM->>SM: controllers -> thruster commands (PD / manual / trained policy on real observations)
    SM->>W: step(u): 20 physics sub-steps with contacts and current
    W-->>SM: state, contacts, events, comms
    SM->>SM: frame = telemetry (pose, quaternion, velocities, thrusters, sonar, comms, targets, events)
    SM-->>UI: /ws/telemetry (≤ 20 Hz)
  end
  UI->>UI: render the frame (interpolate pose between frames only)
  UI->>API: POST /api/simulation/stop
  SM->>SM: save run -> SQLite + runs/<id>.npz
```

## Threading
FastAPI handlers and the simulation thread share one re-entrant lock. The loop thread has its own stop event and is joined *without* holding the lock (no deadlocks). Telemetry is pushed from the simulation thread into the asyncio loop with `run_coroutine_threadsafe`, so the server never blocks on the simulation.

## Headless vs graphical
Both modes call the same `World.step`. Training uses `AUVTaskEnv(n_envs = 32+)` with no rendering. The dashboard uses `n_envs = 1`, `record_events = True`. A trained model loaded in the dashboard receives observations from the same `AUVTaskEnv._obs()` it was trained on.
