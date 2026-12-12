# Backend API

Interactive OpenAPI docs are served at `http://localhost:8000/docs`, generated from the code. Every response comes from the live simulation.

## REST
| method | path | body / query | returns |
|---|---|---|---|
| GET | `/api/status` | – | status, sim time, speed, scenario, N, task, run id, policy, engine info |
| POST | `/api/simulation/start` · `pause` · `resume` · `stop` · `reset` | – | status (stop saves the run) |
| POST | `/api/simulation/step` | – | one control step (only when not running) → telemetry frame |
| POST | `/api/simulation/speed` | `{"speed": 0.5..20}` | status |
| GET | `/api/scenarios` | – | `[{name, description, path}]` (built-in + saved) |
| GET | `/api/scenarios/{name}` | – | full scenario JSON |
| POST | `/api/scenarios` | scenario JSON | `{saved: path}` (validated) |
| POST | `/api/scenarios/{name}/duplicate?new_name=` | – | saved copy |
| POST | `/api/scenarios/{name}/load` | `{"n_agents": 3}` | status (session rebuilt) |
| POST | `/api/scenarios/current/save?name=` | – | saves the current environment + AUV poses |
| GET | `/api/agents` · `/api/agents/{id}` | – | AUV config + live state |
| POST | `/api/agents` | `{id?, position[3], yaw_deg, target[3]?, controller}` | all agents (session rebuilt) |
| PATCH | `/api/agents/{id}` | `{target?, controller?, manual?[5], position?, yaw_deg?}` | agent |
| DELETE | `/api/agents/{id}` | – | all agents |
| GET | `/api/environment` | – | terrain grid, obstacles, current, comms, vehicle geometry |
| POST | `/api/environment` | `{current?, comms?, seabed?, water_depth?, obstacles?}` | environment (validated; 422 on error) |
| GET | `/api/policies` | – | trained models in `models/` with metadata |
| POST | `/api/policy` | `{"file": "mappo_....pt"}` or `{"file": null}` | status (all AUVs switch to the policy) |
| GET | `/api/telemetry` | – | latest frame (below) |
| GET | `/api/experiments` · `/api/experiments/{id}` | – | runs (SQLite) / run + collision events |
| GET | `/api/experiments/{id}/export?fmt=csv|json|npz` | – | file download |

Controllers: `idle`, `manual` (5 thruster commands), `autopilot` (PD to the AUV's target), `policy` (loaded trained network).

## WebSockets
| path | content |
|---|---|
| `/ws/telemetry` | a telemetry frame on connect, then ≤ 20 Hz while running |
| `/ws/simulation` | `{t, status, speed, run_id, scenario, events}` |
| `/ws/environment` | `{"type": "environment_changed" | "agents_changed"}`; the client re-fetches `/api/environment` |

## Telemetry frame (abridged)
```json
{
  "t": 24.0, "status": "running", "speed": 1.0, "scenario": "rocky_reef", "task": "coverage", "control_dt": 0.2,
  "vehicles": [{
    "id": "auv0", "controller": "policy",
    "position": [5.83, -7.58, 11.01], "euler": [-0.0, 0.0, -3.14], "quaternion": [0.0, 0.0, 0.0, 1.0],
    "nu": [0.02, 0.07, 0.02, 0.0, 0.0, -0.19], "ground_velocity": [..], "depth": 11.01, "altitude": 7.92,
    "thrusters": [0.5, -0.5, 0, 0, 0], "thruster_output": [..],
    "contact": {"terrain": false, "obstacle": -1, "vehicle": -1}, "collisions": 0,
    "target": [..], "distance_to_target": 0.19, "nearest_target": 1, "current": [..], "sonar": [10, 2.0, ...]
  }],
  "task_targets": [{"index": 0, "position": [..], "nearest_auv": 2, "distance": 0.15, "covered": true}],
  "comm_links": [{"from": 0, "to": 1, "age_steps": 0}], "current_surface": [0.06, 0.11, 0.0],
  "events": [{"t": 3.2, "agent": 1, "type": "obstacle", "other": 4, "position": [..]}],
  "obstacle_positions": [[..]], "policy": "mappo_rocky_reef_coverage_N3_seed0.pt", "hold_radius": 0.5
}
```
Positions are NED (see COORDINATES.md).
