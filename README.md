# AquaMARL and HoloOcean | Comparing reinforcement learning for AUV navigation

How do six reinforcement learning algorithms perform on underwater navigation and team coverage tasks? How does PPO perform when trained separately in AquaMARL and HoloOcean?

## 1. Comparing algorithms within AquaMARL

The project team describes its training setup as **2D AquaMARL**. The two tasks use different success criteria, so compare algorithms within each row.

| Study | Algorithms trained | Objective | Measures |
|---|---|---|---|
| [Single AUV](studies/AUV_PPO_vs_D3QN.ipynb) | PPO, D3QN | Reach a waypoint and hold position against currents | Success rate and final position error |
| [Three AUVs](studies/MARL_AUV_MAPPO_QMIX_VDN_IQL.ipynb) | MAPPO, QMIX, VDN, IQL | Divide three survey points among the vehicles and maintain coverage | Team success and coverage |

The course report gives both single-agent controllers 100% success, with smaller final error for PPO (1.3 cm versus 2.3 cm). In cooperative coverage, VDN averaged 94.7% team success and MAPPO 92.7%, followed by QMIX at 63.8% and IQL at 46.5%. The report found no statistically significant difference between VDN and MAPPO.

## 2. Comparing PPO across environments

PPO was trained separately in each simulator. The project describes this comparison as **2D AquaMARL versus 3D HoloOcean**.

| Feature | AquaMARL study | [HoloOcean experiment](holoocean_experiments/README.md) |
|---|---|---|
| Objective | Reach and hold a waypoint | Navigate around moving obstacles to a goal |
| Control | Five continuous thruster commands | Seven discrete actions |
| Evidence | Course report, 100 held-out scenarios | [Periodic evaluations](holoocean_experiments/results/ppo_dynamic/eval_log.csv), three episodes per check |
| PPO outcome | 100% reported success | Best check 1/3 successful, final check 0/3 |

**How to interpret the results.** The two studies differ in task, control, training budget and evaluation protocol. Their success rates cannot isolate the effect of dimensionality. A controlled comparison would match those factors and vary only whether the vehicle can change depth.

**Version note.** The supplied single-agent notebook samples targets in a three-dimensional cube. The multi-agent notebook also varies target depth. The included simulator supports 3D motion. The exact fixed-depth configuration used for the team’s 2D runs could not be identified in these files. The results above come from the report and supplied logs and have not been independently reproduced.

[Research details and evaluation protocols](docs/RESEARCH_STUDIES.md) · [PPO diagnostics](holoocean_experiments/results/ppo_dynamic/ppo_diagnostics.png)

## AquaMARL simulator and dashboard

AquaMARL is a research simulator for single- and multi-AUV reinforcement learning. Its parts:

- **Physics engine:** one authoritative model, the Girona500 6-DOF dynamics, batched and Numba-compiled.
- **Underwater world:** seabed terrain, obstacles, currents, contacts, sonar and acoustic communication.
- **Python RL interface:** PettingZoo-compatible, with Stable-Baselines3 support.
- **Six learners:** PPO, D3QN, MAPPO, QMIX, VDN and IQL.
- **FastAPI backend** with REST and WebSocket endpoints.
- **React + Three.js dashboard:** renders the *actual* simulation state in a realistic underwater scene.

It runs **natively on Windows** (also Linux and macOS). No Stonefish, Unreal or ROS is required; see [docs/FEASIBILITY_AND_DECISIONS.md](docs/FEASIBILITY_AND_DECISIONS.md) for why.

![Trained MAPPO team holding three survey points on the rocky reef](docs/images/dashboard_mappo_rocky_reef.png)

| | |
|---|---|
| ![](docs/images/girona500_follow.png) | ![](docs/images/harbour.png) |
| ![](docs/images/shipwreck.png) | ![](docs/images/trench.png) |

---

## Quick start (Windows 10/11)
Prerequisites: **Python 3.10–3.13** and **Node.js 18+** on PATH. A GPU is optional (the physics runs on the CPU; the 3D view uses your GPU through the browser).

```bat
scripts\setup_windows.bat      :: once: venv + Python packages + dashboard build (~5 min)
scripts\start_windows.bat      :: starts the simulation; open http://localhost:8000
```
- API documentation (interactive): http://localhost:8000/docs
- Development mode (hot reload): `scripts\dev_windows.bat`, then open http://localhost:5173
- Tests: `scripts\test_windows.bat`

On Linux, macOS or WSL, use `scripts/setup.sh` and then `scripts/start.sh`.

### Try it
1. **Simulation** page → **Start**. Three AUVs fly to their survey points with the classical PD autopilot.
2. **AUVs** page → *Trained policies* → **Use** `mappo_rocky_reef_coverage_N3_seed0.pt`. The trained MARL team now flies. It decides by itself which AUV covers which point.
3. **Environment** page: change the seabed, current, communication range or obstacles → **Apply**. The simulation is rebuilt from the new configuration.
4. **3D View**: camera presets (follow selected, follow all, top, side, front), plus toggles for trails, targets, comms links, sonar beams, current arrows and collision shapes.
5. **Stop** saves the run. On the **Scenarios** page, export it as CSV, JSON or NumPy.

---

## Architecture

```mermaid
flowchart LR
  subgraph Engine["aquamarl (Python package) — single source of truth"]
    P["Girona500 6-DOF dynamics<br/>(batched, Numba)"] --> W["World<br/>terrain · obstacles · contacts<br/>currents · sonar · acoustic comms"]
    W --> T["AUVTaskEnv (vectorised)<br/>waypoint / coverage tasks"]
    T --> PZ["PettingZoo ParallelEnv"]
    T --> SB["SB3 VecEnv"]
    T --> L["Learners: PPO · D3QN · MAPPO · QMIX · VDN · IQL"]
  end
  L -- "models/*.pt|zip" --> M[(models)]
  subgraph Backend["backend (FastAPI)"]
    SM["SimulationManager<br/>background thread, real-time × speed"] --> API["REST /api/*"]
    SM --> WS["WebSocket /ws/telemetry · /ws/simulation · /ws/environment"]
    SM --> DB[("SQLite + .npz<br/>runs · events · telemetry")]
  end
  T --> SM
  M --> SM
  subgraph Frontend["frontend (React · TypeScript · Three.js)"]
    UI["6 pages: Simulation · Environment · AUVs<br/>3D View · Telemetry · Scenarios"]
  end
  API <--> UI
  WS --> UI
```

- **One physics model.** Training (headless, thousands of parallel episodes) and the dashboard (one episode, real time) call the same `World.step`. The frontend never computes physics; it interpolates between backend frames for smooth rendering.
- Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/PHYSICS.md](docs/PHYSICS.md) · [docs/COORDINATES.md](docs/COORDINATES.md) · [docs/API.md](docs/API.md)

## Project structure
```text
AquaMARL/
├── aquamarl/                 Python package (simulation + RL)
│   ├── dynamics/             girona500.py (6-DOF model), params.py (UWSim parameters, overridable)
│   ├── world/                world.py, terrain.py, obstacles.py, currents.py, comms.py, fastsim.py (Numba), scenarios/*.json
│   ├── envs/                 tasks.py (vectorised tasks), adapters.py (PettingZoo, SB3)
│   ├── controllers/          classical.py (PD, centralised oracle)
│   └── learning/             marl.py, single.py, runner.py, evaluation.py, experiment.py, policies.py
├── backend/                  FastAPI app, simulation manager, storage (SQLite), controllers
├── frontend/                 React + TS + Vite + Three.js (R3F) + Tailwind + Recharts
├── training/train.py         CLI trainer
├── notebooks/                Colab notebooks: study 1 (PPO vs D3QN), study 2 (MAPPO/QMIX/VDN/IQL)
├── models/                   trained policies (+ .json metadata and learning curves)
├── experiments/              runtime data: aquamarl.db, runs/*.npz, user scenarios
├── tests/                    pytest suite (physics, world, envs, API) + frontend vitest
├── scripts/                  setup/start/dev/train/test for Windows and Linux
└── docs/
```

## Training
```bat
python training\train.py --algo mappo --scenario rocky_reef --steps 4000000 --seed 0
python training\train.py --algo ppo   --scenario rocky_reef --steps 1500000
```
Algorithms: `ppo`, `d3qn` (single AUV, waypoint task) and `mappo`, `qmix`, `vdn`, `iql` (3 AUVs, coverage task). Scenarios: `open_water_flat`, `rocky_reef`, `harbour_structures`, `shipwreck_site`, `trench_survey`, plus any you save from the dashboard.

For research runs (several seeds, statistics, robustness sweeps), use the notebooks in `notebooks/`. They run on Colab (upload `AquaMARL.zip`) or locally.

### Supplied historical results on this engine (rocky reef, seed 0; not independently reproduced)
| controller | task | success | other |
|---|---|---|---|
| PPO (1.5M steps, 3 min) | single AUV, reach & hold within 0.25 m | **100%** | 2.3 cm final error |
| D3QN (1.5M steps, 5 min) | same | **100%** (32 curve episodes) | 6.4 cm final error |
| MAPPO (4M steps, 14 min) | 3 AUVs cover 3 points | **91%** | 96% coverage |
| Greedy PD (each AUV → nearest point) | same | 8% | 2.5 collisions / episode |
| Centralised oracle (Hungarian + PD) | same | 100% | upper reference |

These are supplied single-seed figures, not independently reproduced here. The stated D3QN curve uses 32 episodes. See [research studies](docs/RESEARCH_STUDIES.md) for distinctions between evaluation protocols and provenance.

## Python API (for external trainers)
```python
from aquamarl.world.scenario import load_scenario
from aquamarl.envs.adapters import AquaMARLParallelEnv

env = AquaMARLParallelEnv(load_scenario("harbour_structures"), task="coverage", n_agents=3)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
state = env.state()            # global state for centralised critics / mixers
links = env.comm_links()       # who received whose acoustic message this step
```
For fast training, use the vectorised `AUVTaskEnv` directly (B parallel episodes × N agents).

## Status: what works, what is approximate, what is planned
See [docs/STATUS.md](docs/STATUS.md). In short:
- **Implemented and tested:** the physics and engine pieces, multi-AUV management, the dashboard pages, the backend API, storage/export and the training notebooks. They are listed in full in STATUS.md.
- **Approximate (documented):** collision envelope (3 spheres), penalty contacts, uniform water density, the acoustic disc model, a procedural (not CAD) Girona500 mesh, and cosmetic seagrass/particles. The *visual* scene is game-style realism, not a physically based optics simulation.
- **Not included:** camera/sonar *image* simulation, waves, ROS 2 bridge, Stonefish/HoloOcean backends. HoloOcean is a possible later step, for high-fidelity evaluation videos of trained policies.

## Citing the components
Girona500 model parameters: UWSim `dynamics` package (Prats et al.); MAPPO (Yu et al., 2022); QMIX (Rashid et al., 2018); VDN (Sunehag et al., 2018); marine craft modelling (Fossen, 2011).

## Contributors

Suseegaran Murugan · Alamuri Maruthi Kaushik · Sirigiri Sahithi. Faculty guide: Dr. Sushma B, Amrita School of Engineering, Bengaluru.

The original report and presentation are not redistributed because they include student identifiers; selected claims are documented separately. Verify team and third-party licensing before a public release.
