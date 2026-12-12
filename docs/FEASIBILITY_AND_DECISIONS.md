# Feasibility study and key decisions

## Target platform
Windows 10/11, an average PC (4+ cores, 16 GB RAM recommended, an RTX 3050-class GPU or an integrated GPU for the 3D view).

## Engine options considered
| option | Windows | issue for this project |
|---|---|---|
| **Stonefish** | no (the README says "A version for Windows is not available"; requires OpenGL 4.3, which WSL2 GPU passthrough has historically exposed only as 4.2) | runs on Ubuntu only; its own hydrodynamics would *double-integrate* with Girona500 unless replaced by a plugin |
| HoloOcean 2.x (UE 5.3) | yes | heavy (GBs, Epic account linking), too slow for millions of RL steps; Girona500 not included |
| UNav-Sim (UE5 + AirSim) | yes | hard build from Unreal source; no sonar |
| Isaac Sim / OceanSim | – | no built-in hydrodynamics; GPU requirements above an RTX 3050 laptop |
| **Own engine: Girona500 Python/Numba + Three.js** | **native** | chosen: one physics model, the same code headless and graphical, fast enough for MARL |

## Decision
- **Single authoritative physics** = Girona500 6-DOF (UWSim parameters). Contacts are applied as wrenches *inside* the same integration, so there is no second physics engine and no double integration.
- **World geometry** is defined once (scenario JSON) and used by physics, sensing, the backend and the renderer.
- **Rendering** in the browser (Three.js) from backend telemetry. Realism comes from shaders: caustics, depth fog, light shafts, marine snow, procedural sand, rock, concrete and rust.
- **Optional future path:** replay trained policies in HoloOcean (or Stonefish on Linux) for photorealistic evaluation videos. That is a *visual* validation step, not a training dependency.

## Verified in this phase
- Physics validated against the reference model (< 1e-9) and the Numba port against NumPy (< 1e-6, with contacts).
- Multi-AUV: independent states and commands, AUV–AUV and AUV–obstacle collisions detected; 1–10+ AUVs (the coverage reward uses brute-force assignment up to 6 agents, then Hungarian).
- Headless training of all six algorithms; MAPPO and PPO trained to good policies on the rocky reef, then flown live in the dashboard.
- API lifecycle, WebSocket telemetry, export and environment changes covered by tests.
