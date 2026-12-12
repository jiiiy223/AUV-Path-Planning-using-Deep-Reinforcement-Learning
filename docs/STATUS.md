# Status: implemented vs approximate vs planned

## Implemented and tested
| feature | test / evidence |
|---|---|
| Girona500 6-DOF batched + Numba | `tests/test_dynamics.py`, `tests/test_fastsim.py` |
| Terrain types: flat, sandy, rocky, hilly, uneven, trench, custom grid | `tests/test_world.py` (all scenarios load and step) |
| Obstacles: sphere, yawed box, vertical cylinder, moving (oscillate / circle) | contact + sonar tests |
| Contacts with seabed, obstacles, other AUVs; collision events | `test_wall_stops_vehicle_and_logs_event`, `test_seabed_contact…`, `test_vehicle_vehicle…` |
| Currents: speed/heading/vertical, depth profiles, variation, turbulence | `test_current_profile`, `test_current_carries_vehicle` |
| Acoustic comms: range, period, delay, packet loss | `test_comms_range_and_loss` |
| Sonar fan (8 beams) | `test_wall…` (4.0 m reading at 4 m), Numba vs NumPy test |
| Vectorised tasks, PettingZoo API, SB3 VecEnv | `tests/test_envs.py` (official `parallel_api_test`) |
| Learners PPO, D3QN, MAPPO, QMIX, VDN, IQL | smoke runs; MAPPO 91% / PPO 100% on held-out rocky-reef episodes |
| Backend lifecycle, agents, environment, scenarios, telemetry, export | `tests/test_api.py` |
| NED ↔ Three.js transforms | `frontend/src/visualization/frames.test.ts` |
| Dashboard pages 1–6 | screenshots in `docs/images` (headless Chrome against the live backend) |
| Windows parallel training (spawn) | verified by forcing the spawn start method |

## Approximate (by design, documented)
- Collision hull = 3 spheres; normal-only penalty contacts (no friction).
- Girona500 mesh is procedural and Girona-like, not a CAD model. Thruster positions are indicative.
- Seagrass, marine snow, light shafts and caustics are visual only. Seagrass and marine snow *move with the actual current*; none of them collide.
- Visual rock surfaces stay within about 4–14% of the physics sphere radius.
- Acoustic channel: disc range + Bernoulli loss + fixed delay (no multipath).
- Current: locally uniform at each vehicle (no spatial vortices).

## Not yet implemented / planned
- Camera and imaging-sonar *image* rendering as sensors (the dashboard draws sonar ranges, not images).
- Waves and surface dynamics; tether; manipulators.
- ROS 2 bridge (the REST/WS API is the integration point; a bridge can sit on top).
- Recurrent MARL agents, larger-team encoders (attention / graph networks), curriculum.
- Policy training launched from the dashboard (training is via CLI / notebooks).
