# Physics: the single authoritative model

## Girona500 6-DOF dynamics (`aquamarl/dynamics/girona500.py`, Numba port in `aquamarl/world/fastsim.py`)
M·ν̇_r + C(ν_r)·ν_r + D(ν_r)·ν_r + g(η) = τ_thrusters + τ_contact,   η̇ = J(η)·ν_r + [V_current; 0]

| term | source / value |
|---|---|
| M = M_RB + M_A | UWSim Girona500: rigid-body matrix (98 kg, inertia 8 kg·m², CG coupling 4.9) + added mass 49 kg per linear axis |
| C(ν) | rigid-body + added-mass Coriolis (UWSim formulation) |
| D(ν) | linear (0,0,0,130,130,130) + quadratic (148,148,148,180,180,180)·|ν| |
| g(η) | weight 961.4 N vs buoyancy of a 0.286 m sphere (961.3 N); CG 5 cm below CB; buoyancy reduced when breaching the surface |
| thrusters | 5 (0/1 surge-yaw, 2/3 heave-pitch, 4 sway); command ∈ [−1,1] × gain 1500; first-order lag τ = 0.2 s; F = 6.835·10⁻⁵·|u|·u; lever arms 0.35 m (pitch), 0.4 m (yaw) |
| integration | explicit Euler at dt = 0.01 s (as UWSim) |

All parameters are in `params.py` and can be replaced with verified values through `Girona500Params.load("my_params.json")`.

**Validation (tests/test_dynamics.py, tests/test_fastsim.py)**
- The batched NumPy model matches the scalar reference implementation to **< 1e-9** over 3,000 steps of random thrust.
- The Numba path matches the NumPy path to **< 1e-6** over 12 s, including seabed, obstacle and vehicle contacts, in 4 scenarios.
- Manoeuvres: full surge reaches 1.44 m/s; sway 1.0 m/s; heave 1.44 m/s; yaw turns in place; pure current drift is exact.

## Contacts
- Vehicle collision envelope: 3 spheres (r = 0.40 m) at x = −0.35, 0, +0.35 m, giving a 1.5 m × 0.8 m capsule-like hull.
- Seabed: bilinear height-map with a slope-aware normal. Obstacles: exact signed-distance functions (sphere, yawed box, vertical cylinder; moving obstacles supported). Other AUVs: sphere–sphere.
- Response: penalty spring-damper, k = 2·10⁴ N/m, c = 2.4·10³ N·s/m, normal-only (no friction). The force is applied at the sphere centre and converted to a body wrench (force + moment). A 1.4 m/s head-on impact penetrates < 8 cm; at rest against a surface, < 2 cm.
- Collision events: a rising edge of contact (per AUV: seabed / obstacle id / other AUV id) is counted and logged with time and position.

## Environment
- **Currents** (`currents.py`): per-episode speed, heading and vertical component; depth profile uniform / linear / 1/7 power law above the seabed; Gauss–Markov slow variation of speed and heading; optional white-noise turbulence. Modelled as locally uniform water motion (relative-velocity formulation).
- **Sonar** (`fastsim.sonar`): 7 horizontal beams (−90°…+90°) + 1 upward, 10 m range. Rays are tested against terrain and surface (0.25 m marching), obstacles (sphere tracing on the exact SDFs) and other AUVs.
- **Acoustic comms** (`comms.py`): broadcast every *k* steps, received if within range and not lost (Bernoulli), delivered after *d* steps. Receivers keep the latest message per sender and its age. MARL observations use only received messages.

## Performance (2-core CPU)
32 parallel episodes × 3 AUVs, 0.2 s control step (20 physics sub-steps): **1.7–3 ms per step** including contacts, sonar and observations. MAPPO trains 4M team steps in about 14 min.
