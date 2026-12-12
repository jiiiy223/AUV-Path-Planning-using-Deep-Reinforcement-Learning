# Coordinate conventions (one convention everywhere)

| item | convention |
|---|---|
| World frame | **NED**: x = North, y = East, z = Down (m). The sea surface is z = 0; **depth = z** (positive down) |
| Body frame | x forward (nose), y starboard, z down |
| Attitude | Euler **ZYX** (yaw ψ, then pitch θ, then roll φ), radians, R = Rz(ψ)·Ry(θ)·Rx(φ), body → NED |
| Quaternion (API) | **(w, x, y, z)**, body → NED, same rotation as the Euler angles |
| Velocities | `nu` = [u, v, w, p, q, r]: body-frame velocity **relative to the water** (Fossen 2011). `ground_velocity` (API) = R·[u,v,w] + current, in NED |
| Units | SI (m, s, rad, N). The dashboard shows degrees only as display text |
| Physics step | dt = 0.01 s (UWSim). Control step = 0.1 s (single-AUV tasks) or 0.2 s (multi-AUV tasks), configurable |
| Obstacle yaw | rotation about NED z (clockwise seen from above), radians |
| Terrain | grid of seabed **depth** (NED z of the seabed) over x ∈ [x_min, x_max], y ∈ [y_min, y_max] |

## Rendering (frontend only)
Three.js is right-handed with y up. The single conversion lives in `frontend/src/visualization/frames.ts`:

- position: `three = (E, -D, -N)`, i.e. (x₃, y₃, z₃) = (y, −z, −x)
- rotation: R₃ = C·R_ned·Cᵀ, implemented as `q₃ = (w, C·v) = (x: q_y, y: −q_z, z: −q_x, w)`
- the vehicle mesh is modelled in "Three.js body" axes: nose −z, starboard +x, down −y

Tests: `frontend/src/visualization/frames.test.ts` checks that rotating a random body vector with the converted quaternion equals converting the NED-rotated vector (200 random attitudes, error < 1e-9). It also checks axis mapping and that yaw +90° points the nose East. `tests/test_dynamics.py` checks that Euler → R and Euler → quaternion agree.
