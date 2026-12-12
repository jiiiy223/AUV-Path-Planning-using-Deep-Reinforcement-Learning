"""Girona500 vehicle parameters.

Source: the UWSim `dynamics` package configuration for Girona500, as used in the original
course project (sthithpragya/Autonomous-Underwater-Vehicle-Control-using-Reinforcement-Learning,
`underwater_env.py`, class `Dynamics.getConfig`). Values are copied verbatim; nothing is tuned.

Every value can be overridden (e.g. with verified manufacturer / system-identification data)
by passing a dict to `Girona500Params.from_dict` or a JSON file to `Girona500Params.load`.
"""
from dataclasses import dataclass, field, asdict
import json
import numpy as np


@dataclass
class Girona500Params:
    mass: float = 98.0                       # kg
    gravity: float = 9.81                    # m/s^2
    water_density: float = 1000.0            # kg/m^3
    buoyancy_radius: float = 0.286           # m, UWSim sphere model for displaced volume
    gravity_center: tuple = (0.0, 0.0, 0.05) # m, CG w.r.t. CB in body frame (z down)
    # rigid-body mass matrix (UWSim values, includes CG coupling terms)
    M_rb: tuple = ((98.0, 0.0, 0.0, 0.0, 4.9, 0.0),
                   (0.0, 98.0, 0.0, -4.9, 0.0, 0.0),
                   (0.0, 0.0, 98.0, 0.0, 0.0, 0.0),
                   (0.0, -4.9, 0.0, 8.0, 0.0, 0.0),
                   (4.9, 0.0, 0.0, 0.0, 8.0, 0.0),
                   (0.0, 0.0, 0.0, 0.0, 0.0, 8.0))
    added_mass: tuple = (49.0, 49.0, 49.0, 0.0, 0.0, 0.0)            # diagonal
    linear_damping: tuple = (0.0, 0.0, 0.0, -130.0, -130.0, -130.0)
    quadratic_damping: tuple = (-148.0, -148.0, -148.0, -180.0, -180.0, -180.0)
    # thrusters (5): 0,1 surge/yaw (port/stbd), 2,3 heave/pitch (bow/stern), 4 sway
    n_thrusters: int = 5
    thrust_coeff_fwd: float = 6.835e-5       # F = c * |u| * u, u = command * gain
    thrust_coeff_bwd: float = 6.835e-5
    actuator_gain: float = 1500.0
    actuator_tau: float = 0.2                # s, first-order lag
    dv: float = 0.35                         # m, heave-thruster lever arm for pitch
    dh: float = 0.4                          # m, surge-thruster lever arm for yaw
    # collision geometry (approximation of the 1.5 x 1.0 x 1.0 m hull): spheres along body x
    collision_spheres_x: tuple = (-0.35, 0.0, 0.35)
    collision_sphere_radius: float = 0.40   # -> 1.5 m long, 0.8 m wide envelope
    # simulation
    dt: float = 0.01                         # s, physics step (UWSim period)

    @property
    def M(self):
        return np.array(self.M_rb) + np.diag(self.added_mass)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: (tuple(map(tuple, v)) if k == "M_rb" else tuple(v) if isinstance(v, list) else v)
                      for k, v in d.items()})

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
