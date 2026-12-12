"""Scenario loading, validation and listing (JSON files)."""
import json, os, glob, copy

SCENARIO_DIR = os.path.join(os.path.dirname(__file__), "scenarios")
REQUIRED = {"name", "world"}


def list_scenarios(extra_dirs=()):
    out = {}
    for d in (SCENARIO_DIR, *extra_dirs):
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(f) as fh:
                s = json.load(fh)
            out[s["name"]] = {"name": s["name"], "description": s.get("description", ""), "path": f}
    return out


def validate(s):
    missing = REQUIRED - set(s)
    if missing:
        raise ValueError(f"scenario missing keys: {missing}")
    w = s["world"]
    b = w.get("bounds", [-30, 30, -30, 30])
    if not (b[0] < b[1] and b[2] < b[3]):
        raise ValueError("world.bounds must be [x_min, x_max, y_min, y_max] with min < max")
    if w.get("water_depth", 25) <= 0:
        raise ValueError("water_depth must be positive")
    for o in s.get("obstacles", []):
        if o["kind"] not in ("sphere", "box", "cylinder"):
            raise ValueError(f"bad obstacle kind {o['kind']}")
    return s


def load_scenario(name_or_path, extra_dirs=()):
    if os.path.exists(str(name_or_path)):
        path = name_or_path
    else:
        idx = list_scenarios(extra_dirs)
        if name_or_path not in idx:
            raise KeyError(f"unknown scenario {name_or_path}; available: {list(idx)}")
        path = idx[name_or_path]["path"]
    with open(path) as f:
        return validate(copy.deepcopy(json.load(f)))
