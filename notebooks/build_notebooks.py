"""Builds the two research notebooks that retrain the earlier studies on the AquaMARL environment."""
import nbformat as nbf

SETUP_MD = r"""
## 1. Setup (Colab or local)
**On Colab:** upload `AquaMARL.zip` (the project you downloaded) using the file panel on the left, or put it in your Google Drive. The cell unzips it, installs the requirements and imports the package. **Locally** (Windows/Linux), run the notebook from the `AquaMARL/notebooks` folder and the cell just imports the package.

`USE_DRIVE = True` stores trained models in Google Drive, so an interrupted Colab session resumes and skips finished runs.
"""
SETUP_CODE = r"""
import os, sys, glob, subprocess
USE_DRIVE = False
IN_COLAB = "google.colab" in sys.modules
ROOT = None
for cand in ["..", ".", "/content/AquaMARL"]:
    if os.path.isdir(os.path.join(cand, "aquamarl")):
        ROOT = os.path.abspath(cand); break
if ROOT is None and IN_COLAB:
    zips = glob.glob("/content/AquaMARL*.zip") + glob.glob("/content/drive/MyDrive/AquaMARL*.zip")
    assert zips, "Upload AquaMARL.zip to /content (file panel) or to MyDrive first"
    subprocess.run(["unzip", "-q", "-o", zips[0], "-d", "/content"], check=True)
    ROOT = "/content/AquaMARL"
sys.path.insert(0, ROOT)
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(ROOT, "requirements-train.txt")], check=True)
if USE_DRIVE:
    from google.colab import drive; drive.mount("/content/drive")
    MODEL_DIR = "/content/drive/MyDrive/aquamarl_models"
else:
    MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
import aquamarl
print("AquaMARL at", ROOT, "| models ->", MODEL_DIR, "| CPU cores:", os.cpu_count())
"""

COMMON_IMPORTS = r"""
import json, time, itertools
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from aquamarl.world.scenario import load_scenario, list_scenarios
from aquamarl.envs.tasks import AUVTaskEnv
from aquamarl.learning.evaluation import evaluate
from aquamarl.learning.experiment import run_jobs, load_policy, eval_set, evaluate_policy, boot_ci, paired_tests, model_tag
from aquamarl.controllers.classical import pd_from_obs, oracle
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})
"""


def table_code(controllers_expr, metrics_expr):
    return f"""
METRICS = {metrics_expr}
table, raw = {{}}, {{}}
for name, runs in {controllers_expr}.items():
    row = {{}}
    for k, label, sc in METRICS:
        m, lo, hi = boot_ci([sc * r[k].astype(float) for r in runs])
        row[label] = f"{{m:.1f}} [{{lo:.1f}}, {{hi:.1f}}]"; raw[(name, label)] = m
    table[name] = row
results_table = pd.DataFrame(table).T
results_table.to_csv(os.path.join(MODEL_DIR, OUT_PREFIX + "_benchmark.csv"))
results_table
"""


def build_single():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))
    md(r"""
# AquaMARL study 1: single-AUV waypoint control, PPO vs D3QN (retrained on the full simulator)

This repeats the earlier PPO-vs-D3QN notebook, but now on the **AquaMARL environment**, the same engine the dashboard runs:

| | earlier notebook | this notebook |
|---|---|---|
| vehicle model | Girona500 6-DOF | **same Girona500 6-DOF**, batched, Numba-compiled, validated to 1e-9 against the reference |
| world | open water | **scenario files**: seabed height-map (rocky, sandy, trench, ...), rocks, pillars, walls, wrecks, moving obstacles |
| contacts | none | **spring-damper contacts** with seabed, obstacles and other AUVs (collision events counted) |
| sensing | ideal goal + DVL | goal + DVL + IMU + depth + **altitude + 8-beam sonar fan** |
| currents | constant | per-scenario profile (uniform / linear / 1/7 power law), slow variation, turbulence |

**Task:** reach a goal 1–8 m away inside the scenario's survey region and **hold it within 0.25 m** for the last 5 s of a 30 s episode, against the current, without hitting anything.
**Controllers:** PPO (continuous thrust, Stable-Baselines3), D3QN (15 discrete manoeuvres), a decentralised PD controller (classical reference) and a random policy.
""")
    md(SETUP_MD); code(SETUP_CODE)
    md(r"""
## 2. Configuration
`QUICK` gives a smoke test of about 10 minutes. `FULL` uses 3 seeds × 1.5M steps per algorithm, about 30–40 minutes on Colab's 2 CPU cores. Use 5+ seeds for a paper.
""")
    code(COMMON_IMPORTS + r"""
PRESET = "FULL"            # or "QUICK"
SCENARIO = "rocky_reef"    # any of list_scenarios(): open_water_flat, rocky_reef, harbour_structures, shipwreck_site, trench_survey
ALGOS = ["ppo", "d3qn"]
SEEDS = [0] if PRESET == "QUICK" else [0, 1, 2]
STEPS = 200_000 if PRESET == "QUICK" else 1_500_000
EVAL_EVERY = 50_000 if PRESET == "QUICK" else 250_000
N_FINAL = 100
OUT_PREFIX = f"study1_{SCENARIO}"
COLORS = {"PPO": "#257de0", "D3QN": "#f47230", "PD": "#666666", "Random": "#b0b0b0"}
print({k: v for k, v in list_scenarios().items() if k == SCENARIO})
""")
    md(r"""
## 3. The environment
Each AUV observes 29 values: DVL ground velocity, angular rates, roll/pitch, depth, altitude, thruster states, 8 sonar ranges, and its goal in the body frame. The reward is the same as in the earlier notebook: progress, a graded hold bonus, small effort and distance costs, plus a contact penalty.
""")
    code(r"""
env = AUVTaskEnv(load_scenario(SCENARIO), task="waypoint", n_envs=2, n_agents=1, action_type="continuous", control_dt=0.1, episode_seconds=30)
obs, state = env.reset()
print("obs:", obs.shape, "| sonar ranges (m):", (obs[0, 0, 17:25] * 10).round(1))
FINAL = eval_set(SCENARIO, "waypoint", 1, N_FINAL, seed=2026)      # held-out benchmark episodes
SWEEP = eval_set(SCENARIO, "waypoint", 1, 50, seed=31415)          # robustness sweeps
""")
    md(r"""
## 4. Train (parallel and resumable)
Each (algorithm, seed) pair trains in its own process. Logs and learning curves are written next to the models. Re-running this cell skips finished models.
""")
    code(r"""
run_jobs(ALGOS, SCENARIO, SEEDS, STEPS, out=MODEL_DIR, extra=["--eval-every", str(EVAL_EVERY)])
""")
    md("## 5. Learning curves\nGreedy-policy success and holding error on 32 held-out curve episodes during training (mean over seeds; band = min–max).")
    code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a in ALGOS:
    curves = [np.array(json.load(open(os.path.join(MODEL_DIR, model_tag(a, SCENARIO, s) + ".json")))["curve"]) for s in SEEDS]
    x = curves[0][:, 0] / 1e6
    for k, axk, sc in [(1, ax[0], 100), (2, ax[1], 100)]:
        Y = np.stack([c[:, k] for c in curves]) * sc
        axk.plot(x, Y.mean(0), lw=2, color=COLORS[a.upper()], label=a.upper()); axk.fill_between(x, Y.min(0), Y.max(0), color=COLORS[a.upper()], alpha=0.15)
ax[0].set(title="Success (reach & hold within 0.25 m)", xlabel="env steps (M)", ylabel="%"); ax[1].set(title="Final error", xlabel="env steps (M)", ylabel="cm", yscale="log")
ax[0].legend(); plt.tight_layout(); plt.show()
""")
    md("## 6. Final benchmark on 100 held-out episodes\nMeans with 95% stratified bootstrap CIs (seeds, then episodes).")
    code(r"""
final = {a.upper(): [evaluate_policy(load_policy(a, SCENARIO, s, MODEL_DIR), SCENARIO, FINAL) for s in SEEDS] for a in ALGOS}
kw = dict(control_dt=0.1, episode_seconds=30)
final["PD"] = [evaluate(SCENARIO, pd_from_obs, FINAL, "waypoint", 1, "continuous", **kw)]
rng = np.random.default_rng(0)
final["Random"] = [evaluate(SCENARIO, lambda o: rng.uniform(-1, 1, o.shape[:2] + (5,)), FINAL, "waypoint", 1, "continuous", **kw)]
""" + table_code("final", '[("success", "Success (%)", 100), ("final_error", "Final error (cm)", 100), ("time_to_goal_s", "Time to goal (s)", 1), ("collisions", "Collisions / ep", 1), ("collision_free", "Collision-free (%)", 100), ("energy", "Energy Σ|u|", 1)]'))
    md("## 7. Paired statistics (same episodes for every controller)\nWilcoxon signed-rank on per-episode values averaged over seeds, Holm-corrected, plus the probability of improvement.")
    code(r"""
per = {n: {"success": np.mean([r["success"] for r in runs], 0).astype(float), "final_error": np.mean([r["final_error"] for r in runs], 0)}
       for n, runs in final.items() if n != "Random"}
pd.DataFrame(paired_tests(per, [("success", "higher"), ("final_error", "lower")])).round(4)
""")
    md("## 8. Robustness: stronger currents and sensor noise (no retraining)")
    code(r"""
rows = []
for factor, values in [("current (m/s)", [0.0, 0.15, 0.3, 0.45, 0.6]), ("obs noise σ", [0.0, 0.02, 0.05, 0.1])]:
    for v in values:
        kw2 = {"current": {"speed_range": [v, v], "random_heading": True}} if factor.startswith("current") else {"obs_noise": v}
        for a in ALGOS:
            for s in SEEDS:
                r = evaluate_policy(load_policy(a, SCENARIO, s, MODEL_DIR), SCENARIO, SWEEP, **kw2)
                rows.append({"factor": factor, "value": v, "ctrl": a.upper(), "success": r["success"].mean()})
        r = evaluate(SCENARIO, pd_from_obs, SWEEP, "waypoint", 1, "continuous", control_dt=0.1, episode_seconds=30, **kw2)
        rows.append({"factor": factor, "value": v, "ctrl": "PD", "success": r["success"].mean()})
sweep = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for axk, f in zip(ax, sweep.factor.unique()):
    for n in ["PPO", "D3QN", "PD"]:
        g = sweep[(sweep.factor == f) & (sweep.ctrl == n)].groupby("value")["success"].mean() * 100
        axk.plot(g.index, g.values, "o-", lw=2, color=COLORS[n], label=n)
    axk.set(title=f"Success vs {f}", xlabel=f, ylabel="%", ylim=(-3, 103))
ax[0].axvspan(0.3, 0.6, alpha=0.05, color="k"); ax[0].legend(); plt.tight_layout(); plt.show()
""")
    md("## 9. Trajectories (real rollouts, seed 0)")
    code(r"""
from mpl_toolkits.mplot3d import Axes3D  # noqa
ep = FINAL[:4]
recs = {a.upper(): evaluate_policy(load_policy(a, SCENARIO, SEEDS[0], MODEL_DIR), SCENARIO, ep, record=True) for a in ALGOS}
recs["PD"] = evaluate(SCENARIO, pd_from_obs, ep, "waypoint", 1, "continuous", record=True, control_dt=0.1, episode_seconds=30)
fig = plt.figure(figsize=(16, 4))
for j in range(4):
    axk = fig.add_subplot(1, 4, j + 1, projection="3d")
    for n, r in recs.items():
        t = r["traj"][:, j, 0, :3]; axk.plot(t[:, 0], t[:, 1], -t[:, 2], lw=2, color=COLORS[n], label=f"{n} ({100*r['final_error'][j]:.0f} cm)")
    g = ep[j]["targets"][0]; axk.scatter(g[0], g[1], -g[2], marker="*", s=150, color="k")
    axk.set_title(f"episode {j}", fontsize=9); axk.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")
    md(r"""
## 10. Use the trained models in the dashboard
The models are saved in `models/` with their metadata. Copy them into your local `AquaMARL/models` folder (or download the zip below). In the dashboard, open **AUVs → Trained policies → Use**, and the AUV flies with the exact policy you trained here, in the same physics.
""")
    code(r"""
import shutil
shutil.make_archive("study1_models", "zip", MODEL_DIR)
try:
    from google.colab import files; files.download("study1_models.zip")
except ImportError:
    print("saved study1_models.zip")
""")
    md(r"""
## 11. Notes and limitations
- Same algorithms and hyper-parameters as the earlier notebook. Only the environment changed, so differences between the two studies come from the richer world (contacts, terrain, sensing).
- PPO uses continuous thrust and D3QN uses 15 discrete manoeuvres. To separate *algorithm* from *action space*, also train PPO with discrete actions (`--algo ppo` with `action_type="discrete"` in `runner.py`).
- The PD controller here is **decentralised** (it only sees its own observation, like the RL agents).
- Use ≥ 5 seeds, and report CIs, for publication.
""")
    return c


def build_marl():
    c = []
    md = lambda s: c.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: c.append(nbf.v4.new_code_cell(s.strip()))
    md(r"""
# AquaMARL study 2: cooperative multi-AUV coverage, MAPPO vs QMIX vs VDN vs IQL (retrained on the full simulator)

This repeats the earlier MARL benchmark on the **AquaMARL environment**, the same engine the dashboard runs. Compared with the earlier study:
- **Full 6-DOF Girona500** instead of the 4-DOF approximation.
- **Terrain, obstacles and real contacts:** collisions are physical events, not just "closer than 1 m".
- **Sonar-fan sensing** (8 beams), plus **acoustic communication** with range limits, delay and packet loss. Teammate information comes only from received messages.

Everything else is identical, so results are comparable: same algorithms, the same 15 discrete actions for every algorithm, the same reward design (optimal-assignment potential), CTDE, the same evaluation protocol.

**Research questions:** (RQ1) performance and sample efficiency, (RQ2) safety, (RQ3) robustness to currents, noise and communication loss, (RQ4) emergent division of labour vs. a privileged oracle and a naive decentralised PD.
""")
    md(SETUP_MD); code(SETUP_CODE)
    md(r"""
## 2. Configuration
`QUICK` is a smoke test of about 15 minutes; the agents will be only partly trained. `FULL` uses 4 algorithms × 3 seeds × 4M steps, about 2.5 hours with 2 parallel workers on Colab, and faster with more cores (`workers`). Use 5+ seeds for a paper.
""")
    code(COMMON_IMPORTS + r"""
PRESET = "FULL"            # or "QUICK"
SCENARIO = "rocky_reef"
ALGOS = ["mappo", "qmix", "vdn", "iql"]
SEEDS = [0] if PRESET == "QUICK" else [0, 1, 2]
STEPS = 400_000 if PRESET == "QUICK" else 4_000_000
EVAL_EVERY = 100_000 if PRESET == "QUICK" else 250_000
N_FINAL = 200
OUT_PREFIX = f"study2_{SCENARIO}"
COLORS = {"MAPPO": "#257de0", "QMIX": "#f47230", "VDN": "#00b894", "IQL": "#f2a600", "Oracle": "#666666", "Greedy-PD": "#9ca3af", "Random": "#d1d5db"}
FINAL = eval_set(SCENARIO, "coverage", 3, N_FINAL, seed=2026)
SWEEP = eval_set(SCENARIO, "coverage", 3, 100, seed=31415)
env = AUVTaskEnv(load_scenario(SCENARIO), task="coverage", n_envs=2, n_agents=3)
print("obs per agent:", env.obs_dim, "| global state:", env.state_dim, "| actions:", env.n_actions)
""")
    md(r"""
## 3. Reference controllers
- **Oracle:** centralised. It assigns AUVs to points optimally (Hungarian algorithm) every step using the true state, then applies PD control. This is an upper reference.
- **Greedy-PD:** decentralised. Each AUV flies its own PD controller toward the point nearest to it. This is what you get *without* coordination.
- **Random:** the floor.
""")
    code(r"""
kw = dict(control_dt=0.2, episode_seconds=20)
for name, r in [("Oracle", evaluate(SCENARIO, None, FINAL[:50], "coverage", 3, env_controller=oracle, **kw)),
                ("Greedy-PD", evaluate(SCENARIO, pd_from_obs, FINAL[:50], "coverage", 3, "continuous", **kw))]:
    print(f"{name:9s} success {r['success'].mean():6.1%}  coverage {r['coverage'].mean():6.1%}  collisions/ep {r['collisions'].mean():.2f}")
""")
    md("## 4. Train (parallel and resumable)")
    code(r"""
run_jobs(ALGOS, SCENARIO, SEEDS, STEPS, out=MODEL_DIR, extra=["--eval-every", str(EVAL_EVERY)])
""")
    md("## 5. Learning curves (RQ1)")
    code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
titles = ["Team success (%)", "Coverage (%)", "Collisions / episode"]
for a in ALGOS:
    C = [np.array(json.load(open(os.path.join(MODEL_DIR, model_tag(a, SCENARIO, s) + ".json")))["curve"]) for s in SEEDS]
    x = C[0][:, 0] / 1e6
    for k in range(3):
        Y = np.stack([c[:, k + 1] for c in C]) * (100 if k < 2 else 1)
        ax[k].plot(x, Y.mean(0), lw=2, color=COLORS[a.upper()], label=a.upper()); ax[k].fill_between(x, Y.min(0), Y.max(0), color=COLORS[a.upper()], alpha=0.15)
for k in range(3): ax[k].set(title=titles[k], xlabel="env steps (M)")
ax[0].legend(); plt.tight_layout(); plt.show()
""")
    md("## 6. Final benchmark on 200 held-out scenarios (RQ1, RQ2, RQ4)")
    code(r"""
final = {a.upper(): [evaluate_policy(load_policy(a, SCENARIO, s, MODEL_DIR), SCENARIO, FINAL) for s in SEEDS] for a in ALGOS}
final["Oracle"] = [evaluate(SCENARIO, None, FINAL, "coverage", 3, env_controller=oracle, **kw)]
final["Greedy-PD"] = [evaluate(SCENARIO, pd_from_obs, FINAL, "coverage", 3, "continuous", **kw)]
rng = np.random.default_rng(0)
final["Random"] = [evaluate(SCENARIO, lambda o: rng.integers(0, 15, o.shape[:2]), FINAL, "coverage", 3, "discrete", **kw)]
""" + table_code("final", '[("success", "Success (%)", 100), ("coverage", "Coverage (%)", 100), ("final_error", "Final error (cm)", 100), ("time_to_goal_s", "Time to full coverage (s)", 1), ("collisions", "Collisions / ep", 1), ("collision_free", "Collision-free (%)", 100), ("min_separation", "Min separation (m)", 1), ("energy", "Energy Σ|u|", 1)]'))
    md("## 7. Paired statistics")
    code(r"""
per = {a.upper(): {"success": np.mean([r["success"] for r in final[a.upper()]], 0).astype(float),
                   "final_error": np.mean([r["final_error"] for r in final[a.upper()]], 0)} for a in ALGOS}
pd.DataFrame(paired_tests(per, [("success", "higher"), ("final_error", "lower")])).round(4)
""")
    md("## 8. Robustness (RQ3): currents, sensor noise, acoustic range and packet loss (no retraining)")
    code(r"""
SWEEPS = [("current (m/s)", [0.0, 0.15, 0.3, 0.45, 0.6], lambda v: {"current": {"speed_range": [v, v], "random_heading": True}}),
          ("obs noise σ", [0.0, 0.02, 0.05, 0.1], lambda v: {"obs_noise": v}),
          ("comms range (m)", [0.0, 3.0, 5.0, 8.0, 100.0], lambda v: {"comms": {"mode": "range", "range_m": v}}),
          ("packet loss", [0.0, 0.25, 0.5, 0.75], lambda v: {"comms": {"loss_prob": v}})]
rows = []
for factor, values, mk in SWEEPS:
    for v in values:
        for a in ALGOS:
            for s in SEEDS:
                r = evaluate_policy(load_policy(a, SCENARIO, s, MODEL_DIR), SCENARIO, SWEEP, **mk(v))
                rows.append({"factor": factor, "value": v, "ctrl": a.upper(), "success": r["success"].mean(), "collisions": r["collisions"].mean()})
sweep = pd.DataFrame(rows); sweep.to_csv(os.path.join(MODEL_DIR, OUT_PREFIX + "_robustness.csv"), index=False)
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for axk, (factor, values, _) in zip(ax, SWEEPS):
    for a in ALGOS:
        g = sweep[(sweep.factor == factor) & (sweep.ctrl == a.upper())].groupby("value")["success"]
        xs = np.arange(len(values)) if factor.startswith("comms") else values
        axk.plot(xs, 100 * g.mean().values, "o-", lw=2, color=COLORS[a.upper()], label=a.upper())
    if factor.startswith("comms"): axk.set_xticks(range(len(values))); axk.set_xticklabels([str(v) if v < 100 else "∞" for v in values])
    axk.set(title=f"Success vs {factor}", ylim=(-3, 103))
ax[0].legend(); plt.tight_layout(); plt.show()
""")
    md("## 9. Emergent division of labour (real rollouts, seed 0)")
    code(r"""
from mpl_toolkits.mplot3d import Axes3D  # noqa
ep = FINAL[3:4]
recs = {a.upper(): evaluate_policy(load_policy(a, SCENARIO, SEEDS[0], MODEL_DIR), SCENARIO, ep, record=True) for a in ALGOS}
recs["Oracle"] = evaluate(SCENARIO, None, ep, "coverage", 3, env_controller=oracle, record=True, **kw)
recs["Greedy-PD"] = evaluate(SCENARIO, pd_from_obs, ep, "coverage", 3, "continuous", record=True, **kw)
shades = ["#1b4f8f", "#257de0", "#8cbcf0"]
fig = plt.figure(figsize=(22, 4.5))
for j, (n, r) in enumerate(recs.items()):
    axk = fig.add_subplot(1, len(recs), j + 1, projection="3d")
    for i in range(3):
        t = r["traj"][:, 0, i, :3]; axk.plot(t[:, 0], t[:, 1], -t[:, 2], lw=2, color=shades[i]); axk.scatter(*t[0, :2], -t[0, 2], color="k", s=15)
    tg = r["targets"][0]; axk.scatter(tg[:, 0], tg[:, 1], -tg[:, 2], marker="D", s=60, color="#ec4647")
    axk.set_title(f"{n}: success={bool(r['success'][0])}, collisions={int(r['collisions'][0])}", fontsize=9)
plt.tight_layout(); plt.show()
""")
    md("## 10. Export models for the dashboard\nCopy the zip's contents into `AquaMARL/models`, then in the dashboard choose **AUVs → Trained policies → Use**.")
    code(r"""
import shutil
shutil.make_archive("study2_models", "zip", MODEL_DIR)
try:
    from google.colab import files; files.download("study2_models.zip")
except ImportError:
    print("saved study2_models.zip")
""")
    md(r"""
## 11. Limitations and threats to validity
1. Fixed team size (3 AUVs, 3 points), and a fixed-size observation layout.
2. Feed-forward networks. Recurrent agents (GRU) are a natural ablation under partial observability and communication delay.
3. The reward uses an assignment-based potential; this is a documented design choice that should be ablated.
4. Hyper-parameters are common defaults at equal network size, not tuned per algorithm.
5. The physics is the UWSim Girona500 model with penalty contacts. There are no waves or surface effects at depth, and acoustic comms use a disc model with Bernoulli loss.
""")
    return c


for name, cells in [("AquaMARL_study1_single_agent_PPO_vs_D3QN.ipynb", build_single()),
                    ("AquaMARL_study2_MARL_MAPPO_QMIX_VDN_IQL.ipynb", build_marl())]:
    nb = nbf.v4.new_notebook(); nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
    nbf.write(nb, name)
    print("wrote", name, len(cells), "cells")
