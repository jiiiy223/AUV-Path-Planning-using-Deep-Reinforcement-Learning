"""Experiment utilities for the research notebooks: parallel resumable training jobs, fixed
evaluation sets, stratified bootstrap CIs and paired, multiple-comparison-corrected tests."""
import itertools, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
from scipy import stats
from ..world.scenario import load_scenario
from ..envs.tasks import AUVTaskEnv
from .evaluation import evaluate
from .policies import LoadedPolicy

TASK = {"ppo": "waypoint", "d3qn": "waypoint", "mappo": "coverage", "qmix": "coverage", "vdn": "coverage", "iql": "coverage"}


def model_tag(algo, scenario, seed, n_agents=None):
    N = n_agents or (1 if TASK[algo] == "waypoint" else 3)
    return f"{algo}_{scenario}_{TASK[algo]}_N{N}_seed{seed}"


def _job(args):
    algo, scenario, seed, steps, out, extra = args
    import torch
    torch.set_num_threads(1)
    from .runner import main
    log_path = os.path.join(out, model_tag(algo, scenario, seed) + ".log")
    with open(log_path, "w") as f:
        def log(m):
            f.write(m + "\n"); f.flush()
        argv = ["--algo", algo, "--scenario", scenario, "--seed", str(seed), "--steps", str(steps), "--out", out] + list(extra)
        main(argv, log=log)
    return model_tag(algo, scenario, seed)


def run_jobs(algos, scenario, seeds, steps, out="models", workers=None, extra=(), poll=120):
    """Train every (algo, seed) in parallel worker processes; finished models are skipped (resumable)."""
    os.makedirs(out, exist_ok=True)
    workers = workers or max(1, min(os.cpu_count() or 1, 4))
    jobs = [(a, scenario, s, steps, out, tuple(extra)) for s in seeds for a in algos]
    todo = [j for j in jobs if not any(os.path.exists(os.path.join(out, model_tag(j[0], scenario, j[2]) + ext)) for ext in (".pt", ".zip"))]
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to train with {workers} workers")
    t0 = time.time()
    if not todo:
        return
    # fork on Linux/Colab; spawn on Windows/macOS (the job function lives in this importable module)
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        futs = {ex.submit(_job, j): j for j in todo}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=poll, return_when=FIRST_COMPLETED)
            for f in done:
                print(f"  finished {f.result()} at {(time.time() - t0) / 60:.1f} min")
            for f in pending:
                j = futs[f]; lp = os.path.join(out, model_tag(j[0], scenario, j[2]) + ".log")
                if os.path.exists(lp) and os.path.getsize(lp):
                    print("   ", open(lp).read().strip().splitlines()[-1])
    print(f"all jobs done in {(time.time() - t0) / 60:.1f} min")


def load_policy(algo, scenario, seed, out="models"):
    base = os.path.join(out, model_tag(algo, scenario, seed))
    return LoadedPolicy(base + (".zip" if algo == "ppo" else ".pt"))


def eval_set(scenario, task, n_agents, n, seed):
    s = load_scenario(scenario) if isinstance(scenario, str) else scenario
    return AUVTaskEnv(s, task=task, n_envs=1, n_agents=n_agents).sample_episodes(n, np.random.default_rng(seed))


def evaluate_policy(pol, scenario, episodes, **env_kw):
    s = load_scenario(scenario) if isinstance(scenario, str) else scenario
    kw = dict(control_dt=pol.control_dt, episode_seconds=pol.episode_seconds)
    kw.update(env_kw)
    return evaluate(s, pol.actions, episodes, pol.task, pol.n_agents, pol.action_type, **kw)


def boot_ci(per_seed, n=2000, rng=None):
    """Stratified bootstrap: resample seeds, then episodes within each seed. Returns (mean, lo, hi)."""
    rng = rng or np.random.default_rng(0)
    per_seed = [np.asarray(v, float)[~np.isnan(np.asarray(v, float))] for v in per_seed]
    per_seed = [v for v in per_seed if len(v)]
    if not per_seed:
        return np.nan, np.nan, np.nan
    point = np.mean(np.concatenate(per_seed))
    bs = [np.mean(np.concatenate([rng.choice(per_seed[i], len(per_seed[i])) for i in rng.integers(0, len(per_seed), len(per_seed))]))
          for _ in range(n)]
    return point, *np.percentile(bs, [2.5, 97.5])


def paired_tests(per_scenario, metrics):
    """per_scenario[algo][metric] -> array over scenarios (averaged over seeds).
    metrics: list of (name, 'higher'|'lower'). Wilcoxon signed-rank + Holm correction + P(X better than Y)."""
    algos = list(per_scenario)
    rows = []
    for metric, better in metrics:
        block, ps = [], []
        for x, y in itertools.combinations(algos, 2):
            dx, dy = per_scenario[x][metric], per_scenario[y][metric]
            ok = ~(np.isnan(dx) | np.isnan(dy)); dx, dy = dx[ok], dy[ok]
            try:
                p = stats.wilcoxon(dx, dy, zero_method="zsplit").pvalue
            except ValueError:
                p = 1.0
            diff = dx - dy if better == "higher" else dy - dx
            block.append({"metric": metric, "X vs Y": f"{x} vs {y}", "mean X": dx.mean(), "mean Y": dy.mean(),
                          "P(X better)": np.mean(diff > 0) + 0.5 * np.mean(diff == 0), "p (raw)": p})
            ps.append(p)
        order = np.argsort(ps); m = len(ps); run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * ps[i])); block[i]["p (Holm)"] = run
            block[i]["significant"] = run < 0.05
        rows += block
    return rows
