"""Training entry point shared by the CLI (training/train.py), the Colab notebooks and the dashboard."""
import argparse, json, os, time
import numpy as np, torch
from ..world.scenario import load_scenario
from ..envs.tasks import AUVTaskEnv
from ..envs.adapters import SB3VecEnv
from .marl import MAPPO, ValueFactorisation, set_seed
from .single import D3QN
from .evaluation import evaluate, summary_single, summary_marl


def main(argv=None, log=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["ppo", "d3qn", "mappo", "qmix", "vdn", "iql"])
    ap.add_argument("--scenario", default="open_water_flat")
    ap.add_argument("--agents", type=int, default=None, help="default: 1 for ppo/d3qn, 3 for MARL")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--out", default="models")
    a = ap.parse_args(argv)
    single = a.algo in ("ppo", "d3qn")
    N = a.agents or (1 if single else 3)
    task = "waypoint" if single else "coverage"
    action_type = "continuous" if a.algo == "ppo" else "discrete"
    control_dt, episode_s = (0.1, 30.0) if single else (0.2, 20.0)
    steps = a.steps or (1_000_000 if single else 4_000_000)
    torch.set_num_threads(1); set_seed(a.seed)
    scn = load_scenario(a.scenario)
    env_kw = dict(control_dt=control_dt, episode_seconds=episode_s)
    curve_eps = AUVTaskEnv(scn, task=task, n_envs=1, n_agents=N).sample_episodes(32, np.random.default_rng(777))
    tag = f"{a.algo}_{a.scenario}_{task}_N{N}_seed{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.algo == "ppo":
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        venv = SB3VecEnv(scn, n_envs=a.n_envs, seed=a.seed, **env_kw)
        model = PPO("MlpPolicy", venv, n_steps=300, batch_size=1200, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                    learning_rate=3e-4, clip_range=0.2, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, device="cpu", verbose=0)
        curve = []

        class CB(BaseCallback):
            def __init__(s):
                super().__init__(); s.nxt = a.eval_every

            def _on_step(s):
                if s.num_timesteps >= s.nxt:
                    s.nxt += a.eval_every
                    pol = lambda o: s.model.predict(o[:, 0], deterministic=True)[0][:, None, :]
                    r = summary_single(evaluate(scn, pol, curve_eps, task, 1, "continuous", **env_kw))
                    curve.append((s.num_timesteps, *r))
                    log(f"  [PPO] {s.num_timesteps:>8d} steps | success {r[0]:6.1%} | error {r[1]:.3f} m | {time.time()-t0:.0f}s")
                return True
        model.learn(steps, callback=CB())
        model.save(os.path.join(a.out, tag + ".zip"))
    else:
        env = AUVTaskEnv(scn, task=task, n_envs=a.n_envs, n_agents=N, action_type="discrete", seed=a.seed, **env_kw)
        if a.algo == "d3qn":
            agent = D3QN(env.obs_dim)
            ev = lambda ag: summary_single(evaluate(scn, ag.policy, curve_eps, task, 1, "discrete", **env_kw))
            curve = agent.train(env, steps, ev, a.eval_every, log=log)
            net = agent.q
        else:
            agent = MAPPO(env.obs_dim, env.state_dim, N) if a.algo == "mappo" else \
                ValueFactorisation(env.obs_dim, env.state_dim, N, mixer=a.algo)
            ev = lambda ag: summary_marl(evaluate(scn, ag.policy, curve_eps, task, N, "discrete", **env_kw))
            kw = {} if a.algo == "mappo" else dict(learning_starts=10_000, train_every=1, eps_frac=0.4)
            curve = agent.train(env, steps, ev, a.eval_every, log=log, **kw)
            net = agent.actor if a.algo == "mappo" else agent.q
        torch.save({"net": net.state_dict(), "obs_dim": env.obs_dim, "net_type": "dueling" if a.algo == "d3qn" else "mlp"},
                   os.path.join(a.out, tag + ".pt"))
    meta = {"algo": a.algo, "scenario": a.scenario, "task": task, "n_agents": N, "action_type": action_type, "seed": a.seed,
            "steps": steps, "env": env_kw, "curve": [list(map(float, c)) for c in curve], "train_time_s": time.time() - t0}
    json.dump(meta, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    log(f"saved {tag} in {time.time()-t0:.0f}s")
    return os.path.join(a.out, tag)


