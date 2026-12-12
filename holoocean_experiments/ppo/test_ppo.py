"""
Evaluate a trained PPO policy on unseen obstacle layouts.

    python ppo/test_ppo.py                              # best model, 10 random layouts
    python ppo/test_ppo.py --layout fixed               # the hand-made centre-blocked scene
    python ppo/test_ppo.py --episodes 20 --watch
    python ppo/test_ppo.py --stochastic                 # sample actions instead of taking the most likely

Random layouts use seeds 50001, 50002, ... (never seen in training; same seeds as test_d3qn.py,
so PPO and D3QN are compared on identical layouts).
Outputs in results/<run>/:  test_<layout>.csv, topview_<layout>.png, sideview_<layout>.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "environment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auv_gym_env import AUVNavigationEnv
from eval_utils import plot_views
from ppo_agent import PPOAgent, checkpoint_state_dim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="ppo_random")
    parser.add_argument("--model", default=None, help="default: ppo/models/<run-name>/ppo_best.pth")
    parser.add_argument("--layout", choices=["random", "fixed"], default="random")
    parser.add_argument("--dynamic", action="store_true",
                        help="moving obstacles + ocean current (observation becomes 35 values)")
    parser.add_argument("--n-moving", type=int, default=3, help="number of moving obstacles")
    parser.add_argument("--current", type=float, default=0.1, help="max current speed in m/s")
    parser.add_argument("--noise", type=float, default=0.0, help="sensor noise std in metres")
    parser.add_argument("--dropout", type=float, default=0.0, help="ray miss probability")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed-base", type=int, default=50000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--watch", action="store_true",
                        help="show the simulator window at real-time speed")
    args = parser.parse_args()

    model_path = Path(args.model) if args.model else \
        ROOT / "ppo" / "models" / args.run_name / "ppo_best.pth"
    if not model_path.exists():
        raise SystemExit(f"\nModel not found: {model_path}\n"
                         f"Use --model ppo/models/{args.run_name}/ppo_latest.pth for the latest checkpoint.")

    env = AUVNavigationEnv(show_viewport=True, real_time=args.watch, layout=args.layout,
                           range_noise_std=args.noise, dropout_prob=args.dropout,
                           dynamic=args.dynamic, moving_obstacles=args.n_moving,
                           current_max=args.current)
    env.max_steps = args.max_steps

    model_dim = checkpoint_state_dim(str(model_path))
    env_dim = env.observation_space.shape[0]
    if model_dim != env_dim:
        env.close()
        raise SystemExit(f"\nMODEL / ENVIRONMENT MISMATCH: model expects {model_dim} observation "
                         f"values, environment gives {env_dim}.")

    agent = PPOAgent(obs_dim=env_dim, n_actions=7)
    agent.load(str(model_path), load_optimizer=False)

    records = []
    out_dir = ROOT / "results" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for ep in range(1, args.episodes + 1):
            state, info = env.reset(options={"layout_seed": args.seed_base + ep})
            traj = [np.asarray(info["position"])]
            moving0, velocity0 = env._moving.copy(), env._velocities.copy()
            current0 = float(np.linalg.norm(env.current))
            total = 0.0

            while True:
                action, _, _ = agent.select_action(state, deterministic=not args.stochastic)
                state, reward, terminated, truncated, info = env.step(action)
                traj.append(np.asarray(info["position"]))
                total += reward
                if terminated or truncated:
                    break

            traj = np.array(traj)
            path_len = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))

            records.append({
                "episode": ep, "traj": traj,
                "success": bool(info["goal_reached"]),
                "collision": bool(info["collision"]),
                "out_of_bounds": bool(info.get("out_of_bounds", False)),
                "reward": total, "steps": len(traj) - 1, "path_length": path_len,
                "final_distance": info["distance_to_goal"],
                "straight_blocked": env.layout_info["straight_path_clearance"] < env.collision_distance,
                "centres": [c.copy() for c in env.obstacle_positions],
                "scales": [list(s) for s in env.obstacle_scales],
                "start": env.start.copy(), "goal": env.goal.copy(),
                "moving": moving0, "velocity": velocity0, "current": current0,
            })

            r = records[-1]
            outcome = "GOAL" if r["success"] else ("COLLISION" if r["collision"] else
                                                    ("OUT-OF-BOUNDS" if r["out_of_bounds"] else "TIMEOUT"))
            print(f"Episode {ep:02d} | {outcome:<13} | reward {total:8.2f} | steps {r['steps']:03d} | "
                  f"path {path_len:6.2f} m | final dist {r['final_distance']:5.2f} m | "
                  f"straight path blocked: {r['straight_blocked']}"
                  + (f" | moving {int(r['moving'].sum())} | current {r['current']:.2f} m/s"
                     if env.dynamic else ""))
    finally:
        env.close()

    if not records:
        return

    n = len(records)
    ok = np.array([r["success"] for r in records])
    blocked = np.array([r["straight_blocked"] for r in records])

    print("\n========== EVALUATION SUMMARY (PPO) ==========")
    print(f"Layout:          {args.layout}  ({n} episodes, model: {model_path.name})")
    print(f"Success rate:    {ok.mean():.0%}")
    print(f"Collision rate:  {np.mean([r['collision'] for r in records]):.0%}")
    print(f"Timeout rate:    {np.mean([not r['success'] and not r['collision'] and not r['out_of_bounds'] for r in records]):.0%}")
    if blocked.any():
        print(f"  success when straight path blocked: {ok[blocked].mean():.0%} ({blocked.sum()} episodes)")
    if (~blocked).any():
        print(f"  success when straight path clear:   {ok[~blocked].mean():.0%} ({(~blocked).sum()} episodes)")
    print(f"Mean reward:     {np.mean([r['reward'] for r in records]):.2f}")
    if ok.any():
        print(f"Mean steps (successful):       {np.mean([r['steps'] for r in records if r['success']]):.1f}")
        print(f"Mean path length (successful): {np.mean([r['path_length'] for r in records if r['success']]):.2f} m "
              f"(straight line = 20 m)")

    csv_path = out_dir / f"test_{args.layout}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "success", "collision", "out_of_bounds", "reward", "steps",
                    "path_length", "final_distance", "straight_path_blocked"])
        for r in records:
            w.writerow([r["episode"], int(r["success"]), int(r["collision"]), int(r["out_of_bounds"]),
                        f"{r['reward']:.2f}", r["steps"], f"{r['path_length']:.2f}",
                        f"{r['final_distance']:.2f}", int(r["straight_blocked"])])
    print("Saved:", csv_path)

    try:
        plot_views(records, args.layout, out_dir)
    except ImportError:
        print("pip install matplotlib to get the trajectory plots")


if __name__ == "__main__":
    main()