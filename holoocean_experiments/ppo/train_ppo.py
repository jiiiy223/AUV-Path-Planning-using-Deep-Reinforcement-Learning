"""
Train PPO on AUVNavigationEnv (range-sensor observation, random obstacle layouts).

Run from the client folder (venv active):
    python ppo/train_ppo.py --no-viewport                      # 60 000 steps
    python ppo/train_ppo.py --total-steps 300000 --no-viewport
    python ppo/train_ppo.py --no-viewport --resume ppo/models/ppo_random/ppo_latest.pth --total-steps 300000

Outputs (run name = --run-name, default ppo_random):
    ppo/models/<run>/ppo_latest.pth, ppo_best.pth
    results/<run>/log.csv (one row per episode), updates_log.csv (one row per PPO update), eval_log.csv
    Graphs: python environment/analyze_training.py results/<run>

PPO is on-policy: it collects --n-steps steps with the current policy, updates, then throws
the data away. Episodes can continue across updates. Ctrl+C saves the latest model.
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "environment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auv_gym_env import AUVNavigationEnv
from ppo_agent import PPOAgent, checkpoint_state_dim
from rollout_buffer import RolloutBuffer

REWARD_SCALE = 0.1   # rewards are +-100 on terminal events; logged rewards stay unscaled

LOG_HEADER = ["episode", "total_steps", "ep_steps", "reward", "success",
              "collision", "final_distance", "entropy", "avg_loss"]


def evaluate(env, agent, seeds):
    """Greedy evaluation (most likely action) on fixed layout seeds."""
    rewards, successes, collisions = [], 0, 0
    for seed in seeds:
        state, _ = env.reset(options={"layout_seed": seed})
        total, info = 0.0, {}
        while True:
            action, _, _ = agent.select_action(state, deterministic=True)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
        rewards.append(total)
        successes += int(info["goal_reached"])
        collisions += int(info["collision"])
    n = len(seeds)
    return float(np.mean(rewards)), successes / n, collisions / n


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_dir = ROOT / "ppo" / "models" / args.run_name
    result_dir = ROOT / "results" / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    latest_path = model_dir / "ppo_latest.pth"
    best_path = model_dir / "ppo_best.pth"
    log_path = result_dir / "log.csv"
    updates_path = result_dir / "updates_log.csv"
    eval_log_path = result_dir / "eval_log.csv"

    env = AUVNavigationEnv(show_viewport=not args.no_viewport, layout=args.layout,
                           range_noise_std=args.noise, dropout_prob=args.dropout,
                           dynamic=args.dynamic, moving_obstacles=args.n_moving,
                           current_max=args.current)
    env.max_steps = args.max_steps
    obs_dim = env.observation_space.shape[0]

    if args.resume:
        saved_dim = checkpoint_state_dim(args.resume)
        if saved_dim != obs_dim:
            env.close()
            raise SystemExit(f"\nCannot resume: model expects {saved_dim} observation values, "
                             f"environment gives {obs_dim}. Start a new run.")

    agent = PPOAgent(
        obs_dim=obs_dim,
        n_actions=7,
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip,
        entropy_coef=args.ent_coef,
        value_coef=0.5,
        epochs=args.epochs,
        minibatch_size=args.minibatch,
        target_kl=args.target_kl,
    )
    buffer = RolloutBuffer(args.n_steps, obs_dim)

    episode, total_steps, update_count = 0, 0, 0
    best_key = (-1.0, -float("inf"))
    append_log = False

    if args.resume:
        extra = agent.load(args.resume)
        episode = int(extra.get("episode", 0))
        total_steps = int(extra.get("total_steps", 0))
        update_count = int(extra.get("update_count", 0))
        best_key = tuple(extra.get("best_key", best_key))
        append_log = log_path.exists()
        print(f"Resuming: episode {episode}, {total_steps} steps, {update_count} updates")

    mode = "a" if append_log else "w"
    csv_file = open(log_path, mode, newline="")
    writer = csv.writer(csv_file)
    updates_file = open(updates_path, mode, newline="")
    updates_writer = csv.writer(updates_file)
    if not append_log:
        writer.writerow(LOG_HEADER)
        updates_writer.writerow(["update", "total_steps", "policy_loss", "value_loss",
                                 "entropy", "approx_kl", "clipfrac", "stopped_early", "lr"])
        with open(eval_log_path, "w", newline="") as f:
            csv.writer(f).writerow(["update", "total_steps", "mean_reward",
                                    "success_rate", "collision_rate"])

    eval_seeds = [90001 + i for i in range(args.eval_episodes)]
    recent_success = []
    last_entropy, last_loss = float(np.log(7)), float("nan")

    print(f"Run '{args.run_name}' | layout: {args.layout} | {obs_dim} observation values | "
          f"{args.n_steps} steps per update | target {args.total_steps} steps")

    def new_episode():
        print("Launching simulator ...", flush=True)
        t0 = time.time()
        s, _ = env.reset()
        print(f"Episode {episode + 1} running (reset took {time.time() - t0:.0f}s)", flush=True)
        return s

    state = None
    ep_reward, ep_steps, ep_start = 0.0, 0, time.time()

    try:
        state = new_episode()
        ep_reward, ep_steps, ep_start = 0.0, 0, time.time()

        while total_steps < args.total_steps:

            # ---------------- collect a rollout ----------------
            buffer.reset()
            for _ in range(args.n_steps):
                action, logprob, value = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)

                scaled = reward * REWARD_SCALE
                done = terminated or truncated
                if truncated and not terminated:
                    # time limit, not a real ending: keep the future value
                    scaled += args.gamma * agent.value(next_state)

                buffer.add(state, action, logprob, scaled, value, done)

                ep_reward += reward
                ep_steps += 1
                total_steps += 1
                state = next_state

                if args.heartbeat and ep_steps % args.heartbeat == 0:
                    print(f"   step {ep_steps:03d} | dist {info['distance_to_goal']:5.2f} m | "
                          f"{time.time() - ep_start:.0f}s elapsed", flush=True)

                if done:
                    episode += 1
                    success, collision = int(info["goal_reached"]), int(info["collision"])
                    recent_success.append(success)
                    recent_success = recent_success[-20:]

                    writer.writerow([episode, total_steps, ep_steps, f"{ep_reward:.3f}", success,
                                     collision, f"{info['distance_to_goal']:.3f}",
                                     f"{last_entropy:.4f}", f"{last_loss:.5f}"])
                    csv_file.flush()

                    print(f"Ep {episode:03d} | steps {ep_steps:03d} | R {ep_reward:9.2f} | "
                          f"dist {info['distance_to_goal']:5.2f} | goal {bool(success)} | "
                          f"col {bool(collision)} | succ(20) {np.mean(recent_success):.0%} | "
                          f"total steps {total_steps}/{args.total_steps} | "
                          f"{time.time() - ep_start:.0f}s", flush=True)

                    if total_steps >= args.total_steps:
                        break
                    state = new_episode()
                    ep_reward, ep_steps, ep_start = 0.0, 0, time.time()

            if len(buffer) == 0:
                break

            # ---------------- PPO update ----------------
            last_value = agent.value(state)
            buffer.compute_gae(last_value, args.gamma, args.gae_lambda)

            lr = args.lr
            if not args.no_anneal:
                lr = args.lr * max(0.1, 1.0 - total_steps / args.total_steps)
            agent.set_lr(lr)

            stats = agent.update(buffer)
            update_count += 1
            last_entropy = stats["entropy"]
            last_loss = stats["policy_loss"] + 0.5 * stats["value_loss"]

            updates_writer.writerow([update_count, total_steps, f"{stats['policy_loss']:.5f}",
                                     f"{stats['value_loss']:.5f}", f"{stats['entropy']:.4f}",
                                     f"{stats['kl']:.5f}", f"{stats['clipfrac']:.3f}",
                                     int(stats["stopped_early"]), f"{lr:.6f}"])
            updates_file.flush()

            print(f"[UPDATE {update_count}] steps {total_steps} | policy {stats['policy_loss']:.4f} | "
                  f"value {stats['value_loss']:.4f} | entropy {stats['entropy']:.3f} | "
                  f"kl {stats['kl']:.4f} | clipfrac {stats['clipfrac']:.2f}"
                  f"{' | stopped early' if stats['stopped_early'] else ''}", flush=True)

            extra = {"episode": episode, "total_steps": total_steps,
                     "update_count": update_count, "best_key": best_key}
            agent.save(str(latest_path), extra)

            # ---------------- greedy evaluation ----------------
            if args.eval_every and update_count % args.eval_every == 0:
                mean_r, succ, coll = evaluate(env, agent, eval_seeds)
                print(f"   [EVAL] mean reward {mean_r:.2f} | success {succ:.0%} | collision {coll:.0%}",
                      flush=True)
                with open(eval_log_path, "a", newline="") as f:
                    csv.writer(f).writerow([update_count, total_steps, f"{mean_r:.3f}", succ, coll])
                if (succ, mean_r) > best_key:
                    best_key = (succ, mean_r)
                    extra["best_key"] = best_key
                    agent.save(str(best_path), extra)
                    print("   [EVAL] new best model", flush=True)

                # evaluation used the simulator, so start a fresh training episode
                if total_steps < args.total_steps:
                    state = new_episode()
                    ep_reward, ep_steps, ep_start = 0.0, 0, time.time()

    except KeyboardInterrupt:
        print("\nInterrupted by user - saving latest model.")
    finally:
        agent.save(str(latest_path), {"episode": episode, "total_steps": total_steps,
                                       "update_count": update_count, "best_key": best_key})
        csv_file.close()
        updates_file.close()
        env.close()

    print("\n========== TRAINING STOPPED ==========")
    print("Log:   ", log_path)
    print("Latest:", latest_path)
    print("Best:  ", best_path)
    print(f"Graphs: python environment/analyze_training.py results/{args.run_name}")
    print(f"Test:   python ppo/test_ppo.py --run-name {args.run_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=60000, help="environment steps to train for")
    parser.add_argument("--n-steps", type=int, default=512, help="steps collected per PPO update")
    parser.add_argument("--max-steps", type=int, default=200, help="env steps per episode")
    parser.add_argument("--layout", choices=["random", "fixed"], default="random")
    parser.add_argument("--run-name", type=str, default="ppo_random")
    parser.add_argument("--dynamic", action="store_true",
                        help="moving obstacles + ocean current (observation becomes 35 values)")
    parser.add_argument("--n-moving", type=int, default=3, help="number of moving obstacles")
    parser.add_argument("--current", type=float, default=0.1, help="max current speed in m/s")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="sensor noise std in metres (e.g. 0.15); 0 = perfect sensor")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="probability a ray reading is missed (e.g. 0.02)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-anneal", action="store_true", help="keep the learning rate constant")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--eval-every", type=int, default=5, help="updates between evaluations (0 = off)")
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-viewport", action="store_true")
    parser.add_argument("--heartbeat", type=int, default=50, help="print progress every N steps (0 = off)")
    train(parser.parse_args())