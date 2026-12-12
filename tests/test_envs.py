import numpy as np
from aquamarl.world.scenario import load_scenario
from aquamarl.envs.tasks import AUVTaskEnv
from aquamarl.envs.adapters import AquaMARLParallelEnv, SB3VecEnv


def test_pettingzoo_api():
    from pettingzoo.test import parallel_api_test
    env = AquaMARLParallelEnv(load_scenario("rocky_reef"), task="coverage", n_agents=3, episode_seconds=4.0)
    parallel_api_test(env, num_cycles=30)
    assert env.state().shape == (env.core.state_dim,)


def test_sb3_vecenv_runs_ppo():
    from stable_baselines3 import PPO
    venv = SB3VecEnv(load_scenario("open_water_flat"), n_envs=4, episode_seconds=3.0, control_dt=0.1)
    model = PPO("MlpPolicy", venv, n_steps=64, batch_size=64, n_epochs=1, verbose=0, device="cpu")
    model.learn(512)


def test_fixed_episodes_reproducible():
    s = load_scenario("harbour_structures")
    env = AUVTaskEnv(s, task="coverage", n_envs=2, n_agents=3)
    eps = env.sample_episodes(2, np.random.default_rng(5))
    o1, _ = env.reset(eps); r1 = [env.step(np.ones((2, 3), int))[2] for _ in range(5)]
    o2, _ = env.reset(eps); r2 = [env.step(np.ones((2, 3), int))[2] for _ in range(5)]
    assert np.allclose(o1, o2) and np.allclose(r1, r2)


def test_targets_clear_of_obstacles_and_seabed():
    for name in ["rocky_reef", "harbour_structures", "shipwreck_site", "trench_survey"]:
        env = AUVTaskEnv(load_scenario(name), task="coverage", n_envs=1, n_agents=3)
        for e in env.sample_episodes(20, np.random.default_rng(0)):
            for p in np.concatenate([e["targets"], e["starts"]]):
                assert env.world.terrain.depth_at(p[0], p[1]) - p[2] >= 1.5
