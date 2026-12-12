# Preliminary HoloOcean PPO experiment

Independent of the AquaMARL physics engine. The supplied environment uses the PierHarbor-Hovering scenario, randomized or fixed obstacle layouts, 14 virtual range rays, optional moving obstacles and a current represented by thruster bias. Observations have 21 features in static mode and 35 in dynamic mode. PPO selects one of seven discrete actions.

## Setup

Install a compatible licensed/authorized HoloOcean client and world assets, including PierHarbor-Hovering, following the simulator's installation instructions. Install numpy, torch, gymnasium and matplotlib in that environment. No simulator binaries are included.

From this directory:

```bash
python ppo/train_ppo.py --dynamic --run-name new_dynamic --total-steps 60000 --no-viewport
python ppo/test_ppo.py --dynamic --run-name ppo_dynamic --episodes 10
```

Use a fresh run name to avoid overwriting supplied logs/checkpoints. The supplied evaluator referenced a missing plotting helper; a replacement is included for top/side trajectory plots. It displays the recorded obstacle positions, not complete moving-obstacle trajectories.

## Supplied run

See [raw logs and diagnostics](results/ppo_dynamic/). The supplied summary reports 313 training episodes, 30,053 environment steps and 58 updates; training success was 14% overall and 24% in the last 50 episodes. The best periodic greedy evaluation was 33% success over three episodes; most recorded evaluations had zero successes. These are preliminary, not proof of robust navigation. No independent execution or provenance audit was performed. The logs are retained as supplied.
