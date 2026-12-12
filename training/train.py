"""Train any AquaMARL learner on any scenario, headless, with the authoritative Girona500 physics.

Examples
  python training/train.py --algo mappo --scenario rocky_reef --steps 4000000 --seed 0
  python training/train.py --algo qmix  --scenario harbour_structures --agents 3
  python training/train.py --algo ppo   --scenario open_water_flat --steps 1000000
  python training/train.py --algo d3qn  --scenario open_water_flat --steps 1000000
Outputs models/<algo>_<scenario>_<task>_N<agents>_seed<seed>.(pt|zip) plus a .json with the learning
curve and the exact configuration. Load them in the dashboard (AUVs page -> Trained policies)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aquamarl.learning.runner import main

if __name__ == "__main__":
    main()
