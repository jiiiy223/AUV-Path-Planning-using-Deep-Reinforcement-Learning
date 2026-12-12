# Research notebooks (retraining the earlier studies on AquaMARL)

| notebook | study | FULL runtime (Colab, 2 cores) |
|---|---|---|
| `AquaMARL_study1_single_agent_PPO_vs_D3QN.ipynb` | single AUV, reach & hold, PPO vs D3QN vs PD | ~30–40 min (3 seeds × 1.5M steps) |
| `AquaMARL_study2_MARL_MAPPO_QMIX_VDN_IQL.ipynb` | 3 AUVs, cooperative coverage, MAPPO vs QMIX vs VDN vs IQL vs oracle vs greedy PD | ~2.5 h (3 seeds × 4M steps) |

**Colab:** upload `AquaMARL.zip` (the whole project) with the file panel, open a notebook, and choose Runtime → Run all.
**Local (Windows/Linux):** activate the project's `.venv`, start Jupyter in this folder, and Run all.
Set `PRESET = "QUICK"` for a short smoke test. Set `USE_DRIVE = True` on Colab so long runs can resume after a disconnect.

The trained models land in `models/`. Copy them into your local `AquaMARL/models` folder and use them in the dashboard (AUVs → Trained policies → Use).

`build_notebooks.py` regenerates both notebooks from source.
