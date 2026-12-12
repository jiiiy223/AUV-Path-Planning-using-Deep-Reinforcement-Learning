"""Trajectory plots for the supplied PPO evaluator (new repository helper)."""
from pathlib import Path
import math

def plot_views(records, layout, out_dir):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    if not records:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = min(3, len(records))
    rows = math.ceil(len(records) / cols)
    for name, axes in (("topview", (0, 1)), ("sideview", (0, 2))):
        a, b = axes
        fig, axs = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), squeeze=False)
        for ax, r in zip(axs.flat, records):
            for c, s in zip(r["centres"], r["scales"]):
                ax.add_patch(Rectangle((c[a]-s[a]/2, c[b]-s[b]/2), s[a], s[b],
                                       color="gray", alpha=.25))
            t = r["traj"]
            ax.plot(t[:,a], t[:,b], color="tab:blue")
            ax.scatter(r["start"][a], r["start"][b], color="green", label="Start")
            ax.scatter(r["goal"][a], r["goal"][b], color="red", marker="*", label="Goal")
            ax.set_title(f"Episode {r['episode']} | {'Goal' if r['success'] else 'Not reached'}")
            ax.set_xlabel("XYZ"[a]+" (m)")
            ax.set_ylabel("XYZ"[b]+" (m)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=.2)
        for ax in list(axs.flat)[len(records):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_{layout}.png", dpi=150)
        plt.close(fig)
