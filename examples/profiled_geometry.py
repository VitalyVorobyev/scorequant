"""Draw the exact convex-cell obstruction from the paper's six-atom fixture."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Compare the best deterministic and convex partitions at identical scales."""
    data = json.loads(
        (ROOT / "tests/fixtures/counterexamples/CE-DS-CONVEX-CELLS-001.json").read_text()
    )
    points = np.asarray(data["scores"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    colors = ("#146496", "#b44113", "#117457")
    for ax, key, title in zip(
        axes,
        ("labels", "best_convex_labels"),
        ("Best deterministic partition", "Best convex partition"),
        strict=True,
    ):
        labels = np.asarray(data[key])
        if key == "labels":
            ax.fill(*points[[0, 1, 5]].T, color=colors[0], alpha=0.14)
            ax.plot(*points[[0, 1, 5, 0]].T, color=colors[0], lw=1.4)
        else:
            for x in (-20, 20):
                ax.axvline(x, color="#48515b", ls="--", lw=1.2)
        for label, marker in enumerate(("o", "s", "^")):
            ax.scatter(
                *points[labels == label].T,
                color=colors[label],
                s=85,
                marker=marker,
                edgecolor="white",
                linewidth=1,
                zorder=4,
                label=f"Cell {label + 1}",
            )
        for i, point in enumerate(points):
            ax.annotate(
                str(i + 1),
                point,
                xytext=((-12, -1) if i == 4 else (-12 if i in (0, 1, 5) else 7, 5)),
                textcoords="offset points",
                weight="bold",
                fontsize=11,
            )
        ax.set(xlim=(-39, 34), ylim=(-16, 15), xlabel="Score for the parameter of interest")
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Nuisance score")
    axes[0].legend(loc="upper left", frameon=False)
    fig.savefig(ROOT / "research/paper/profiled-geometry.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
