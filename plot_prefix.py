"""Draw fig_auroc_vs_prefix.png from the fold scores that prefix_exp.py saved."""

import json

import numpy as np
from matplotlib.figure import Figure

from prefix_exp import SCORES

FIGURE = SCORES.with_name("fig_auroc_vs_prefix.png")
SERIES, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"


def draw(scores):
    curve = {int(k.rstrip("%")): v["modes"] for k, v in scores.items() if k != "config"}
    percents = sorted(curve)
    folds = np.array([curve[k] for k in percents])
    means = folds.mean(axis=1)
    control = np.mean(scores["config"]["modes"])

    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.axhline(control, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.errorbar(
        percents, means, yerr=folds.std(axis=1, ddof=1),
        color=SERIES, linewidth=2, marker="o", markersize=8, capsize=4, zorder=2,
    )  # fmt: skip
    ax.annotate(
        f"TF-IDF + LR: {means[-1]:.3f}", (percents[-1], means[-1]),
        xytext=(0, 14), textcoords="offset points", ha="right", color=INK,
    )  # fmt: skip
    ax.annotate(
        f"Control, configuration name only: {control:.3f}", (percents[-1], control),
        xytext=(0, -18), textcoords="offset points", ha="right", color=MUTED,
    )  # fmt: skip

    ax.set_title("Failure prediction barely improves with more of the trace", loc="left", color=INK)
    ax.set_xlabel("% of the trace observed (characters)", color=MUTED)
    ax.set_ylabel("Macro AUROC, 14 failure modes (mean ± SD, 5 folds)", color=MUTED)
    ax.set_xticks(percents)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    return fig


def main():
    draw(json.loads(SCORES.read_text(encoding="utf-8"))).savefig(FIGURE, dpi=200)
    print(f"wrote {FIGURE}")


if __name__ == "__main__":
    main()
