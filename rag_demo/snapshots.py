"""Static UMAP views for notebook readers without a JavaScript renderer."""

from io import BytesIO

import numpy as np
from IPython.display import Image
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

INK = "#132d49"
BLUE = "#215bd5"
GREEN = "#007653"
ORANGE = "#e65b12"


def umap_snapshot(xy, question, rankings, facts, *, zoom=False):
    """Compare rankings on fixed coordinates. Keys in facts are passage rows."""
    fig = Figure(figsize=(9, 4.8), facecolor="white")
    axes = fig.subplots(1, len(rankings), squeeze=False)[0]
    evidence = xy[list(facts)]
    # Keep both panels on the same scale even if the retrieved set changes.
    region = np.vstack((evidence if zoom else xy, question))
    center = (region.min(axis=0) + region.max(axis=0)) / 2
    span = max(np.ptp(region, axis=0).max(), 0.01)
    padding = np.full(2, span * 0.79) if zoom else np.ptp(region, axis=0) / 2 + span * 0.05
    lower, upper = center - padding, center + padding
    for ax, (method, order) in zip(axes, rankings.items()):
        top = list(order[:5])
        ax.set_facecolor("#f3f6fb")
        ax.scatter(*xy.T, s=20, color="#b5c4d8", linewidths=0)
        ax.scatter(*xy[top].T, s=74, color=BLUE, linewidths=0)
        ax.scatter(*evidence.T, s=290, facecolors="none", edgecolors=GREEN, linewidths=2.4)
        ax.scatter(*question, marker="*", s=235, color=ORANGE, edgecolors="white")
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xticks=[], yticks=[])
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        ax.set_title(method, color=INK, weight="bold", fontsize=14, pad=10)
        positions = {row: rank for rank, row in enumerate(order, 1)}
        labels = [f"{name}  #{positions.get(row, '>20')}" for row, name in facts.items()]
        ax.set_xlabel("    ".join(labels), color=INK, fontsize=11, labelpad=10)
    legend = [
        Line2D([], [], linestyle="", marker=symbol, color=color, markersize=size,
               markerfacecolor=fill, label=label)
        for label, symbol, color, fill, size in [
            ("Question", "*", ORANGE, ORANGE, 14),
            ("Top five", "o", BLUE, BLUE, 8),
            ("Required evidence", "o", GREEN, "none", 12),
        ]
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, labelcolor=INK)
    fig.subplots_adjust(top=0.89, bottom=0.18, left=0.02, right=0.98, wspace=0.05)
    out = BytesIO()
    fig.savefig(out, format="png", dpi=150, bbox_inches="tight", pad_inches=0.18)
    return Image(data=out.getvalue(), width=820 if zoom else 620)
