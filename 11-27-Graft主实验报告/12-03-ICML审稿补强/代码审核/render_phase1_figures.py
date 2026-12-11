"""Render Phase 1 comparison charts directly from the archived CSVs."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(sys.argv[1])
PLOTS = Path(sys.argv[2])
PLOTS.mkdir(exist_ok=True)
COLORS = ("#237f7b", "#3773b4", "#a3562c", "#60398f", "#454e58")
ARMS = ("Cascade Routing (Tier1+2)", "Cascade Routing + Fusion-2Peer (15d)",
        "Cascade Routing + Fusion-2Peer (18d)", "Graft (Auto-Mode)", "Pre-Exec PCA-32 L2-LogReg")
LABELS = ("Cascade Tier 1+2", "Cascade + 2 peers, 15d", "Matched head, 18d",
          "Graft Auto-Mode", "Pre-exec PCA-32")


def table(filename):
    with (ROOT / filename).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def hull(coords):
    options, best = [], -1.
    for a, b in sorted(coords, key=lambda v: (v[0], -v[1])):
        if b <= best:
            continue
        while len(options) > 1:
            x, y = options[-2]
            u, v = options[-1]
            if (v-y)*(a-u) > (b-v)*(u-x):
                break
            options.pop()
        options.append((a, b))
        best = b
    return options


def save(fig, filename):
    fig.savefig(PLOTS / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def frontier():
    rows = table("table5.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    for family, ax, label in zip(("heterogeneous", "equal", "token"), axes, ("Heterogeneous", "Equal", "Token tariff")):
        group = [x for x in rows if x["pricing"] == family]
        anchor = next((float(x["cost"]), float(x["accuracy"])) for x in group if x["arm"] == "Base")
        for arm, display, color in zip(ARMS, LABELS, COLORS):
            points = [(float(r["cost"]), float(r["accuracy"])) for r in group if r["arm"] == arm]
            xx, yy = zip(*hull([anchor, *points]))
            ax.scatter(*zip(*points), color=color, s=14, alpha=.65)
            ax.plot(xx, yy, color=color, linewidth=1.8, label=display)
        ax.set_xlabel("Mean cost, local-generation equivalents")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    axes[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle("Matched-estimator routing on the original 760-question holdout", x=.06,
                 ha="left", fontsize=16, fontweight="bold")
    fig.subplots_adjust(bottom=.2, top=.83, wspace=.22)
    save(fig, "offline-pareto.png")


def fixed_theta():
    rows = table("table11-bootstrap.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for lam, ax in zip((.002, .01), axs):
        for arm, marker, color in zip(("Fusion-1Peer", "Fusion-2Peer"), ("o", "s"), COLORS):
            r = [item for item in rows if float(item["lambda"]) == lam and item["reference"] == "Fusion-SelfVerify"
                 and item["arm"] == arm]
            x = [float(item["theta"]) for item in r]
            y = [float(item["delta"]) for item in r]
            low = [z - float(item["low"]) for z, item in zip(y, r)]
            high = [float(item["high"]) - z for z, item in zip(y, r)]
            ax.errorbar(x, y, yerr=[low, high], color=color, label=arm, marker=marker, capsize=3)
        ax.axhline(0., color=".4", linewidth=.9, linestyle="--")
        ax.set_title(f"λ = {lam:g}", loc="left", fontweight="bold")
        ax.set_xlabel("Fixed escalation threshold θ")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Paired utility difference vs. Fusion-SelfVerify")
    axs[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Symmetric 15-feature heads, 10,000 paired bootstrap draws", x=.09, ha="left",
                 fontsize=15, fontweight="bold")
    fig.subplots_adjust(top=.82, wspace=.18)
    save(fig, "fixed-theta-bootstrap.png")


frontier()
fixed_theta()
