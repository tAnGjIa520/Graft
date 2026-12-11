"""Render report figures directly from offline results."""
import csv
from collections import Counter
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("figures")


def diagram(name, blocks):
    fig, ax = plt.subplots(figsize=(11, 2.0))
    ax.set_axis_off()
    for i, (title, detail) in enumerate(blocks):
        x = (i+.5)/len(blocks)
        ax.text(x, .61, fill(title, 21), ha="center", va="center", weight="bold", fontsize=11)
        ax.text(x, .30, fill(detail, 26), ha="center", va="center", fontsize=9)
        if i+1 < len(blocks):
            ax.annotate("", xy=(x+.60/len(blocks), .84), xytext=(x+.40/len(blocks), .84),
                        arrowprops={"arrowstyle":"->", "color":"#487399", "lw":2})
    fig.savefig(OUT/f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    replay = json.loads(Path("results/replay.json").read_text())["rows"]
    diagram("cert-data", [("Prospective S1", "760 paired tasks"),
                          ("Silent degradation", "4 clean streams + 4 Trap streams"),
                          ("S4", "253 / 253 / 254 tasks")])
    diagram("cert-flow", [("Frozen actions", "Precommit directional cost bounds"),
                          ("Paired effects", "Assert unchanged paths have d = 0"),
                          ("Sequential testing", "Orig / EB / ONS"),
                          ("Deployment replay", "Frozen order + 200 permutations")])
    series = [r for r in replay if r["stream"] == "Exp1/0.01"]
    labels = ["Orig BCS", "DC-EB", "DC-ONS .50", "DC-ONS .75", "All-ONS .50"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    for i, r in enumerate(series):
        ax[0].plot([r["stop_q1"], r["stop_q3"]], [i, i], color="#729dc0", lw=4)
        ax[0].scatter(r["stop_median"], i, color="#183d58", label="Median and IQR" if i == 0 else None)
        ax[0].scatter(r["frozen_stop"], i, color="#bb4a32", marker="D", label="Frozen order" if i == 0 else None)
        ax[1].scatter(r["mean_shadow_utility"], i, color="#183d58", label="Permutation mean" if i == 0 else None)
        ax[1].scatter(r["frozen_shadow_utility"], i, color="#bb4a32", marker="D", label="Frozen order" if i == 0 else None)
    for a, label in zip(ax, ("Calendar stop (tasks)", "Shadow-then-Promote utility"), strict=True):
        a.set_yticks(range(len(labels)), labels)
        a.invert_yaxis()
        a.set_xlabel(label)
        a.grid(axis="x", alpha=.25)
        a.legend(loc="upper right", fontsize=8)
    fig.savefig(OUT/"exp1-result.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    power = list(csv.DictReader(Path("synthetic-power.csv").open()))
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for method, cap in (("orig", ".5"), ("dc-eb", ".5"), ("dc-ons", ".5"), ("dc-ons", ".75")):
        series = [r for r in power if r["method"] == method and float(r["cap"]) == float(cap)]
        ax.plot([int(r["horizon"]) for r in series], [float(r["power"]) for r in series],
                marker="o", label=f"{method} ({cap})")
    ax.axhline(.8, color=".55", ls="--")
    ax.set(xlabel="Calendar horizon (tasks)", ylabel="Probability of promotion", ylim=(0, 1.02))
    ax.legend()
    fig.savefig(OUT/"synthetic-power.png", dpi=180)
    plt.close(fig)

    dags = json.loads(Path("probe-dags.json").read_text())
    counts = Counter(x["k"] for x in dags)
    diagram("probe-data", [("7B development probe", "30 saved workflows"),
                          ("RLPR", "10 questions × 5 saved outputs"),
                          ("Workflow depth", f"K=3: {counts[3]}  |  K=4: {counts[4]}  |  K=5: {counts[5]}")])
    diagram("probe-flow", [("Saved text", "Question, reference, output"),
                          ("Original wrapper", "Last exact answer tag, then PRIME"),
                          ("Manual adjudication", "Format, math or reference semantics"),
                          ("DAG protocol", "Access lists and terminal contexts")])
    diagram("routing-data", [("Prospective pool", "1,360 cached tasks"),
                            ("Per split", "400 train / 200 val / 760 test"),
                            ("Historical 985", "400 train / 200 val / 385 test")])
    diagram("routing-flow", [("Fold-local fit", "Peer map, 15d head, Len-Pred"),
                            ("Nested OOF", "14d signed EVOI"),
                            ("Selection", "Val-only / Combined OOF+Val"),
                            ("Replay", "Locked routes and paired utility")])
    path = Path("routing/routing-frozen.json")
    if path.exists():
        rows = json.loads(path.read_text())["points"]
        comparisons = ("Base", "Best Last-New", "DeOrch CA Tuned", "Graft v1 (Auto)")
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
        for family, ax in zip(("heterogeneous", "equal", "token"), axes, strict=True):
            cells = {(r["arm"], r["lam"]): r["utility"] for r in rows if
                     r["family"] == family and r["fee"] == .0302}
            lam = sorted(l for arm, l in cells if arm == "Graft v2")
            for other in comparisons:
                ax.plot(lam, [cells["Graft v2", l]-cells[other, l] for l in lam], marker="o",
                        ms=3, label=other)
            ax.axhline(0, ls="--", lw=.8, color=".5")
            ax.set(title=family.title(), xlabel="Utility cost weight λ")
        axes[0].set_ylabel("Graft v2 minus comparator utility")
        axes[-1].legend(fontsize=7)
        fig.suptitle("Original 760-task split · post-lock architectural refinement")
        fig.savefig(OUT/"routing-frozen.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
