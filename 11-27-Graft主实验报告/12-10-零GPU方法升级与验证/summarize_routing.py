"""Export split-level CSVs and mean ± sample SD without pooling overlapping tests."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, stdev

HISTORY = {11, 22, 33, 44, 55}
RESPLITS = {"101", "102", "103", "104", "105"}
TABLE2 = {(.01, 5), (.015, 5), (.005, 10), (.01, 10), (.005, 20)}


def csv_file(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=cols)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)


def aggregate(rows, group, values):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group)].append(row)
    result = []
    for name, pieces in sorted(groups.items()):
        summary = dict(zip(group, name), seeds=len({r["seed"] for r in pieces}))
        for key in values:
            ys = [r[key] for r in pieces if r[key] is not None]
            summary[f"{key}_mean"] = fmean(ys) if ys else None
            summary[f"{key}_sd"] = stdev(ys) if len(ys) > 1 else None
        result.append(summary)
    return result


def main():
    source = Path("routing")
    panels = []
    for file in sorted(source.glob("routing-*.json")):
        if "-lock-" not in file.name:
            panels.append(json.loads(file.read_text()))
    sections = {name: [r for panel in panels for r in panel[name]] for name in ("points", "pairwise", "frontiers")}
    indexed_points = defaultdict(list)
    for row in sections["points"]:
        indexed_points[row["seed"], row["family"], row["fee"], row["arm"]].append(row)
    cap_keys = {(r["seed"], r["family"], r["fee"], r["arm"]) for r in sections["frontiers"] if r["truncated"]}
    cap_rows = []
    for row in sections["frontiers"]:
        key = row["seed"], row["family"], row["fee"], row["arm"]
        if row["family"] != "heterogeneous" or row["truncated"] or key in cap_keys:
            continue
        base = indexed_points[(*key[:3], "Base")][0]
        if row["upper"] > 10.71:
            raise ValueError(f"Missing fixed-ceiling frontier through an observed interior point: {key}")
        # Beyond the most expensive point the archived interpolator carries the
        # maximum feasible accuracy forward at no extra improvement.
        peak = max(base["accuracy"], *(r["accuracy"] for r in indexed_points[key]))
        area = row["nAUACC"]*(row["upper"]-base["cost"]) + (10.71-row["upper"])*peak
        cap_rows.append({**row, "upper": 10.71, "truncated": True,
                         "nAUACC": area/(10.71-base["cost"]), "endpoint": "carried forward"})
    sections["frontiers"].extend(cap_rows)
    by_seed = defaultdict(list)
    for row in sections["pairwise"]:
        by_seed[row["seed"]].append(row)
    for pairs in by_seed.values():
        monotonic = 0.
        for i, row in enumerate(sorted(pairs, key=lambda r: r["sign_p"])):
            monotonic = max(monotonic, min(1., (len(pairs)-i)*row["sign_p"]))
            row["sign_p_holm"] = monotonic
    for key, rows in sections.items():
        csv_file(source/f"{key}-per-seed.csv", rows)
    utilities = defaultdict(dict)
    for r in sections["points"]:
        if r["fee"] == .0302 and r["family"] not in ("S2", "S3"):
            utilities[r["seed"], r["family"], r["lam"]][r["arm"]] = r["utility"]
    wins = defaultdict(list)
    for (seed, family, _), arms in utilities.items():
        for name in ("Base", "Best Last-New", "DeOrch CA Tuned", "Cascade Routing (Tier1+2)",
                     "Graft v1 (Auto)", "Graft v2 (Val-only)"):
            wins[seed, family, name].append(arms["Graft v2"]-arms[name])
    cell_wins = []
    for (seed, family, comparator), ds in wins.items():
        win, loss = sum(d > 1e-12 for d in ds), sum(d < -1e-12 for d in ds)
        cell_wins.append(dict(seed=seed, family=family, comparator=comparator, cells=len(ds),
                              win=win, loss=loss, tie=len(ds)-win-loss, win_rate=win/len(ds),
                              mean_delta=fmean(ds)))
    csv_file(source/"cell-wins-per-seed.csv", cell_wins)
    summaries = {}
    for name, subset in (("prospective-resplits", RESPLITS), ("historical", HISTORY)):
        for key, rows in sections.items():
            selected = [r for r in rows if r["seed"] in subset]
            if name == "historical" and key != "frontiers":
                selected = [r for r in selected if (r["lam"], int(r["family"])) in TABLE2]
            criteria, values = {
                "points": (("family", "fee", "lam", "arm"), ("accuracy", "cost", "utility", "n", "trap_rate")),
                "pairwise": (("family", "fee", "lam", "comparator"), ("win_rate", "mean_delta")),
                "frontiers": (("family", "fee", "arm", "truncated"), ("nAUACC", "upper")),
            }[key]
            summary = aggregate(selected, criteria, values)
            summaries[f"{name}-{key}"] = summary
            csv_file(source/f"{name}-{key}-mean-sd.csv", summary)
    seen = {r["seed"] for r in sections["points"]}
    summaries["completed"] = dict(prospective=sorted(seen & RESPLITS), historical=sorted(seen & HISTORY),
                                  frozen="frozen" in seen, trap=sorted(seen & {"S2", "S3"}))
    selections = defaultdict(list)
    for seed in summaries["completed"]["prospective"]:
        lock = json.loads((source/f"routing-lock-{seed}.json").read_text())
        for cell in lock["settings"]:
            if cell["fee"] == .0302:
                for arm in ("Graft v2", "Graft v2 (Val-only)"):
                    selections[cell["family"], cell["price"], arm].append(tuple(cell["configs"][arm]))
    stability = []
    for (family, price, arm), options in sorted(selections.items()):
        mode_counts = Counter(c[0] for c in options)
        stability.append(dict(family=family, price=price, arm=arm, seeds=len(options),
                              distinct_modes=len(mode_counts), distinct_configs=len(set(options)),
                              mode_majority_fraction=max(mode_counts.values())/len(options),
                              config_majority_fraction=max(Counter(options).values())/len(options),
                              keep_count=mode_counts.get("keep", 0), mode_counts=dict(mode_counts)))
    csv_file(source/"adaptation-stability.csv", stability)
    summaries["adaptation-stability"] = stability
    (source/"summary.json").write_text(json.dumps(summaries, indent=2)+"\n")


if __name__ == "__main__":
    main()
