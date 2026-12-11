"""Fit matched Cascade Routing controls on each signed historical split."""

import argparse
from itertools import product
import json
from pathlib import Path
import statistics as st
from types import SimpleNamespace

import numpy as np

import audit_icml_r3_offline as audit


paper, v3 = audit.paper, audit.v3
MODEL = paper.STRONG[0]
ROSTER = (MODEL,)
POINTS = ((.01, 5), (.015, 5), (.005, 10), (.01, 10), (.005, 20))


def attach(rows):
    return [{**row, "specialists": {MODEL: {"last": row["arms"].get("last-API"),
                                           "single": row["arms"].get("Single-API")}}} for row in rows]


def fit18(rows, record):
    active = [r for r in rows if v3.eligible(r)]
    y0 = np.array([r["arms"]["Base"]["correct"] for r in active])
    y1 = np.array([r["arms"]["last-API"]["correct"] for r in active])
    ids = [r["id"] for r in active]
    stack, heads, oof, expert, _ = v3.CrossFit(
        [record[i] for i in ids], y0, y1, v3.hybrid.split_folds(y0),
    ).train()
    return {MODEL: paper.pure({**paper.freeze_object(stack, heads), "oof_ids": ids, "oof_pre": oof["pre"],
                               "oof_det": {key: oof[key] for key in v3.OBSERVERS}, "oof_expert": expert})}


def data(rows, record, peers, full, symmetric):
    scores = paper.predict_graft(rows, record, full)
    return (SimpleNamespace(rows=rows, peers=peers, graft=scores, models={"graft": full}),
            audit.predict_symmetric(rows, record, symmetric))


def compare(seed, partition, record, peers, previous, out):
    train, val, test = (attach(partition.train), attach(partition.val), attach(partition.test))
    signatures = {name: paper.digest(paper.canonical([r["id"] for r in rows]))
                  for name, rows in (("train", train), ("val", val), ("test", test))}
    if signatures != previous["partition_ids_sha"]:
        raise ValueError(f"Historical split {seed} differs from the archived partition")
    fee = previous["empirical_verify_cost"]["empirical_c"]
    full, symmetric = fit18(train, record), audit.fit_symmetric(train, record, ROSTER)
    va, symva = data(val, record, peers, full, symmetric)
    selected = {}
    for lam, kappa in product(v3.LAMBDAS, (5, 10, 20)):
        price = paper.Price("historical", lam, fee, {MODEL: kappa}, {}, {})
        chosen = {}
        for arm in audit.CASCADE:
            chosen[arm] = max(paper.THETA, key=lambda theta: (
                audit.objective(va, audit.cascade_routes(va, symva, symmetric, ROSTER, price, arm, theta), price),
                theta is None))
        selected[(lam, kappa)] = chosen
    paper.write(out / f"historical-val-lock-{seed}.json", paper.pure(
        {"seed": seed, "models18": full, "models15": symmetric,
         "points": {f"{lam:g}/{kappa}": choice for (lam, kappa), choice in selected.items()},
         "partition": signatures, "single_check_fee": fee}))
    tb, symtb = data(test, record, peers, full, symmetric)
    rows, curves, anchors, maximum = [], {}, {}, {}
    for (lam, kappa), chosen in selected.items():
        price = paper.Price("historical", lam, fee, {MODEL: kappa}, {}, {})
        cohort = next(p for p in previous["points"] if p["scheme"] == "lagrangian" and p["lambda"] == lam
                      and p["kappa"] == kappa and p["cost_label"] == "empirical_rtt")
        original = cohort["results"]["overall"]
        for arm in ("Base", "Last-GLM-low", "Graft v3 (Cascade)"):
            if (lam, kappa) in POINTS:
                rows.append({"seed": seed, "lambda": lam, "kappa": kappa, "arm": arm, "source": "original-archive",
                             **{k: original[arm][k] for k in ("n", "accuracy", "cost", "utility")}})
        anchors[kappa] = (original["Base"]["cost"], original["Base"]["accuracy"])
        maximum[kappa] = original["All-GLM"]["cost"]
        for arm, theta in chosen.items():
            route = audit.cascade_routes(tb, symtb, symmetric, ROSTER, price, arm, theta)
            metrics = paper.summary(paper.realizations(tb, route, price), price)
            curves.setdefault((kappa, arm), []).append((metrics["cost"], metrics["accuracy"]))
            if (lam, kappa) in POINTS:
                rows.append({"seed": seed, "lambda": lam, "kappa": kappa, "arm": arm, "source": "new-control",
                             **{k: metrics[k] for k in ("n", "accuracy", "cost", "utility")}})
    frontiers = [{"seed": seed, "kappa": kappa, "arm": arm, "nAUACC": v3.curve_metrics(
        [anchors[kappa], *values], anchors[kappa][0], maximum[kappa], 1., None, None)["normalized_auacc"]}
        for (kappa, arm), values in curves.items()]
    return rows, frontiers


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "peer-cache", "archive", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    isolation = v3.require_isolated_cpu()
    panel, telemetry = v3.load_panel(args.history)
    peers = v3.read_verification(panel, args.peer_cache)
    seal = json.loads((args.archive / "run.json").read_bytes())["peer_cache_sha256"]
    if paper.digest(args.peer_cache.read_bytes()) != seal:
        raise ValueError("Historical peer cache differs from the published audit")
    vectors, _ = paper.encode_rows(panel)
    record = v3.records(panel, vectors, telemetry, peers)
    args.out.mkdir(parents=True)
    results, curves = [], []
    for seed in v3.SEEDS:
        previous = json.loads((args.archive / f"seed-{seed}.json").read_bytes())
        scores, frontier = compare(seed, v3.stratify(panel, seed), record, peers, previous, args.out)
        results.extend(scores)
        curves.extend(frontier)
        print(f"Historical seed {seed} complete", flush=True)
    audit.write_csv(args.out / "table2-historical-per-seed.csv", results)
    audit.write_csv(args.out / "table2-historical-frontiers.csv", curves)
    summary = []
    for lam, kappa in POINTS:
        arms = sorted({r["arm"] for r in results if r["lambda"] == lam and r["kappa"] == kappa})
        for name in arms:
            ys = [r["utility"] for r in results if (r["lambda"], r["kappa"], r["arm"]) == (lam, kappa, name)]
            summary.append({"lambda": lam, "kappa": kappa, "arm": name, "seed_n": len(ys),
                            "utility_mean": st.fmean(ys), "utility_sample_sd": st.stdev(ys)})
    audit.write_csv(args.out / "table2-historical-summary.csv", summary)
    paper.write(args.out / "historical.json", paper.pure({"table2": summary, "per_seed": results,
                "frontiers": curves, "isolation": isolation, "test_overlap_across_seeds": True}))


if __name__ == "__main__":
    main()
