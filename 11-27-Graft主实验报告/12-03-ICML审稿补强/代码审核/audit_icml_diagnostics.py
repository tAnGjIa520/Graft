"""Additional diagnostics from already-frozen estimators and historical receipts."""

import argparse
import json
from pathlib import Path
import statistics as st

import numpy as np

import audit_icml_r3_offline as audit
from build_prospective_panel import BLIND, read_manifest, verify_lock


paper, v3 = audit.paper, audit.v3
ARMS = {"15d": "Cascade Routing + Fusion-2Peer (15d)", "18d": "Cascade Routing + Fusion-2Peer (18d)"}


def head_diagnostic(val, val_sym, test, test_sym, fits, price):
    report = {}
    prior_draws = audit.draws(len(val.rows), 200, audit.SEED + 6)
    for dimension, arm in ARMS.items():
        routes = lambda data, sym, theta: audit.cascade_routes(
            data, sym, fits, paper.STRONG, price, arm, theta, forced=True,
        )
        uv = np.array([audit.utility(paper.realizations(val, routes(val, val_sym, t), price))
                       for t in audit.FIXED_THETA])
        ub = np.array([audit.utility(paper.realizations(test, routes(test, test_sym, t), price))
                       for t in audit.FIXED_THETA])
        complete = np.isfinite(uv).all(axis=0)
        weights = prior_draws[:, complete]
        counts = weights.sum(axis=1, keepdims=True)
        sampled = (weights @ uv[:, complete].T) / counts
        winners = np.argmax(sampled, axis=1)
        one = int(np.argmax(np.mean(uv[:, complete], axis=1)))
        curve = np.nanmean(ub, axis=1)
        report[dimension] = {
            "val_point_theta": audit.FIXED_THETA[one],
            "theta_counts_in_200_validation_resamples": {str(t): int(np.sum(winners == j))
                                                        for j, t in enumerate(audit.FIXED_THETA)},
            "blind_utility_of_val_choice": float(curve[one]),
            "blind_utility_mean_across_validation_only_choices": float(curve[winners].mean()),
            "blind_utility_sd_across_validation_only_choices": float(curve[winners].std(ddof=1)),
            "blind_fixed_theta": {str(t): float(curve[j]) for j, t in enumerate(audit.FIXED_THETA)},
        }
    return report


def deorch_historical(history, primary, locks):
    from audit_icml_historical import POINTS

    outputs = {}
    for seed in v3.SEEDS:
        original = json.loads((history / f"seed-{seed}.json").read_bytes())
        updated = json.loads((locks / f"historical-val-lock-{seed}.json").read_bytes())
        if original["partition_ids_sha"] != updated["partition"]:
            raise ValueError("Historical DeOrch and matched controls used different tasks")
        for point in original["points"]:
            if point["scheme"] != "lagrangian" or point["cost_label"] != "empirical_rtt":
                continue
            work = (point["lambda"], point["kappa"])
            if work not in POINTS:
                continue
            arms = outputs.setdefault(work, {})
            for name, scores in point["results"]["overall"].items():
                if name.startswith("DeOrch"):
                    arms.setdefault(name, []).append(scores["utility"])
    rows = list(primary["table2"])
    for (lam, kappa), arms in sorted(outputs.items()):
        name, selected = max(arms.items(), key=lambda pair: st.fmean(pair[1]))
        rows.append({"lambda": lam, "kappa": kappa, "arm": "Historical Best DeOrch",
                     "variant": name, "seed_n": len(selected), "utility_mean": st.fmean(selected),
                     "utility_sample_sd": st.stdev(selected)})
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prospective", "offline-lock", "historical", "deorch-historical", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--lock-sha256", required=True)
    args = cli.parse_args()
    v3.require_isolated_cpu()
    root = args.prospective
    _, manifest = read_manifest(root / "panel")
    p = root / "eval-lock" / "policy-lock.json"
    lock = verify_lock(p, args.lock_sha256, manifest)
    supplemental = json.loads(args.offline_lock.read_bytes())
    if supplemental["source"] != args.lock_sha256:
        raise ValueError("Supplemental validation lock was fit against a different source")
    fits = supplemental["symmetric"]

    def data(split):
        rows, tier, peers, _, _ = paper.read_inputs(
            root / "panel", root / "base-run", root / "commercial-run-v2", split, manifest,
            lock_path=p, lock_sha=args.lock_sha256,
        )
        vectors, _ = paper.encode_rows(rows)
        records = v3.records(rows, vectors, {v3.cascade.TIERS[1]: tier}, peers)
        return paper.PolicyData(rows, tier, peers, vectors, lock["models"]), audit.predict_symmetric(rows, records, fits)

    val, val_sym = data("graft_val")
    test, test_sym = data(BLIND)
    price = audit.cost_grid(lock, "heterogeneous", .01, lock["empirical_verify"]["empirical_c"])
    diagnosis = head_diagnostic(val, val_sym, test, test_sym, fits, price)
    permutations = audit.permutation_tables(test, supplemental["degradation"])
    historic = deorch_historical(args.deorch_historical, json.loads((args.historical / "historical.json").read_bytes()),
                                 args.historical)
    args.out.mkdir(parents=True)
    audit.write_csv(args.out / "exp2b-permutations-precommitted-span.csv", permutations)
    audit.write_csv(args.out / "table2-historical-full-summary.csv", historic)
    paper.write(args.out / "additional-diagnostics.json", paper.pure(
        {"head15_against_18": diagnosis, "exp2b-precommitted-span": permutations, "table2": historic}))


if __name__ == "__main__":
    main()
