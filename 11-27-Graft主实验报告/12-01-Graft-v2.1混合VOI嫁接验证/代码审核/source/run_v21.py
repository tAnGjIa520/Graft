"""CPU-only v2.1. Fit/cache audit and final evaluation are separate entry points."""
import argparse
from functools import partial
from pathlib import Path
import json
import socket
import sys

from telemetry import install_network_guard, tier1

def disable_network():
    install_network_guard(allow_local=False)

    def forbid_network_socket(event, args):
        if event == "socket.__new__" and args[1] in (socket.AF_INET, socket.AF_INET6):
            raise PermissionError("Hybrid audit rejects network socket creation")
    sys.addaudithook(forbid_network_socket)


if __name__ == "__main__":
    disable_network()

import numpy as np

import cascade as v2
from cache_replay import digest, read, write
from fugu_ultra_repro.graft.features import FrozenEncoder
from hybrid import (ARMS, FIXED, GRID, POINTS, embed, fit_models, fit_pca, named, point,
                    projections, realized, records, restore_tables, run_arm, select)

MODEL = Path("/mnt/shared-storage-user/solution/tangjia/models/sentence-transformers--all-MiniLM-L6-v2")
EXPECTED = {
    "graft_train.json": "6ea13c2f6a979e613a28a336871886ebc0149bdf2e59bfbacb06b33dd0eb0251",
    "graft_val.json": "7e99b8e12fd4808055c5becaafb64cc1985d3c9d4b3fe69235708b687736c5fb",
    "graft_train-telemetry.json": "dc08794139fa0beee071430a4384c40405f2bafe5e00e08aa229a225fe1cf9b4",
    "graft_val-telemetry.json": "26efb674f8dbd09c5b7013faf4ba3382111806e12f391df6e4b5a0a515bb94db",
    "cascade-lock.json": "b7c223d970df907c2bb04d853b38e3519c1e0833acb5948be4d4abc0ec04df6c",
    "blind.json": "3f4509233d78abc871df0af69d80eabb9be7af23e302ee135799ecb030381fc0",
    "blind-telemetry.json": "674d51742081327dbdb70718250e2fc21dc83de819185cb2370a0d6ab1c43804",
}


def load(source, name):
    path = source / name
    payload = path.read_bytes()
    if digest(payload) != EXPECTED[name]:
        raise ValueError(f"Input SHA-256 mismatch: {name}")
    return json.loads(payload)


def signed_split(source, split, count):
    loaded = load(source, f"{split}.json")
    telemetry = load(source, f"{split}-telemetry.json")
    rows = loaded["rows"]
    ids = [r["id"] for r in rows if v2.eligible(r)]
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError(f"Unexpected split size: {split}")
    if any(set(items) != set(ids) for items in telemetry["telemetry"].values()):
        raise ValueError(f"Telemetry IDs mismatch: {split}")
    groups = {tier: {} for tier in v2.TIERS[:3]}
    for row in rows:
        if not v2.eligible(row):
            continue
        tid = row["id"]
        two = telemetry["telemetry"]["tier2-v2"][tid]["features"]
        three = telemetry["telemetry"]["tier3-v2"][tid]["features"]
        groups[v2.TIERS[0]][tid] = tier1(row)
        groups[v2.TIERS[1]][tid] = {**groups[v2.TIERS[0]][tid], **two, "tier2_available": int(bool(two))}
        groups[v2.TIERS[2]][tid] = {**groups[v2.TIERS[1]][tid], **three,
                                   "verifier_available": int(bool(three))}
    return rows, groups, loaded["order"]


def require_disjoint(left, right):
    for key in ("id", "question"):
        def values(rows):
            return {" ".join(row[key].split()) if key == "question" else row[key] for row in rows}
        if values(left) & values(right):
            raise ValueError(f"Split overlap: {key}")


def legacy_reproduction(val, features, old, rates):
    if rates != old["rates"]:
        raise ValueError("Legacy worker-bucket rates changed")
    tier = v2.TIERS[1]
    p = v2.predictions(val, features, old["models"], "model", tier)
    ordered = [val[i] for i in np.random.default_rng(730).permutation(len(val))]
    output = {}
    for alpha, kappa in POINTS:
        key = point(alpha, kappa)
        plans = [v2.design(r, tier, p, p, rates, alpha, kappa, features[v2.TIERS[2]])
                 for r in ordered]
        lock = v2.choose_threshold(ordered, plans, alpha, kappa)
        if key in old["selections"] and lock != old["selections"][key][tier]:
            raise ValueError(f"Legacy threshold curve did not reproduce at {key}")
        output[key] = lock
    return p, output


def bandit_actions(train, val, alpha, kappa):
    names = ("Base", "last-API", "all-API")
    domains = sorted({r["domain"] for r in train})
    actions = {}
    for domain in domains:
        def avg(rows, arm):
            data = [r["arms"][arm] for r in rows if r["domain"] == domain]
            return float(np.mean([v2.utility(x["correct"], v2.cost(x["calls"], kappa), alpha, kappa)
                                  for x in data]))
        rank = sorted(names, key=lambda arm: -avg(train, arm))
        actions[domain] = max(rank, key=lambda arm: avg(val, arm))
    return actions


def fit(source, dest):
    if (dest / "hybrid-lock.json").exists():
        raise FileExistsError("Hybrid policies already locked")
    train, f_train, _ = signed_split(source, "graft_train", 400)
    val, f_val, _ = signed_split(source, "graft_val", 200)
    require_disjoint(train, val)
    old = load(source, "cascade-lock.json")
    old_rates = v2.fit_branch_rates(train)
    legacy_probs, legacy_locks = legacy_reproduction(val, f_val, old, old_rates)
    encoder = FrozenEncoder(MODEL)
    train_vectors = embed(train, encoder)
    pca = fit_pca(train, train_vectors, split="graft_train")
    train_sets = records(train, train_vectors, pca, f_train)
    models, tables, oof = fit_models(train, train_sets)
    scenarios = restore_tables(tables)
    val_sets = records(val, embed(val, encoder), pca, f_val)
    pre, runtime = projections(val, val_sets, models)
    ordered = [val[i] for i in np.random.default_rng(730).permutation(len(val))]
    locks, bandit = {}, {}
    for alpha, kappa in POINTS:
        key = point(alpha, kappa)
        locks[key] = {"v2.0": dict(theta=legacy_locks[key]["selected"]["threshold"],
                                   reference=legacy_locks[key])}
        for arm in ARMS[1:]:
            def policy(theta):
                return [run_arm(r, arm, alpha, kappa, theta, pre, runtime, scenarios, legacy_probs, old_rates)
                        for r in ordered]
            chosen = select(ordered, policy, alpha, kappa, GRID)
            locks[key][arm] = dict(theta=chosen["selected"]["theta"], **chosen)
        bandit[key] = bandit_actions(train, val, alpha, kappa)
    fit_hashes = {name: value for name, value in EXPECTED.items() if not name.startswith("blind")}
    write(dest / "hybrid-lock.json", dict(encoder_fingerprint=encoder.fingerprint, pca=pca,
                                         model=models, tables=tables, oof=oof, locks=locks, bandit=bandit,
                                         input_sha256=fit_hashes, n_train_effective=models["pre"]["n"],
                                         n_validation=len(val), v2_reproduced_validation_points=len(old["selections"]),
                                         local_vllm_requests=0, paid_requests=0))


def calibration(rows, pre):
    output = {}
    for domain in ("overall", *sorted({r["domain"] for r in rows})):
        by_group = [r for r in rows if v2.eligible(r) and (domain == "overall" or r["domain"] == domain)]
        output[domain] = {}
        for base_label, signal in ((0, "rescue"), (1, "harm")):
            group = [r for r in by_group if r["arms"]["Base"]["correct"] == base_label]
            output[domain][signal] = dict(n=len(group), predicted=float(np.mean(
                [getattr(pre[r["id"]], signal) for r in group])) if group else None,
                observed=float(np.mean([r["arms"]["last-API"]["correct"] != base_label
                                        for r in group])) if group else None)
    return output


def formal(source, dest):
    lock_path = dest / "hybrid-lock.json"
    lock = read(lock_path)
    if (dest / "hybrid-blind.json").exists():
        raise FileExistsError("Blind evaluations already exist")
    for name, expected in lock["input_sha256"].items():
        if expected != EXPECTED[name]:
            raise ValueError("Lock sources changed")
        load(source, name)
    train, val = [load(source, f"{split}.json")["rows"] for split in ("graft_train", "graft_val")]
    rows, old_features, order = signed_split(source, "blind", 385)
    require_disjoint(train, rows)
    require_disjoint(val, rows)
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Invalid frozen evaluation order")
    old = load(source, "cascade-lock.json")
    encoder = FrozenEncoder(MODEL)
    if encoder.fingerprint != lock["encoder_fingerprint"]:
        raise ValueError("Frozen encoder changed between fits")
    sets = records(rows, embed(rows, encoder), lock["pca"], old_features)
    pre, runtime = projections(rows, sets, lock["model"])
    legacy = v2.predictions(rows, old_features, old["models"], "model", v2.TIERS[1])
    groups = {"overall": list(range(len(rows))), **{
        domain: [i for i, row in enumerate(rows) if row["domain"] == domain]
        for domain in sorted({r["domain"] for r in rows})}}
    result, diagnostics = {}, {}
    scenarios = restore_tables(lock["tables"])
    for alpha, kappa in POINTS:
        key = point(alpha, kappa)
        evaluators = {arm: partial(evaluate_policy, rows, arm, alpha, kappa, pre, runtime,
                                   scenarios, legacy, old["rates"]) for arm in ARMS}
        outcomes = {name: [v2.audience_control(r, name, key, kappa) for r in rows]
                    for name in FIXED if name != "Domain-Bandit"}
        outcomes["Domain-Bandit"] = [v2.audience_control(r, lock["bandit"][key][r["domain"]], key, kappa)
                                     for r in rows]
        if key in old["selections"]:
            original = [v2.audience_control(r, "Domain-Bandit", key, kappa) for r in rows]
            if original != outcomes["Domain-Bandit"]:
                raise ValueError(f"Legacy Domain-Bandit mismatch at {key}")
        outcomes.update({arm: callback(lock["locks"][key][arm]["theta"])
                         for arm, callback in evaluators.items()})
        selected = lock["locks"][key]["v2.1b"]["selected"]
        rate = min(1., selected["scores"]["escalations"] / lock["n_validation"])
        outcomes["Random Cascade"] = [realized(r, "CASCADE", 0, 1, kappa)
                                      if v2.eligible(r) and v2.random_score(r["id"], "hybrid-random") < rate
                                      else realized(r, "KEEP", 0, 0, kappa) for r in rows]
        score = {}
        for group, indices in groups.items():
            stats = {arm: named([rows[i] for i in indices], [outcomes[arm][i] for i in indices],
                                alpha, kappa) for arm in outcomes}
            score[group] = dict(stats=stats, pareto=v2.pareto(stats))
        if key == "a0.15-k5":
            replay = score["overall"]["stats"]["v2.0"]
            if replay["correct"] != 200 or not np.isclose(replay["cost"], 4.415584415584416):
                raise ValueError("Legacy main point does not reproduce 200/385 at 4.416")
        cert = {arm: {ref: v2.paired(outcomes[arm], outcomes[ref], order, alpha, kappa)
                      for ref in ("Base", "Single-API", "last-API")} for arm in ARMS}
        result[key] = dict(scores=score, paired=cert)
        diagnostics[key] = {}
        for arm, callback in evaluators.items():
            grid = v2.THRESHOLDS if arm == "v2.0" else GRID
            curve = {str(theta): named(rows, callback(theta), alpha, kappa) for theta in grid}
            diagnostics[key][arm] = dict(points=curve, pareto_thresholds=v2.pareto(curve))
    write(dest / "hybrid-blind.json",
          dict(points=result, diagnostic_threshold_curve=diagnostics, conditional_rates=calibration(rows, pre),
               lock_sha256=digest(lock_path.read_bytes()),
               input_sha256={name: EXPECTED[name] for name in ("blind.json", "blind-telemetry.json")},
               paid_requests=0, local_vllm_requests=0))


def evaluate_policy(rows, arm, alpha, kappa, pre, runtime, tables, legacy, rates, theta):
    return [run_arm(row, arm, alpha, kappa, theta, pre, runtime, tables, legacy, rates) for row in rows]


def main():
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "blind"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.run.resolve()
    if source == dest or source in dest.parents:
        parser.error("Use a separate output directory")
    (fit if args.stage == "fit" else formal)(source, dest)


if __name__ == "__main__":
    main()
