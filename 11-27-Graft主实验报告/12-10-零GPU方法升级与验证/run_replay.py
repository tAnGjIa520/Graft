"""Replay the signed original policies from cached data in an offline namespace."""
import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import audit_icml_r3_offline as audit
from betting import replay

paper = audit.paper
METHODS = (("orig", .5), ("dc-eb", .5), ("dc-ons", .5), ("dc-ons", .75), ("all-ons", .5))


def bounds(price, left, right):
    lo, hi = 0., 0.
    for n in range(paper.MAX_STEPS + 1):
        for a, b in product(left, right):
            if n == 0 and any(x[0] not in ("keep", "single") or x[2] for x in (a, b)):
                continue
            ca, aa = paper.offsets(price, n, a)
            cb, bb = paper.offsets(price, n, b)
            changes = [aa.get(k, 0.)-bb.get(k, 0.) for k in aa.keys() | bb.keys()]
            lo = min(lo, ca-cb+sum(min(0., x) for x in changes))
            hi = max(hi, ca-cb+sum(max(0., x) for x in changes))
    return -(1+price.lam*hi), 1-price.lam*lo


def stream(data, routes, base, price, space, base_space):
    lower, upper = bounds(price, space, base_space)
    left, right = (paper.realizations(data, x, price) for x in (routes, base))
    changed = np.array([a != b for a, b in zip(routes, base, strict=True)])
    candidate, reference = map(audit.utility, (left, right))
    if not np.isfinite(reference).all():
        raise ValueError("Missing baseline utility")
    d = np.where(changed, np.where(np.isfinite(candidate), candidate-reference, lower), 0.)
    assert np.all(candidate[~changed] == reference[~changed])
    marginal, commercial = [], []
    for a, b, row, outcome in zip(routes, base, data.rows, left, strict=True):
        # Shared local execution and the same expert reply can be reused.
        expert = a[1] and a[1] != b[1]
        event = row["specialists"][a[1]]["last"] if expert else None
        cost = price.expert(a[1], event) if expert else 0.
        marginal.append(cost + max(0, a[2]-b[2])*price.verify)
        commercial.append(bool(expert))
    return d, changed, lower, upper, reference, np.asarray(marginal), np.asarray(commercial)


def orders(n, seed):
    rng = np.random.default_rng(seed)
    return np.vstack([np.arange(n), *[rng.permutation(n) for _ in range(200)]])


def summarize(key, evidence, index, method, cap, round_index, lam):
    d, changed, lower, upper, base, shadow, paid = evidence
    stop = replay(d[index], changed[index], lower, upper, round_index, method, cap)["stop"]
    passed = stop[1:][stop[1:] > 0]
    q = np.quantile(passed, [.25, .5, .75]).tolist() if len(passed) else [None]*3
    switched = (stop[:, None] > 0) & (np.arange(len(d)) >= stop[:, None])
    shadow_cost = np.where(~switched, shadow[index], 0.)
    utility = (base[index] + np.where(switched, d[index], 0.) - lam*shadow_cost).mean(axis=1)
    calls = np.sum(~switched & changed[index], axis=1)
    paid_calls = np.sum(~switched & paid[index], axis=1)
    stats = dict(stream=key, round=round_index, method=method, cap=cap, lower=lower, upper=upper,
                 n=len(d), disagreements=int(changed.sum()), mean_gain=float(d.mean()),
                 passes=int(len(passed)), trials=200, stop_q1=q[0], stop_median=q[1], stop_q3=q[2],
                 frozen_stop=int(stop[0]), frozen_shadow_utility=float(utility[0]),
                 mean_shadow_utility=float(utility[1:].mean()), frozen_shadow_disagreements=int(calls[0]),
                 mean_shadow_disagreements=float(calls[1:].mean()),
                 frozen_shadow_commercial=int(paid_calls[0]), mean_shadow_commercial=float(paid_calls[1:].mean()),
                 base_utility=float(base.mean()), candidate_utility=float((base+d).mean()))
    return stats, stop, utility


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--exp1-only", action="store_true")
    args = cli.parse_args()
    isolation = paper.v3.require_isolated_cpu()
    root = args.root
    _, manifest = audit.read_manifest(root/"panel")
    lockfile = root/"eval-lock/policy-lock.json"
    sha = (root/"phase2-authorized-lock.sha256").read_text().split()[0]
    lock = audit.verify_lock(lockfile, sha, manifest)
    assert paper.source_fingerprint() == lock["code_sha256"]
    rows, tier, peers, digests, _ = paper.read_inputs(root/"panel", root/"base-run",
        root/"commercial-run-v2", audit.BLIND, manifest, lock_path=lockfile, lock_sha=sha)
    vectors, _ = paper.encode_rows(rows)
    data = paper.PolicyData(rows, tier, peers, vectors, lock["models"])
    out, empirical_support, exp1_orders = [], {}, {}
    index = orders(len(rows), 120327)

    def route(cohort, strategy):
        if strategy is None:
            return [paper.KEEP]*len(cohort.rows), (paper.KEEP,)
        roster, point = strategy
        name = point["graft_candidate"]
        config = point["policies"][name]
        return (paper.decisions(cohort, roster, paper.Price(**point["price"]), name,
                                config["theta"], config["window"]), paper.by_policy_space(roster, name))

    def report(key, cohort, candidate, price, reference=None, round_index=1, ix=index, methods=METHODS):
        routes, space = candidate
        before, previous_space = route(cohort, reference)
        evidence = stream(cohort, routes, before, price, space, previous_space)
        for method, cap in methods:
            row, stop, utility = summarize(key, evidence, ix, method, cap, round_index, price.lam)
            if key.startswith("Exp1/"):
                exp1_orders.setdefault(key, {})[method, cap] = (stop, utility)
            out.append(row)
        return stop, evidence

    for lam in (.002, .01):
        point = next(p for p in lock["cases"]["S1"]["points"]
                     if p["price"]["key"].startswith("heterogeneous/empirical_rtt/") and p["price"]["lam"] == lam)
        strat = (paper.STRONG, point)
        report(f"Exp1/{lam:g}", data, route(data, strat), paper.Price(**point["price"]))

    if args.exp1_only:
        args.out.mkdir(exist_ok=True, parents=True)
        pairs = []
        for cell, series in exp1_orders.items():
            old_stop, old_utility = series["orig", .5]
            rng = np.random.default_rng(120329)
            bootstrap = rng.integers(0, 200, (10000, 200))
            for (method, cap), (stop, utility) in series.items():
                diff = utility[1:]-old_utility[1:]
                ci = np.quantile(diff[bootstrap].mean(axis=1), [.025, .975])
                pairs.append(dict(cell=cell, method=method, cap=cap, permutations=len(diff),
                                  frozen_delta=float(utility[0]-old_utility[0]),
                                  average_delta=float(diff.mean()),
                                  conditional_mc_bootstrap_95_lower=float(ci[0]),
                                  conditional_mc_bootstrap_95_upper=float(ci[1]),
                                  utility_wins=int(np.sum(diff > 0.)),
                                  earlier_stops=int(np.sum((stop[1:] < old_stop[1:]) & (stop[1:] > 0)))))
        audit.write_csv(args.out/"exp1-paired-shadow.csv", pairs)
        paper.write(args.out/"exp1-paired-shadow.json", paper.pure(dict(isolation=isolation,
                                                               lock_sha=sha, rows=pairs)))
        return

    phase1 = root.parent/"icml2027-rebuttal-upgrade/audit-run-v1/audit-validation-lock.json"
    payload = phase1.read_bytes()
    assert paper.digest(payload) == "2c734195ea61e416e4b473ff2d58b5589b445759ca61d7e9dab0cbfcf5be68c1"
    degradation = json.loads(payload)["degradation"]
    for key, point in degradation.items():
        expert = key.split("/")[0]
        price = paper.Price(**point["price"])
        graft, space = route(data, ((expert,), point))
        matcher = paper.MultiMatcher(point["match_train_labels"])
        deorch = paper.k_actions(data, (expert,), price, matcher, point["bandwidth"]["cost_h"], True)
        for name, actions, options in (("Graft", graft, space), ("DeOrch", deorch, paper.possible((expert,), "last"))):
            report(f"Exp2b/{key}/{name}/clean", data, (actions, options), price)
            trap_price = paper.Price(**{**asdict(price), "fixed": {**price.fixed, paper.TRAP: 4.}})
            replace = lambda a: (a[0], paper.TRAP if a[1] == expert else a[1], a[2])
            report(f"Exp2b/{key}/{name}/silent-trap", data,
                   ([replace(a) for a in actions], tuple(map(replace, options))), trap_price)

    for lam, (method, cap) in product(paper.S4_LAMBDAS, METHODS):
        previous = np.zeros(201, dtype=int)
        strategies = [None]
        for i in range(1, 4):
            case = f"S4-R{i}"
            point = next(p for p in lock["cases"][case]["points"] if p["price"]["lam"] == lam)
            price = paper.Price(**point["price"])
            cohort = paper.subset(data, [j for j, r in enumerate(rows) if r["s4_round"] == i])
            ix = orders(len(cohort.rows), 120328+i)
            current = (paper.CASES[case], point)
            candidate = route(cohort, current)
            pooled = np.zeros(201, dtype=int)
            for j in sorted(set(previous)):
                baseline = strategies[j]
                before, space = route(cohort, baseline)
                ev = stream(cohort, candidate[0], before, price, candidate[1], space)
                d, changed, lo, hi, *_ = ev
                members = np.flatnonzero(previous == j)
                pooled[members] = replay(d[ix[members]], changed[ix[members]], lo, hi, i, method, cap)["stop"]
                if previous[0] == j:
                    frozen_reference = j
                    if i == 3 and method == "orig":
                        empirical_support[f"{lam:g}"] = dict(d=d, changed=changed, lower=lo, upper=hi)
            passed = pooled[1:][pooled[1:] > 0]
            q = np.quantile(passed, [.25, .5, .75]).tolist() if len(passed) else [None]*3
            out.append(dict(stream=f"Exp3/{lam:g}", method=method, cap=cap, round=i, n=len(cohort.rows),
                            frozen_reference=frozen_reference, frozen_stop=int(pooled[0]), passes=len(passed),
                            trials=200, stop_q1=q[0], stop_median=q[1], stop_q3=q[2],
                            starting_deployments=dict(Counter(map(int, previous[1:])))))
            previous[pooled > 0] = i
            strategies.append(current)
    args.out.mkdir(exist_ok=True, parents=True)
    audit.write_csv(args.out/"replay.csv", out)
    paper.write(args.out/"replay.json", paper.pure(dict(rows=out, lock_sha=sha, digests=digests,
                isolation=isolation, s4r3_empirical_support=empirical_support)))


if __name__ == "__main__":
    main()
