"""Post-lock Graft v2 evaluation over original, re-split, and historical panels."""
import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import statistics as st

import numpy as np
from scipy.stats import binomtest
import audit_icml_historical as historical
from routing_model import ORTHO, PARTIAL, TIER, Expert, Router, actions, audit, paper, v3

FEES = (.0093, .0302, .2246, .4492)
THETA = (0., .005, .01, .02, .04, .06, .1)
COMPARATORS = ("Best Last-New", "DeOrch CA Tuned", "Cascade Routing (Tier1+2)")


def resplit(rows, seed):
    rng = np.random.default_rng(seed)
    splits = [[], [], []]
    for domain in sorted({r["domain"] for r in rows}):
        group = sorted((r for r in rows if r["domain"] == domain), key=lambda r: r["id"])
        indexes = rng.permutation(len(group))
        for target, part in zip(splits, np.split(indexes, [100, 150]), strict=True):
            target.extend(group[i] for i in part)
    if tuple(map(len, splits)) != (400, 200, 760):
        raise ValueError("unexpected prospective stratum sizes")
    return splits


def handle(seed, split, cache, lock, output, *, historical_point=False, trap_case=None, token_only=False):
    train, val, test = split
    assert len({r["id"] for rows in split for r in rows}) == sum(map(len, split))
    vectors, records, tier, peers = cache
    roster = historical.ROSTER if historical_point else paper.CASES[trap_case or "S1"]
    print(f"{seed} fit Graft v2", flush=True)
    model = Router(train, records, roster, token_prices=not historical_point and not trap_case)
    val_pred = model.predict(val, records)
    pre = audit.PreExec(train, records)
    train_match = ([vectors[r["id"]] for r in train], paper.expert_labels(train, roster))
    matcher = paper.MultiMatcher(train_match)
    empirical = .0302
    if seed == "frozen" or trap_case:
        models = lock["models"]
    else:
        print(f"{seed} fit Graft v1 comparators", flush=True)
        fit = paper.fit_graft(train, records) if not historical_point else {
            historical.MODEL: historical.fit18(train, records)[historical.MODEL]}
        models = {"graft": fit}

    def data(rows):
        return SimpleNamespace(rows=rows, peers=peers, vectors=vectors,
                               graft=paper.predict_graft(rows, records, models["graft"]),
                               models=models, _oof={})

    va = data(val)
    va.future = lambda names: paper.PolicyData.future(va, names)
    expected = paper.expected_tokens(train) if not historical_point else {}
    if historical_point:
        points = [(str(k), paper.Price(str(k), lam, empirical,
                  {historical.MODEL:k}, {}, {})) for k, lam in product((5, 10, 20), paper.LAMBDAS)]
    elif trap_case:
        points = [(trap_case, p) for p in paper.prices_for_lock(lock["token_prices"], expected, empirical)[trap_case]]
    else:
        points = [(p.key.split("/")[0], p) for p in paper.prices(lock["token_prices"], expected, empirical)
                  if "/empirical_rtt/" in p.key]
        points.extend(("heterogeneous", replace(p, verify=fee)) for family, p in points.copy()
                      if family == "heterogeneous" for fee in FEES if fee != empirical)
    if token_only:
        points = [(family, p) for family, p in points if family == "token"]
    chosen = []
    n_val = len(val)
    oof_rows = [r for r in train if r["id"] in model.oof]
    for cell_i, (family, price) in enumerate(points):
        candidates = paper.CASES[family] if family in ("S2", "S3") else roster
        if candidates != roster:
            continue
        by_detector = {d: model.information(price, d) for d in (TIER, ORTHO)}
        heads = {d: value[0] for d, value in by_detector.items()}
        oof_heads = {d: value[1] for d, value in by_detector.items()}
        cfgs = [("keep", 0., TIER, None)]
        cfgs += [("constant", 0., TIER, m) for m in roster]
        cfgs += [(mode, t, ORTHO, None) for mode, t in product(("bypass", "cascade", "selective", "hybrid"), THETA)]
        ablations = {"Cascade Routing (Tier1+2)": ("cascade", TIER),
                     "Cascade Routing + Orthogonal-1Peer": ("verified", ORTHO),
                     "Cascade + Partial-1Peer": ("verified", PARTIAL),
                     "Cascade + Ordered-1Peer": ("verified", v3.FUSION1),
                     "Cascade + 2-Peer (15d)": ("verified", v3.FUSION),
                     "Cascade + 2-Peer (18d)": ("verified", "2-Peer-18d"),
                     "Cascade + Self-Verify": ("verified", audit.SELF)}

        def route(rows, pred, cfg, hr):
            return actions(rows, pred, peers, roster, price, cfg, hr)

        def score(cfg):
            return paper.matching_score(va, route(val, val_pred, cfg, heads), price)

        def score_joint(cfg, val_score):
            ordered = []
            for task in oof_rows:
                tid = task["id"]
                ordered.extend(route([task], model.oof, cfg, {d: v[tid] for d, v in oof_heads.items()}))
            oof_score = paper.matching_score(SimpleNamespace(rows=oof_rows), ordered, price)
            return (n_val*val_score + len(oof_rows)*oof_score)/(n_val+len(train))

        val_scores = {cfg: score(cfg) for cfg in cfgs}
        route_cfg = {"Graft v2 (Val-only)": max(cfgs, key=val_scores.get),
                     "Graft v2": max(cfgs, key=lambda cfg: score_joint(cfg, val_scores[cfg]))}
        for name, (mode, detector) in ablations.items():
            menu = [cfgs[0], *[(mode, t, detector, None) for t in THETA]]
            route_cfg[name] = max(menu, key=score)

        best_last = max(roster, key=lambda m: score(("constant", 0., TIER, m)))
        h = max(paper.deorch.H_REL, key=lambda h: paper.matching_score(
            va, paper.k_actions(va, roster, price, matcher, h, True), price))
        pre_name = audit.PRE[0]
        costs = [st.fmean(c for r in train if (c := price.cost(r, paper.last_action(r, m))) is not None)
                 for m in (None, *roster)]
        options = {c: pre.fit(roster, price, pre_name, c) for c in (.01, .1, 1., 10.)}
        c = max(options, key=lambda c: paper.matching_score(
            va, pre.actions(va, records, roster, price, pre_name, options[c], costs), price))
        old = max(((name, t, w) for name in paper.GRAFT for t in paper.THETA
                  for w in (paper.WINDOWS if name == paper.GRAFT[2] else (None,))),
                  key=lambda cfg: paper.matching_score(va, paper.decisions(va, roster, price, *cfg), price))
        chosen.append((family, price, heads, route_cfg, best_last, h, c, options[c], costs, old))
        if cell_i % 7 == 0:
            print(f"{seed} locked {cell_i+1}/{len(points)}", flush=True)

    partition = {k: paper.digest(paper.canonical([r["id"] for r in rows]))
                 for k, rows in zip(("train", "val", "test"), split, strict=True)}
    locks = [dict(family=f, price=p.key, fee=p.verify, configs=c, best_last=m, h=h, c=reg, old=o)
             for f, p, _, c, m, h, reg, _, _, o in chosen]
    paper.write(output/f"routing-lock-{seed}.json", paper.pure(dict(seed=seed, partition=partition,
        qualification="post-lock architectural refinement" if seed == "frozen" or trap_case else "independent re-split",
        effective_oof=len(oof_rows), settings=locks,
        peer_selection=model.models[0].stacked(model.groups).choices,
        peer_evidence=model.models[0].stacked(model.groups).selection_evidence)))
    tb, test_pred = data(test), model.predict(test, records)
    tb.future = lambda names: paper.PolicyData.future(tb, names)
    results, paired, grid = [], [], defaultdict(list)
    for family, price, heads, configs, best_last, h, _, pre_head, costs, old in chosen:
        routing = {name: actions(test, test_pred, peers, roster, price, cfg, heads) for name, cfg in configs.items()}
        routing["Base"] = [paper.KEEP]*len(test)
        routing["Best Last-New"] = [paper.last_action(r, best_last) for r in test]
        routing["DeOrch CA Tuned"] = paper.k_actions(tb, roster, price, matcher, h, True)
        routing[audit.PRE[0]] = pre.actions(tb, records, roster, price, audit.PRE[0], pre_head, costs)
        routing["Graft v1 (Auto)"] = paper.decisions(tb, roster, price, *old)
        scored = {name: paper.realizations(tb, decisions, price) for name, decisions in routing.items()}
        key = dict(seed=seed, family=family, fee=price.verify, lam=price.lam)
        for name, values in scored.items():
            row = paper.summary(values, price)
            results.append(dict(**key, arm=name, **row))
            grid[family, price.verify, name].append((row["cost"], row["accuracy"]))
        for name in COMPARATORS:
            d = audit.utility(scored["Graft v2"])-audit.utility(scored[name])
            d = d[np.isfinite(d)]
            win, loss = int(np.sum(d > 1e-12)), int(np.sum(d < -1e-12))
            paired.append(dict(**key, comparator=name, n=len(d), win=win, loss=loss,
                               win_rate=win/len(d), mean_delta=float(d.mean()),
                               sign_p=binomtest(win, win+loss).pvalue if win+loss else 1.))
    frontiers = []
    for (family, fee, arm), points in grid.items():
        anchor = grid[family, fee, "Base"][0]
        maximum = max(x for (f, p, _), entries in grid.items() if (f, p) == (family, fee) for x, _ in entries)
        ceilings = [maximum]
        if family == "heterogeneous" and anchor[0] < 10.71 and maximum != 10.71:
            ceilings.append(10.71)
        for upper in ceilings:
            score = v3.curve_metrics([anchor, *points], anchor[0], upper, 1., None, None)["normalized_auacc"]
            frontiers.append(dict(seed=seed, family=family, fee=fee, arm=arm, upper=upper,
                                  truncated=upper != maximum, nAUACC=score))
    paper.write(output/f"routing-{seed}.json", paper.pure(dict(points=results, pairwise=paired, frontiers=frontiers)))
    print(f"{seed} complete", flush=True)
    Expert.capability.cache_clear()
    Expert.stacked.cache_clear()
    Router.costs.cache_clear()
    Router.fold_predictions.cache_clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prospective", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", default="frozen")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--peers", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--token-only", action="store_true")
    args = parser.parse_args()
    root = args.prospective
    isolation = v3.require_isolated_cpu()
    _, manifest = audit.read_manifest(root/"panel")
    lockfile = root/"eval-lock/policy-lock.json"
    sha = (root/"phase2-authorized-lock.sha256").read_text().split()[0]
    lock = audit.verify_lock(lockfile, sha, manifest)
    assert paper.source_fingerprint() == lock["code_sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    paper.write(args.out/f"cpu-env-{args.seed}.json", paper.pure(isolation))
    if args.history:
        rows, telemetry = v3.load_panel(args.history)
        assert paper.digest(args.peers.read_bytes()) == json.loads((args.archive/"run.json").read_bytes())["peer_cache_sha256"]
        peers = v3.read_verification(rows, args.peers)
        vectors, _ = paper.encode_rows(rows)
        cache = (vectors, v3.records(rows, vectors, telemetry, peers), telemetry[v3.cascade.TIERS[1]], peers)
        seeds = v3.SEEDS if args.seed == "all-historical" else [int(args.seed)]
        for seed in seeds:
            if (args.out/f"routing-{seed}.json").exists() and len(seeds) > 1:
                continue
            part = v3.stratify(rows, seed)
            split = [historical.attach(p) for p in (part.train, part.val, part.test)]
            prior = json.loads((args.archive/f"seed-{seed}.json").read_bytes())
            assert prior["partition_ids_sha"] == {key: paper.digest(paper.canonical([r["id"] for r in p]))
                for key, p in zip(("train", "val", "test"), split, strict=True)}
            handle(seed, split, cache, lock, args.out, historical_point=True)
    else:
        loaded = [paper.read_inputs(root/"panel", root/"base-run", root/"commercial-run-v2",
                  s, manifest, lock_path=lockfile, lock_sha=sha) for s in (*paper.ADAPT, audit.BLIND)]
        assert all(x[3] == lock["source_sha256"][s] for x, s in zip(loaded, paper.ADAPT))
        rows = sum((x[0] for x in loaded), [])
        vectors, _ = paper.encode_rows(rows)
        tier = {k: v for part in loaded for k, v in part[1].items()}
        peers = {k: v for part in loaded for k, v in part[2].items()}
        records = v3.records(rows, vectors, {v3.cascade.TIERS[1]: tier}, peers)
        seeds = ("101", "102", "103", "104", "105") if args.seed == "all-prospective" else (
                 ("S2", "S3") if args.seed == "all-traps" else (args.seed,))
        for seed in seeds:
            if (args.out/f"routing-{seed}.json").exists() and len(seeds) > 1:
                continue
            trap_case = seed if seed in ("S2", "S3") else None
            split = [x[0] for x in loaded] if seed == "frozen" or trap_case else resplit(rows, int(seed))
            handle(seed, split, (vectors, records, tier, peers), lock, args.out, trap_case=trap_case,
                   token_only=args.token_only)


if __name__ == "__main__":
    main()
