"""Read-only ICML Round 3 analysis of the previously reported prospective freeze."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import statistics as st

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import eval_prospective_paper as paper
from build_prospective_panel import BLIND, read_manifest, verify_lock
from fugu_ultra_repro.graft.certify import betting_sequential_certify


v3 = paper.v3
SELF = "Fusion-SelfVerify"
DETECTORS = (v3.TIER, SELF, v3.FUSION1, v3.FUSION)
CHECKS = {v3.TIER: 0, SELF: 1, v3.FUSION1: 1, v3.FUSION: 2}
CASCADE = {
    "Cascade Routing (Tier1+2)": (v3.TIER, 15),
    "Cascade Routing + Fusion-1Peer (15d)": (v3.FUSION1, 15),
    "Cascade Routing + Fusion-2Peer (15d)": (v3.FUSION, 15),
    "Cascade Routing + Fusion-2Peer (18d)": (v3.FUSION, 18),
}
PRE = ("Pre-Exec PCA-32 L2-LogReg", "Pre-Exec PCA-32 Cost-Aware Ridge")
AUTO = "Graft (Auto-Mode)"
REFERENCES = (AUTO, paper.GRAFT[0], "Best Last-New")
COSTS = (0.0093, 0.0302, 0.2246, 0.4492)
FIXED_THETA = (0., .02, .04, .06, .10)
POINT_REPS = 10_000
FRONTIER_REPS = 2_000
SEED = 120327


def observer(state, name):
    if name == SELF:
        return {"tier_cal_logit": float(v3.logit(state[v3.TIER])), **state["peers"]["Self-Verify"]}
    return v3.observer_features(state, name)


def compact15(items, states, name):
    def one(item, state):
        pre = float(v3.logit(state["pre"]))
        detector = float(v3.logit(state["det"][name]))
        return {"z_pre_glm": float(v3.logit(state["glm_pre"])), "z_pre_base": pre,
                "base_logit": detector, "delta_logit": detector - pre, **item["structure"],
                **{f"cluster_{i}": float(value) for i, value in enumerate(state["clusters"])}}
    return [one(item, state) for item, state in zip(items, states, strict=True)]


class SymmetricFit(v3.CrossFit):
    def stacked(self, group):
        if group not in self._stack:
            ix = self.indices(group)
            upstream = self.out_of_fold(group, self.upstream)
            models = {name: v3.fit_calibrated([observer(state, name) for state in upstream],
                       self.y0[ix], self.folds[ix]) for name in DETECTORS if name != v3.TIER}
            self._stack[group] = SymmetricStack(self.upstream(group), models)
        return self._stack[group]

    def capability(self, group):
        ix = self.indices(group)
        states = self.out_of_fold(group, self.stacked)
        items = v3.pick(self.items, ix)
        return {name: v3.fit_capability(compact15(items, states, name), self.y0[ix], self.ym[ix], self.folds[ix])
                for name in DETECTORS}

    def freeze(self, ids):
        base = np.empty(len(ids))
        delta = {name: {kind: np.empty(len(ids)) for kind in ("joint", "conditional")} for name in DETECTORS}
        prob = {name: np.empty(len(ids)) for name in DETECTORS}
        for fold in self.all:
            group = tuple(member for member in self.all if member != fold)
            ix = self.indices((fold,))
            items = v3.pick(self.items, ix)
            states = self.stacked(group).predict(items)
            heads = self.capability(group)
            base[ix] = [row["pre"] for row in states]
            for name, head in heads.items():
                p0 = np.array([row["det"][name] for row in states])
                prob[name][ix] = p0
                for kind, prediction in head.both(compact15(items, states, name), p0).items():
                    delta[name][kind][ix] = prediction
        heads = self.capability(self.all)
        for name, head in heads.items():
            head.selected = min(delta[name], key=lambda kind: np.mean((self.ym - delta[name][kind]) ** 2))
        return paper.pure({
            **paper.freeze_object(self.stacked(self.all), heads),
            "oof_ids": ids, "oof_pre": base, "oof_det": prob,
            "oof_expert": {name: delta[name][head.selected] for name, head in heads.items()},
        })


class SymmetricStack(v3.DetectorStack):
    def predict(self, items):
        states = self.first.predict(items)
        values = {name: model.predict([observer(r, name) for r in states])
                  for name, model in self.observers.items()}
        for i, row in enumerate(states):
            row["det"] = {v3.TIER: row[v3.TIER], **{name: float(score[i]) for name, score in values.items()}}
        return states


def fit_symmetric(train, records, roster):
    result = {}
    for name in roster:
        cohort = [r for r in train if v3.eligible(r) and r["specialists"][name]["last"] is not None]
        y0 = np.array([r["arms"]["Base"]["correct"] for r in cohort])
        ym = np.array([r["specialists"][name]["last"]["correct"] for r in cohort])
        ids = [r["id"] for r in cohort]
        result[name] = SymmetricFit([records[tid] for tid in ids], y0, ym, v3.hybrid.split_folds(y0)).freeze(ids)
    return result


def predict_symmetric(rows, records, fits):
    ids = [row["id"] for row in rows if row["id"] in records]
    items = [records[tid] for tid in ids]
    values = {tid: {} for tid in ids}
    for name, fit in fits.items():
        original, heads = paper.restore(fit)
        states = SymmetricStack(original.first, original.observers).predict(items)
        scores = {key: head.predict(compact15(items, states, key),
                                    np.array([r["det"][key] for r in states])) for key, head in heads.items()}
        for i, tid in enumerate(ids):
            values[tid][name] = {"pre": states[i]["pre"], "expert_pre": states[i]["glm_pre"],
                                 "det": states[i]["det"], "expert": {k: float(v[i]) for k, v in scores.items()}}
    return values


def oof_pool(fit, roster, detector):
    mapping = [{tid: i for i, tid in enumerate(fit[name]["oof_ids"])} for name in roster]
    common = sorted(set(mapping[0]).intersection(*mapping[1:]))
    ix = [np.array([loc[tid] for tid in common]) for loc in mapping]
    avg = np.mean([np.asarray(fit[name]["oof_pre"])[indices] for name, indices in zip(roster, ix)], axis=0)
    gap = np.stack([np.asarray(fit[name]["oof_expert"][detector])[indices] -
                    np.asarray(fit[name]["oof_det"][detector])[indices]
                    for name, indices in zip(roster, ix)], axis=1)
    return avg, gap


def checks(row, peers, detector):
    if not CHECKS[detector]:
        return 0
    author = row["arms"]["Base"]["route"][-1]
    alternates = [role for role in paper.ROLES if role != author]
    ids = [author] if detector == SELF else alternates[:CHECKS[detector]]
    return len(ids) if all(peers[row["id"]][role]["context_status"] == "ok" for role in ids) else 0


def continuation(row, state, roster, price, detector, count, theta):
    scores = [state[name]["expert"][detector] - state[name]["det"][detector]
              - price.lam * price.expert(name) - theta for name in roster]
    best = int(np.argmax(scores))
    return ("cascade", roster[best], count) if scores[best] > 0. else ("keep", "", count)


def cascade_routes(data, sym, symfit, roster, price, name, theta, *, forced=False):
    detector, dims = CASCADE[name] if name in CASCADE else (name, 15)
    source = sym if dims == 15 else data.graft
    fit = symfit if dims == 15 else data.models["graft"]
    lookup = {key: oof_pool(fit, roster, key) for key in {detector, v3.TIER}}
    fees = np.array([price.expert(name) for name in roster])
    result = []
    for row in data.rows:
        if theta is None or not v3.eligible(row):
            result.append(paper.KEEP)
            continue
        state = source[row["id"]]
        count = checks(row, data.peers, detector)
        actual = detector if count else v3.TIER
        if not forced:
            p0 = st.fmean(state[name]["pre"] for name in roster)
            last_cost = price.local(row["arms"]["Base"]["calls"][-1])
            bypass = np.array([state[name]["expert_pre"] - p0 for name in roster])
            bypass -= price.lam * (fees - last_cost) + theta
            prior, gap = lookup[detector]
            neighbors = np.argsort(np.abs(prior - p0), kind="stable")[:48]
            unlock = np.maximum(0., np.max(gap[neighbors] - price.lam * fees - theta, axis=1))
            cont = float(unlock.mean() - price.lam * CHECKS[detector] * price.verify)
            best = int(np.argmax(bypass))
            if bypass[best] > max(0., cont):
                result.append(("bypass", roster[best], 0))
                continue
            if cont <= 0.:
                result.append(paper.KEEP)
                continue
        result.append(continuation(row, state, roster, price, actual, count, theta))
    return result


class PreExec:
    def __init__(self, train, records):
        ids = [r["id"] for r in train if r["id"] in records]
        structure = self.structure(records, ids)
        self.feature_mean = structure.mean(axis=0)
        self.feature_scale = np.where(structure.std(axis=0) > 0., structure.std(axis=0), 1.)
        embed = np.array([records[i]["embedding"] for i in ids])
        self.embed_mean = embed.mean(axis=0)
        _, _, basis = np.linalg.svd(embed - self.embed_mean, full_matrices=False)
        self.components = basis[:32]
        self.train = [r for r in train if r["id"] in records]
        self.x = self.transform(records, ids)

    @staticmethod
    def structure(records, ids):
        return np.nan_to_num(np.array([
            [*records[i]["structure"].values(), records[i]["pre"]["planner_role_logprob"]] for i in ids
        ], dtype=float))

    def transform(self, records, ids):
        embed = np.asarray([records[i]["embedding"] for i in ids])
        projected = (embed - self.embed_mean) @ self.components.T
        plan = (self.structure(records, ids) - self.feature_mean) / self.feature_scale
        return np.column_stack((projected, plan))

    def fit(self, roster, price, name, regularization):
        specs = (None, *roster)
        heads = []
        for expert in specs:
            routes = [paper.last_action(r, expert) for r in self.train]
            scored = [paper.realized(r, a, price) for r, a in zip(self.train, routes)]
            available = np.array([s is not None and s["utility"] is not None for s in scored])
            key = "correct" if name == PRE[0] else "utility"
            y = np.array([s[key] for s, include in zip(scored, available) if include])
            if not len(y):
                raise ValueError("Missing pre-execution training labels")
            features = self.x[available]
            if name == PRE[0]:
                head = logistic(features, y, regularization)
            else:
                center = features.mean(axis=0)
                centered = features - center
                n_features = centered.shape[1]
                coef = np.linalg.solve(centered.T @ centered + regularization * np.eye(n_features),
                                       centered.T @ (y - y.mean()))
                head = {"coef": coef.tolist(), "intercept": float(y.mean() - center @ coef)}
            heads.append(head)
        return heads

    def actions(self, data, records, roster, price, name, heads, costs):
        rows = [r for r in data.rows if r["id"] in records]
        x = self.transform(records, [r["id"] for r in rows])
        def probability(head):
            if "constant" in head:
                return np.full(len(x), head["constant"])
            z = x @ head["coef"] + head["intercept"]
            return 1. / (1. + np.exp(-np.clip(z, -40, 40)))
        if name == PRE[0]:
            estimates = [probability(h) for h in heads]
            values = np.column_stack(estimates) - price.lam * np.asarray(costs)
        else:
            values = np.column_stack([x @ head["coef"] + head["intercept"] for head in heads])
        selected = {r["id"]: (None, *roster)[i] for r, i in zip(rows, np.argmax(values, axis=1))}
        return [paper.last_action(r, selected.get(r["id"])) for r in data.rows]


def logistic(x, y, c):
    if len(np.unique(y)) == 1:
        return {"constant": float(y[0])}
    design = np.column_stack((x, np.ones(len(x))))
    n = len(y)

    def objective(w):
        z = design @ w
        loss = np.mean(np.logaddexp(0, z) - y * z) + (w[:-1] @ w[:-1]) / (2 * c * n)
        grad = design.T @ (expit(z) - y) / n
        grad[:-1] += w[:-1] / (c * n)
        return loss, grad

    fit = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Pre-execution logistic fit did not converge: {fit.message}")
    return {"coef": fit.x[:-1].tolist(), "intercept": float(fit.x[-1])}


def summarize(rows, scores, refs, price, domain):
    selected = [i for i, r in enumerate(rows) if domain == "overall" or domain == r["domain"]
                or domain == "K=1" and len(r["arms"]["Base"]["route"]) == 1
                or domain == "K>=2" and len(r["arms"]["Base"]["route"]) >= 2]
    values = [scores[i] for i in selected]
    positions = [i for i in selected if scores[i] is not None and refs[i] is not None and
                 scores[i]["utility"] is not None and refs[i]["utility"] is not None]
    report = paper.summary(values, price)
    report["utility_regression"] = (st.fmean(scores[i]["utility"] < refs[i]["utility"] for i in positions)
                                    if positions else None)
    return report


def statistics(a, b, weights):
    both = np.isfinite(a) & np.isfinite(b)
    n = int(both.sum())
    if not n:
        return {"paired_n": 0}
    delta = np.where(both, a - b, 0.)
    estimate = float(delta.sum() / n)
    denom = weights @ both.astype(np.float64)
    boot = np.divide(weights @ delta, denom, out=np.full(len(weights), np.nan), where=denom > 0)
    return sampled(estimate, boot[np.isfinite(boot)], n)


def sampled(estimate, boot, n):
    p = (1 + np.sum(np.abs(boot - estimate) >= abs(estimate) - 1e-14)) / (len(boot) + 1)
    low, high = np.quantile(boot, (.025, .975))
    return dict(paired_n=n, delta=estimate, p=float(p), low=float(low), high=float(high),
                draws=len(boot))


def utility(scores):
    return np.array([v["utility"] if v is not None and v["utility"] is not None else np.nan for v in scores])


def cost_grid(lock, family, lam, fee, *, trap_cost=None):
    point = next(p for p in lock["cases"]["S1"]["points"]
                 if p["price"]["key"].startswith(family + "/") and p["price"]["lam"] == lam and
                 "/empirical_rtt/" in p["price"]["key"])
    fields = dict(point["price"])
    fields["verify"] = fee
    if trap_cost is not None:
        fields["fixed"] = {**fields["fixed"], paper.TRAP: trap_cost}
    return paper.Price(**fields)


def train_lock(train, val, vectors, lock):
    train_rows, _, _ = train
    val_rows, val_tier, val_peers = val
    make = lambda rows, tier, peers: v3.records(rows, vectors, {v3.cascade.TIERS[1]: tier}, peers)
    tr, va = make(*train), make(*val)
    new = fit_symmetric(train_rows, tr, paper.MODELS)
    pre = PreExec(train_rows, tr)
    validation = paper.PolicyData(val_rows, val_tier, val_peers, vectors, lock["models"])
    sym = predict_symmetric(val_rows, va, new)
    empirical = lock["empirical_verify"]["empirical_c"]
    cells = {}
    cost_settings = list(product(("heterogeneous", "equal", "token"), paper.LAMBDAS, (empirical, *COSTS)))
    for family, lam, fee in cost_settings:
        price = cost_grid(lock, family, lam, fee)
        key = cell_key("S1", family, lam, fee)
        cells[key] = lock_point(validation, va, sym, new, pre, paper.STRONG, price)
    for case, trap in product(("S2", "S3"), (1, 4)):
        price = cost_grid(lock, "heterogeneous", .01, empirical, trap_cost=trap)
        cells[cell_key(case, "heterogeneous", .01, empirical, trap)] = lock_point(
            validation, va, sym, new, pre, paper.CASES[case], price, pre_enabled=False,
        )
    degradation = {}
    for expert, lam in product(paper.STRONG[:2], paper.S4_LAMBDAS):
        price = cost_grid(lock, "heterogeneous", lam, empirical)
        if expert == paper.STRONG[0]:
            selected = next(p for p in lock["cases"]["S4-R1"]["points"] if p["price"]["lam"] == lam)
        else:
            train_labels = paper.expert_labels(train_rows, (expert,))
            selected = paper.tune_costs((lock["train_vectors"], train_labels), validation, (expert,), price)
        degradation[f"{expert}/{lam:g}"] = selected
    return new, cells, pre, degradation


def cell_key(case, family, lam, fee, trap=None):
    return f"{case}/{family}/{lam:g}/{fee:.12g}" + (f"/trap-{trap}" if trap else "")


def objective(data, routes, price):
    return paper.matching_score(data, routes, price)


def lock_point(val, records, sym, fits, pre, roster, price, *, pre_enabled=True):
    best = {}
    for name in CASCADE:
        def value(theta):
            return objective(val, cascade_routes(val, sym, fits, roster, price, name, theta), price)
        best[name] = max(paper.THETA, key=lambda theta: (value(theta), theta is None))
    if pre_enabled:
        targets = [[price.cost(r, paper.last_action(r, name)) for r in val.rows]
                   for name in (None, *roster)]
        costs = [st.fmean(x for x in values if x is not None) for values in targets]
        for name, grid in zip(PRE, ((.01, .1, 1., 10.), (.1, 1., 10., 100.))):
            options = {c: pre.fit(roster, price, name, c) for c in grid}
            chosen = max(grid, key=lambda c: objective(
                val, pre.actions(val, records, roster, price, name, options[c], costs), price))
            best[name] = dict(costs=costs, c=chosen, heads=options[chosen])
    base = {name: max(((objective(val, paper.decisions(val, roster, price, name, theta, w), price),
                      theta, w) for theta in paper.THETA for w in (paper.WINDOWS if name == paper.GRAFT[2] else (None,))),
                    key=lambda x: (x[0], x[1] is None)) for name in paper.GRAFT}
    # Preserve the signed Auto-Mode's validation-only selection rule for the extra fee grid.
    auto = max(paper.GRAFT, key=lambda name: base[name][0])
    best_last = max(roster, key=lambda name: objective(val, [paper.last_action(r, name) for r in val.rows], price))
    return {"price": asdict(price), "roster": roster, "new": best, "graft": base, "auto": auto,
            "Best Last-New": best_last}


def evaluate_cell(data, records, sym, symfit, locked, pre):
    price = paper.Price(**locked["price"])
    roster = tuple(locked["roster"])
    rows = data.rows
    actions = {paper.BASE: [paper.KEEP] * len(rows),
               "Best Last-New": [paper.last_action(r, locked["Best Last-New"]) for r in rows]}
    for name, cfg in locked["new"].items():
        if name in PRE:
            actions[name] = pre.actions(data, records, roster, price, name,
                                        cfg["heads"], cfg["costs"])
        else:
            actions[name] = cascade_routes(data, sym, symfit, roster, price, name, cfg)
    for name, (_, theta, window) in locked["graft"].items():
        actions[name] = paper.decisions(data, roster, price, name, theta, window)
    actions[AUTO] = actions[locked["auto"]]
    return {k: paper.realizations(data, route, price) for k, route in actions.items()}


def draws(n, count, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1. / n), size=count).astype(np.float64)


def bootstrap_frontiers(rows, scores, comparison, weights, ceiling=None):
    names = tuple(scores[0])
    # Common costs and labels for every point and every comparator.
    common = np.array([all(cell[name][i] is not None and cell[name][i]["cost"] is not None
                           for cell in scores for name in names) for i in range(len(rows))])
    wc = weights[:, common]
    valid = wc.sum(axis=1) > 0.
    wc = wc[valid] / wc[valid].sum(axis=1, keepdims=True)
    idx = np.flatnonzero(common)
    mean = np.full((1, len(idx)), 1. / len(idx))
    sample = np.vstack((mean, wc))
    matrix = np.array([[[[cell[name][i][key] for i in idx] for key in ("cost", "correct")]
                        for cell in scores] for name in names])
    samples = (sample @ matrix.reshape(-1, len(idx)).T).reshape(len(sample), len(names), len(scores), 2)
    result = np.empty((len(sample), len(names)))
    baseline = names.index(paper.BASE)
    for i, replicate in enumerate(samples):
        anchor = tuple(replicate[baseline, 0])
        xmax = float(replicate[:, :, 0].max()) if ceiling is None else ceiling
        for j, series in enumerate(replicate):
            result[i, j] = v3.curve_metrics([anchor, *map(tuple, series)], anchor[0], xmax, 1., None, None)[
                "normalized_auacc"]
    metrics = []
    for j, name in enumerate(names):
        point = {"arm": name, "n": len(idx), "nAUACC": float(result[0, j]),
                 "ceiling": float(ceiling if ceiling is not None else samples[0, :, :, 0].max())}
        metrics.append({**point, "reference": ""})
        if name in comparison:
            for ref in REFERENCES:
                k = names.index(ref)
                diffs = result[:, j] - result[:, k]
                metrics.append({**point, "reference": ref, **sampled(float(diffs[0]), diffs[1:], len(idx))})
    return metrics


def stop_times(values, delta):
    """Vectorized BettingLowerCS first crossing with the same predictable stakes."""
    values = np.atleast_2d(values)
    n = values.shape[1]
    data = (values + 1.) / 2.
    running = np.cumsum(data, axis=1) + .5
    t = np.arange(1., n + 1)
    variance = np.cumsum(np.square(data - running / (t + 1)), axis=1)
    prior = np.column_stack((np.zeros(len(values)), variance[:, :-1])) + .25
    stake = np.minimum(1., np.sqrt(2 * np.log(2 / delta) / (prior * np.log1p(t))))
    crossing = np.cumsum(np.log1p(stake * (data - .5)), axis=1) > np.log(1 / delta)
    return np.where(crossing.any(axis=1), crossing.argmax(axis=1) + 1, 0)


def normalized_delta(candidate, reference, span, epsilon=0.):
    a, b = utility(candidate), utility(reference)
    effect = a - b
    measured = effect[np.isfinite(effect)]
    if (np.abs(measured) > span + 1e-8).any():
        raise ValueError("Observed paired effect exceeds the frozen bound")
    scaled = np.where(np.isfinite(effect), (effect + epsilon) / (span + epsilon), -1.)
    return np.clip(scaled, -1., 1.)


def permutation_tables(data, degrade):
    rows = data.rows
    n = len(rows)
    rng = np.random.default_rng(SEED + 20)
    index = np.stack([rng.permutation(n) for _ in range(200)])
    result = []
    for key, point in degrade.items():
        expert = key.split("/")[0]
        price = paper.Price(**point["price"])
        candidate = point["graft_candidate"]
        cfg = point["policies"][candidate]
        graft = paper.decisions(data, (expert,), price, candidate, cfg["theta"], cfg["window"])
        train_labels = point["match_train_labels"]
        matcher = paper.MultiMatcher(train_labels)
        deorch = paper.k_actions(data, (expert,), price, matcher, point["bandwidth"]["cost_h"], True)
        for label, routes, spaces in (
            ("Graft + BCS", graft, paper.by_policy_space((expert,), candidate)),
            ("DeOrch + BCS", deorch, paper.possible((expert,), "last")),
        ):
            for stress in ("clean", "silent-trap"):
                active = price
                actual = routes
                if stress == "silent-trap":
                    active = paper.Price(**{**asdict(price), "fixed": {**price.fixed, paper.TRAP: 4.}})
                    actual = [(mode, paper.TRAP if model == expert else model, c) for mode, model, c in routes]
                base = paper.realizations(data, [paper.KEEP] * n, active)
                selected = paper.realizations(data, actual, active)
                span = 1. + price.lam * paper.max_pair_gap(price, spaces, (paper.KEEP,))
                diff = normalized_delta(selected, base, span)
                # Keep the clean decision-time candidate bound during silent degradation:
                # the price collision is 4 in the published flash stress test.
                orders = stop_times(diff[index], .05)
                passed = orders[orders > 0]
                quantiles = np.quantile(passed, (.25, .5, .75)).tolist() if len(passed) else [None] * 3
                result.append({"expert": expert, "lambda": price.lam, "policy": label, "stream": stress,
                               "trials": len(index), "pass_rate": float(np.mean(orders > 0)),
                               "blocked_rate": float(np.mean(orders == 0)),
                               "stop_q1": quantiles[0], "stop_median": quantiles[1], "stop_q3": quantiles[2],
                               "frozen_stop": int(stop_times(diff, .05)[0]), "ungated_accuracy": paper.summary(selected, active)["accuracy"],
                               "mean_delta": float(np.nanmean(utility(selected) - utility(base)))})
    return result


def sequential_sensitivity(data, lock):
    result = []
    specs = (("strict-anytime", 0.), ("fixed-3-rounds", 0.), ("tolerance-.005", .005), ("tolerance-.01", .01))
    for lam, (kind, epsilon) in product(paper.S4_LAMBDAS, specs):
        previous = None
        for i in range(1, 4):
            case = f"S4-R{i}"
            roster = paper.CASES[case]
            point = next(p for p in lock["cases"][case]["points"] if p["price"]["lam"] == lam)
            price = paper.Price(**point["price"])
            policy = point["graft_candidate"]
            args = point["policies"][policy]
            cohort = paper.subset(data, [j for j, row in enumerate(data.rows) if row["s4_round"] == i])

            def realized(strategy):
                if strategy is None:
                    routes, space = [paper.KEEP] * len(cohort.rows), (paper.KEEP,)
                else:
                    names, name, config = strategy
                    routes = paper.decisions(cohort, names, price, name, config["theta"], config["window"])
                    space = paper.by_policy_space(names, name)
                return paper.realizations(cohort, routes, price), space

            chosen = (roster, policy, args)
            base, base_space = realized(previous)
            candidate, space = realized(chosen)
            delta = .05 / 3 if kind == "fixed-3-rounds" else .05 / (i * (i + 1))
            span = 1 + price.lam * paper.max_pair_gap(price, space, base_space)
            normalized = normalized_delta(candidate, base, span, epsilon)
            gate = betting_sequential_certify(normalized, delta=delta)
            gain = float(np.nanmean(utility(candidate) - utility(base)))
            positive_in_strict_null = gate["passed"] and gain <= 0
            result.append(dict(regime=kind, epsilon=epsilon, **{"lambda": lam}, round=i, n=len(cohort.rows),
                               delta=delta, utility_gain=gain, passes=gate["passed"],
                               strict_nonbeneficial_promoted=positive_in_strict_null,
                               strict_nonbeneficial_blocked=(not gate["passed"]) if gain <= 0. else None,
                               stop=gate["stop_n"], final_lower_utility=gate["final_lb"]*(span+epsilon)-epsilon))
            if gate["passed"]:
                previous = chosen
    return result


def tables(data, records, sym, fits, cells, pre, lock, degrade, original_frontiers):
    n = len(data.rows)
    boots = draws(n, POINT_REPS, SEED)
    empirical = lock["empirical_verify"]["empirical_c"]
    result = {"table5": [], "table5-paired-bootstrap": [], "table8-depth": [], "table3-trap": [],
              "table10-fee": [], "table10-frontiers": [], "table11-fixed-theta": [],
              "table11-bootstrap": [], "frontier-truncation": []}
    family_grids = {}
    for name, cfg in cells.items():
        case, family, lam, _, *trap = name.split("/")
        price = paper.Price(**cfg["price"])
        scores = evaluate_cell(data, records, sym, fits, cfg, pre)
        if case == "S1":
            family_grids.setdefault((family, price.verify), []).append((price.lam, scores))
        for arm, values in scores.items():
            row = {"case": case, "pricing": family, "lambda": float(lam), "verify_fee": price.verify,
                   "arm": arm, "trap_tariff": trap[0] if trap else None}
            line = summarize(data.rows, values, scores[paper.BASE], price, "overall")
            if case != "S1":
                result["table3-trap"].append({**row, **line})
            elif price.verify == empirical:
                result["table5"].append({**row, **line})
                for domain in ("K=1", "K>=2"):
                    result["table8-depth"].append({**row, "depth": domain,
                        **summarize(data.rows, values, scores[paper.BASE], price, domain)})
                if arm in CASCADE or arm in PRE:
                    for ref in REFERENCES:
                        comparison = statistics(utility(values), utility(scores[ref]), boots)
                        result["table5-paired-bootstrap"].append({**row, "reference": ref, **comparison})
            elif price.lam == .01:
                result["table10-fee"].append({**row, **line})
    for (family, fee), settings in family_grids.items():
        scores = [points for _, points in sorted(settings)]
        original_price = cost_grid(lock, family, .01, fee)
        for name in paper.STRONG:
            fixed_routing = {f"Last-{name}": [paper.last_action(r, name) for r in data.rows],
                             f"Single-{name}": [("single", name, 0)] * len(data.rows)}
            for arm, routes in fixed_routing.items():
                observed = paper.realizations(data, routes, original_price)
                for cell in scores:
                    cell[arm] = observed
        signed_ceiling = original_frontiers[f"{family}/empirical_rtt"]["overall"]["ceiling"]
        for profile, ceiling in (("main", signed_ceiling), ("truncated", 10.71)):
            if profile == "truncated" and (family != "heterogeneous" or fee != empirical):
                continue
            report = bootstrap_frontiers(data.rows, scores, {**CASCADE, **dict.fromkeys(PRE)}, boots[:FRONTIER_REPS],
                                         ceiling)
            key = "table10-frontiers" if profile == "main" else "frontier-truncation"
            result[key].extend({"pricing": family, "verify_fee": fee, **row} for row in report)
    for lam, theta in product((.002, .01), FIXED_THETA):
        price = cost_grid(lock, "heterogeneous", lam, empirical)
        outcomes = {}
        for detector in DETECTORS:
            routes = cascade_routes(data, sym, fits, paper.STRONG, price, detector, theta, forced=True)
            outcomes[detector] = paper.realizations(data, routes, price)
        for detector, scores in outcomes.items():
            result["table11-fixed-theta"].append({"lambda": lam, "theta": theta, "arm": detector,
                                                   **paper.summary(scores, price)})
        for arm, ref in product((v3.FUSION1, v3.FUSION), (SELF, v3.TIER)):
            result["table11-bootstrap"].append({"lambda": lam, "theta": theta, "arm": arm, "reference": ref,
                 **statistics(utility(outcomes[arm]), utility(outcomes[ref]), boots)})
    result["exp2b-permutations"] = permutation_tables(data, degrade)
    result["exp3-certification-sensitivity"] = sequential_sensitivity(data, lock)
    return result


def run(args):
    env = v3.require_isolated_cpu()
    root = args.prospective
    _, manifest = read_manifest(root / "panel")
    lockfile = root / "eval-lock/policy-lock.json"
    lock = verify_lock(lockfile, args.lock_sha, manifest)
    if paper.source_fingerprint() != lock["code_sha256"]:
        raise ValueError("Original analysis source differs from the signed baseline")

    def open_split(name):
        rows, tier, peers, digests, _ = paper.read_inputs(root / "panel", root / "base-run",
            root / "commercial-run-v2", name, manifest, lock_path=lockfile, lock_sha=args.lock_sha)
        if name != BLIND and digests != lock["source_sha256"][name]:
            raise ValueError("Training or validation receipt differs from the existing lock")
        return rows, tier, peers, digests

    train, val = [open_split(split)[:3] for split in paper.ADAPT]
    vectors, _ = paper.encode_rows([*train[0], *val[0]])
    fits, cells, pre, degradation = train_lock(train, val, vectors, lock)
    for key, point in degradation.items():
        expert = key.split("/")[0]
        point["match_train_labels"] = (lock["train_vectors"], paper.expert_labels(train[0], (expert,)))
    args.out.mkdir(parents=True)
    # No blind rows are loaded until all model selection is committed.
    paper.write(args.out / "audit-validation-lock.json", paper.pure({"symmetric": fits, "cells": cells,
        "pca": {"mean": pre.embed_mean, "components": pre.components},
        "plan_scaler": {"mean": pre.feature_mean, "scale": pre.feature_scale},
        "degradation": degradation, "source": args.lock_sha}))
    print("All new choices locked on train/val", flush=True)
    test, tier, peers, test_digest = open_split(BLIND)
    test_vectors, _ = paper.encode_rows(test)
    record = v3.records(test, test_vectors, {v3.cascade.TIERS[1]: tier}, peers)
    data = paper.PolicyData(test, tier, peers, test_vectors, lock["models"])
    sym = predict_symmetric(test, record, fits)
    archived = json.loads((root / "eval-blind/blind-results.json").read_bytes())
    if archived["policy_lock_sha256"] != args.lock_sha:
        raise ValueError("Archived blind comparators do not belong to the signed original lock")
    report = tables(data, record, sym, fits, cells, pre, lock, degradation, archived["exp1"]["frontiers"])
    report["isolation"], report["source_sha256"] = env, test_digest
    report["policy_lock_sha256"] = args.lock_sha
    for key, rows in report.items():
        if isinstance(rows, list):
            write_csv(args.out / (key + ".csv"), rows)
    paper.write(args.out / "offline-audit.json", paper.pure(report))


def write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    if not fields:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", type=Path, required=True)
    parser.add_argument("--lock-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
