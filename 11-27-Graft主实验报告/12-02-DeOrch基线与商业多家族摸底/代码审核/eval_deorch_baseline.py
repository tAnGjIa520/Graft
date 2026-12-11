"""DeOrch matcher and two-action contextual TS on the locked historical Graft panel."""

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import numpy as np


H_REL = (.02, .05, .10, .20)
DEFAULT_H_REL = .05
H_DEN, NU, EPSILON = .02, 1., .01
NOISE_VARIANCE = .01
FIXED = ("Base", "Last-GLM-low", "Single-GLM-low", "All-GLM")
GRAFT = ("Graft v3 (Cascade)", "Graft v3 (Hybrid)", "Graft v3 (Selective-Verify)")
REFERENCE = (*FIXED[:3], *GRAFT)
RUN_SHA = "c87f29cd11bed06d369d762d9903bbeae1f3a224e609bc2dc0ce728c46b38786"
AGGREGATE_SHA = "5761a688e0f2847737d181ceba90ed1183a010e03b9370b21fe543f3eac7b8d1"
PEER_INDEX_SHA = "a54085068ac23f474cd201218992a40342eb3e79dbe169976eb295ffbc8b95eb"


def unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Expected a finite nonzero embedding for every row")
    return vectors / norms


class Matcher:
    def __init__(self, probe_vectors, outcomes):
        self.probes = unit_rows(probe_vectors)
        self.outcomes = np.asarray(outcomes, dtype=np.float64)
        if self.outcomes.shape != (len(self.probes), 2) or not np.isin(self.outcomes, (0., 1.)).all():
            raise ValueError("Every probe must have two binary outcomes")
        cos = np.clip(self.probes @ self.probes.T, -1., 1.)
        self.density = np.exp((cos - 1.) / H_DEN).sum(axis=1)
        self.rho = (self.density / np.median(self.density) + EPSILON) ** -NU
        self.centroids = (self.outcomes * self.rho[:, None]).T @ self.probes / self.rho.sum()

    def project(self, query_vectors, h_rel=DEFAULT_H_REL):
        query = unit_rows(query_vectors)
        cos = np.clip(query @ self.probes.T, -1., 1.)
        log_alpha = (cos - 1.) / h_rel + np.log(self.rho)
        weights = np.exp(log_alpha - log_alpha.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        features = query[:, None, :] * self.centroids[None, :, :]
        return weights @ self.outcomes, features


class Posterior:
    """A shared Gaussian posterior over the coefficients for both actions."""
    def __init__(self, dimension):
        self.mean = np.zeros(dimension)
        self.covariance = np.eye(dimension)

    def corrections(self, features, rng):
        mean = features @ self.mean
        if rng is None:
            return mean
        projected = features @ self.covariance @ features.T
        eigenvalues, eigenvectors = np.linalg.eigh((projected + projected.T) * .5)
        if eigenvalues.min() < -1e-10:
            raise ArithmeticError("Projected Thompson covariance is not positive semidefinite")
        return mean + eigenvectors @ (np.sqrt(np.maximum(eigenvalues, 0.)) * rng.standard_normal(2))

    def update(self, x, residual):
        v = self.covariance @ x
        precision = NOISE_VARIANCE + x @ v
        error = residual - x @ self.mean
        self.mean += v * (error / precision)
        self.covariance -= np.outer(v, v) / precision


def static_actions(scores, eligible, effective_price):
    return np.where(eligible & (scores[:, 1] - scores[:, 0] > effective_price), 1, 0)


def route_stream(scores, features, eligible, effective_price, posterior, rng, reveal=None):
    """Select first, then reveal the selected reward. A frozen pass has no reveal callback."""
    actions = []
    for i, (score, phi, valid) in enumerate(zip(scores, features, eligible, strict=True)):
        sampled = score + posterior.corrections(phi, rng)
        arm = int(valid and sampled[1] - sampled[0] > effective_price)
        actions.append(arm)
        if reveal is not None:
            reward = reveal(i, arm)
            if reward not in (0, 1):
                raise ValueError("Missing chosen outcome")
            posterior.update(phi[arm], reward - score[arm])
    return np.array(actions, dtype=np.int8)


def chosen_reward(row, arm):
    """Use this getter only after the routing decision has been made."""
    cached = row["arms"]["last-API" if arm else "Base"]
    if cached["state"] == "cache_missing" or cached["correct"] not in (0, 1):
        raise ValueError("Frozen selected arm lacks a binary outcome")
    return int(cached["correct"])


def tune(validation, scores, allowed, effective_price, value):
    best_h, best_utility = DEFAULT_H_REL, -math.inf
    # Prefer the paper default on equal validation utility.
    order = (DEFAULT_H_REL, *(h for h in H_REL if h != DEFAULT_H_REL))
    for h in order:
        actions = static_actions(scores[h], allowed, effective_price)
        utility = math.fsum(value(row, int(arm)) for row, arm in zip(validation, actions, strict=True))
        if utility > best_utility:
            best_h, best_utility = h, utility
    return best_h


def sha_file(path):
    with path.open("rb") as file:
        sha = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def online_actions(seed, mode, repeats, price, validation, test, val_pack, test_pack):
    for draw in range(repeats):
        suffix = f" [draw {draw + 1}]" if repeats > 1 else ""
        tag = "Mean" if mode == "mean" else "TS"
        base_seed = np.random.SeedSequence([seed, draw, 4032])
        rng = None if mode == "mean" else np.random.default_rng(base_seed)
        posterior = Posterior(test_pack[1].shape[-1])
        yield f"DeOrch-Online-{tag}{suffix}", route_stream(
            *test_pack, price, posterior, rng, lambda i, arm: chosen_reward(test[i], arm))
        rng = None if mode == "mean" else np.random.default_rng(base_seed)
        posterior = Posterior(test_pack[1].shape[-1])
        route_stream(*val_pack, price, posterior, rng, lambda i, arm: chosen_reward(validation[i], arm))
        yield f"DeOrch-Online-{tag} (Validation-Adapted/Frozen){suffix}", route_stream(
            *test_pack, price, posterior, rng)


def price_label(name):
    head, sep, draw = name.partition(" [draw ")
    return head + " (Cost-Aware)" + sep + draw


def validate_grid(v3, point_list):
    by_label = defaultdict(set)
    costs = {}
    for point in point_list:
        if point["scheme"] != "lagrangian":
            continue
        label = point["cost_label"]
        axis = (point["kappa"], point["lambda"])
        if axis in by_label[label] or costs.setdefault(label, point["c_verify"]) != point["c_verify"]:
            raise ValueError("Duplicate or inconsistent historical price grid")
        by_label[label].add(axis)
    target = {(kappa, lam) for kappa in v3.KAPPAS for lam in v3.LAMBDAS}
    if not {str(c) for c in v3.VERIFY_COSTS}.issubset(by_label) or any(
            axes != target for axes in by_label.values()):
        raise ValueError("Incomplete historical price grid")


def outcome(v3, row, arm, utility):
    if arm == 0:
        result = v3.keep(row, utility)
        expected_cost = len(row["arms"]["Base"]["calls"])
    else:
        if not v3.eligible(row):
            raise ValueError("Last-GLM called on invalid plan")
        result = v3.observed(row, "last-API", utility, action="BYPASS")
        expected_cost = len(row["arms"]["Base"]["calls"]) - 1 + utility.kappa
    if result is None or result[1] != expected_cost or result[2] != 0:
        raise ValueError("Frozen Base/Last shape is inconsistent with the two-arm cost contract")
    return result


def aligned_graft(v3, point, test, fit, prediction, utility):
    replays = {name: [v3.fixed_row(row, utility, name) for row in test] for name in FIXED}
    for name in GRAFT:
        lock = point["validation_locks"][name]
        cfg = (math.inf if lock["theta"] is None else lock["theta"], lock["window"])
        replays[name] = [v3.policy(row, cfg, utility, name, fit, prediction) for row in test]
    return replays


def evaluate_seed(v3, seed, part, frozen, features, vectors, telemetry, mode, repeats):
    train, val, test = part.train, part.val, part.test
    if [len(train), len(val), len(test)] != [400, 200, 385] or frozen["seed"] != seed:
        raise ValueError("Historical seed and split sizes do not match")
    fingerprints = {name: v3.digest(v3.canonical([r["id"] for r in rows])) for name, rows in vars(part).items()}
    if fingerprints != frozen["partition_ids_sha"]:
        raise ValueError("Historical split or row order does not match")
    validate_grid(v3, frozen["points"])

    def embed(rows):
        return np.stack([vectors[row["id"]] for row in rows])

    def mask(rows):
        return np.array([v3.eligible(row) for row in rows], dtype=bool)

    train_valid, val_valid, test_valid = map(mask, (train, val, test))
    probes = [(chosen_reward(r, 0), chosen_reward(r, int(valid)))
              for r, valid in zip(train, train_valid, strict=True)]
    matcher = Matcher(embed(train), probes)
    val_data = {h: matcher.project(embed(val), h) for h in H_REL}
    val_scores = {h: data[0] for h, data in val_data.items()}
    test_data = {h: matcher.project(embed(test), h) for h in H_REL}
    val_pack = (*val_data[DEFAULT_H_REL], val_valid)
    test_pack = (*test_data[DEFAULT_H_REL], test_valid)
    fit = v3.train_models(train, features, vectors, telemetry)
    prediction = v3.frozen_prediction(test, features, vectors, telemetry, fit)
    any_price = {}

    def online(price):
        if price not in any_price:
            any_price[price] = dict(online_actions(seed, mode, repeats, price, val, test, val_pack, test_pack))
        return any_price[price]

    tuned_quality = tune(val, val_scores, val_valid, 0., chosen_reward)
    points = []
    for point in frozen["points"]:
        if point["scheme"] != "lagrangian":
            continue
        utility = v3.Utility(point["kappa"], point["c_verify"], lam=point["lambda"])
        price = float(Decimal(str(utility.lam)) * (utility.kappa - 1))
        # Base's row-dependent cost cancels when comparing the two actions or bandwidths.
        tuned_cost = tune(val, val_scores, val_valid, price, lambda row, arm: chosen_reward(row, arm) - price * arm)
        routes = {
            "DeOrch-Matcher (Static)": static_actions(test_pack[0], test_valid, 0.),
            "DeOrch-Matcher (Tuned)": static_actions(test_data[tuned_quality][0], test_valid, 0.),
            "DeOrch-Matcher (Cost-Aware)": static_actions(test_pack[0], test_valid, price),
            "DeOrch-Matcher (Cost-Aware Tuned)": static_actions(test_data[tuned_cost][0], test_valid, price),
            **online(0.), **{price_label(name): actions for name, actions in online(price).items()},
        }
        values = aligned_graft(v3, point, test, fit, prediction, utility)
        values.update({name: [outcome(v3, row, arm, utility) for row, arm in zip(test, actions, strict=True)]
                       for name, actions in routes.items()})
        scopes = {"overall": list(range(len(test))),
                  **{d: [i for i, row in enumerate(test) if row["domain"] == d] for d in v3.DOMAINS},
                  "Single-GLM-matched": [i for i, r in enumerate(values["Single-GLM-low"]) if r is not None]}
        results = {scope: {name: v3.summarize(v3.pick(rows, indices), utility) for name, rows in values.items()}
                   for scope, indices in scopes.items()}
        for scope, scores in results.items():
            for ref in (*FIXED, *GRAFT):
                if scores[ref] != point["results"][scope][ref]:
                    raise ValueError(f"Historical replay mismatch for seed {seed}, {v3.point_id(point)}, {scope}, {ref}")
        for name in GRAFT:
            for ref in FIXED[:3]:
                if v3.paired_stats(values[name], values[ref], utility) != point["paired"][name][ref]:
                    raise ValueError(f"Historical Graft pair mismatch for seed {seed}, {v3.point_id(point)}, {name}, {ref}")
        pairs = {name: {ref: v3.paired_stats(values[name], values[ref], utility) for ref in REFERENCE}
                 for name in routes}
        matched = {name: {ref: v3.paired_stats(v3.pick(values[name], scopes["Single-GLM-matched"]),
                                               v3.pick(values[ref], scopes["Single-GLM-matched"]), utility)
                          for ref in REFERENCE} for name in routes}
        points.append({**{k: point[k] for k in ("scheme", "kappa", "lambda", "cost_label", "c_verify")},
                       "validation_h_rel": {"quality": tuned_quality, "cost_aware": tuned_cost},
                       "results": results, "paired": pairs, "paired_single_matched": matched,
                       "ordered_action_sha256": {name: hashlib.sha256(actions.astype(np.uint8).tobytes()).hexdigest()
                                                 for name, actions in routes.items()},
                       "graft_replay_verified": True})
    return {"seed": seed, "partition_ids_sha": fingerprints,
            "forced_base": dict(zip(("train", "val", "test"),
                                    (int((~m).sum()) for m in (train_valid, val_valid, test_valid)), strict=True)),
            "points": points, "frontiers": v3.frontiers(points)}


def aggregate(v3, runs):
    groups = defaultdict(list)
    frontier_groups = defaultdict(list)
    for run in runs:
        for point in run["points"]:
            groups[v3.point_id(point)].append(point)
        for price, scopes in run["frontiers"].items():
            for scope, report in scopes.items():
                for arm, metrics in report.items():
                    frontier_groups[price, scope, arm].append(metrics)
    out = {}
    for key, points in groups.items():
        scores, certificates = {}, {}
        for scope, arms in points[0]["results"].items():
            scores[scope] = {arm: {metric: v3.moments([p["results"][scope][arm].get(metric) for p in points])
                                    for metric in ("n", "accuracy", "cost", "utility")}
                             for arm in arms}
        for scope in ("paired", "paired_single_matched"):
            certificates[scope] = {}
            for arm, refs in points[0][scope].items():
                certificates[scope][arm] = {}
                for ref in refs:
                    measures = [p[scope][arm][ref] for p in points]
                    certificates[scope][arm][ref] = {
                        "seeds_passed": sum(s["passed"] for s in measures),
                        **{m: v3.moments([s.get(m) for s in measures])
                           for m in ("n", "mean_delta", "accuracy_delta", "cost_saved", "final_lb")},
                    }
        # Average stochastic repeats within each seed first; certificates stay at individual draws.
        repeat_means = {}
        for scope in scores:
            arm_groups = defaultdict(list)
            for arm in scores[scope]:
                if " [draw " in arm:
                    arm_groups[arm.split(" [draw ", 1)[0]].append(arm)
            repeat_means[scope] = {
                arm: {m: v3.moments([math.fsum(p["results"][scope][a][m] for a in draws) / len(draws)
                                     for p in points if p["results"][scope][draws[0]].get(m) is not None])
                      for m in ("accuracy", "cost", "utility")}
                for arm, draws in arm_groups.items()
            }
        out[key] = {"results": scores, "ts_repeat_means": repeat_means, **certificates}
    frontiers = {}
    for (price, scope, arm), values in frontier_groups.items():
        frontiers.setdefault(price, {}).setdefault(scope, {})[arm] = {
            name: v3.moments([v.get(name) for v in values]) for name in values[0]
            if isinstance(values[0][name], (float, int)) or values[0][name] is None
        }
    return {"points": out, "frontiers": frontiers}


def run(args):
    import eval_graft_v3_iid as v3

    isolation = v3.require_isolated_cpu()
    if sha_file(args.graft_eval / "run.json") != RUN_SHA or sha_file(args.graft_eval / "aggregate.json") != AGGREGATE_SHA:
        raise ValueError("Historical Graft v3 result signature mismatch")
    record = json.loads((args.graft_eval / "run.json").read_bytes())
    if (tuple(record["seeds"]) != tuple(v3.SEEDS) or record["input_rows"] != 985
            or sha_file(args.peer_cache) != record["peer_cache_sha256"]
            or sha_file(args.peer_cache.parent / "peer-verify-index.json") != PEER_INDEX_SHA):
        raise ValueError("Expected the frozen historical inputs and matched peer cache")
    out = args.out.resolve()
    for root in (args.source.resolve(), args.peer_cache.resolve().parent, args.graft_eval.resolve()):
        if out == root or root in out.parents:
            raise ValueError("Use an independent output directory")
    out.mkdir(parents=True, exist_ok=False)
    rows, telemetry = v3.load_panel(args.source)
    if len(rows) != 985:
        raise ValueError("Expected the historical 985-row panel")
    verification = v3.read_verification(rows, args.peer_cache)
    encoder = v3.FrozenEncoder(v3.MODEL)
    if encoder.fingerprint != v3.ENCODER_HASH:
        raise ValueError("Frozen encoder revision changed")
    vectors = dict(zip((row["id"] for row in rows), v3.hybrid.embed(rows, encoder), strict=True))
    features = v3.records(rows, vectors, telemetry, verification)
    runs = []
    for seed in v3.SEEDS:
        frozen = json.loads((args.graft_eval / f"seed-{seed}.json").read_bytes())
        result = evaluate_seed(v3, seed, v3.stratify(rows, seed), frozen, features, vectors, telemetry,
                               args.ts_mode, args.ts_repeats)
        v3.write(out / f"seed-{seed}.json", result)
        runs.append(result)
        print(f"Seed {seed} complete", flush=True)
    v3.write(out / "aggregate.json", aggregate(v3, runs))
    v3.write(out / "run.json", {
        "seeds": list(v3.SEEDS), "paid_api_requests": 0, "isolation": isolation, "ts_mode": args.ts_mode,
        "ts_repeats": args.ts_repeats, "graft_run_sha256": RUN_SHA, "graft_aggregate_sha256": AGGREGATE_SHA,
        "peer_cache_sha256": record["peer_cache_sha256"], "embedding_fingerprint": v3.ENCODER_HASH,
        "matcher": {"h_rel": DEFAULT_H_REL, "h_rel_grid": list(H_REL), "h_den": H_DEN, "nu": NU, "epsilon": EPSILON},
        "posterior_noise_variance": NOISE_VARIANCE, "forced_base_labels": "observed Base for both probes",
        "prequential_pairs": "descriptive on the adaptive path; compare frozen policies separately",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "peer-cache", "graft-eval", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ts-mode", choices=("ts", "mean"), default="ts")
    parser.add_argument("--ts-repeats", type=int, choices=(1, 5), default=1)
    args = parser.parse_args()
    if args.ts_mode == "mean" and args.ts_repeats != 1:
        parser.error("Posterior mean is deterministic and uses one run.")
    run(args)


if __name__ == "__main__":
    main()
