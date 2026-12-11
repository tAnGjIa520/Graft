"""Train/validation lock and isolated evaluation for the draft Track 3 policy."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from audit_icml_r3_offline import logistic, paper, v3
from phase_gate import read_selection, require_approval, sha, signed


LAMBDAS = (0., .002, .005, .01, .015, .02, .03)
THRESHOLDS = (0., .01, .02, .04, .06, .10)
VERIFIERS = ("tier", "self", "same_family", "cross_family")


def predict(head, x):
    if "constant" in head:
        return np.full(len(x), head["constant"])
    return expit(x @ head["coef"] + head["intercept"])


def logit(p):
    p = np.clip(p, 1.e-5, 1 - 1.e-5)
    return np.log(p / (1. - p))


def family_signal(row, kind):
    group = row["groups"][kind]
    roles = [group] if kind == "self" else group[:1]
    if not roles:
        return (0., 0., 0., 0.)
    observations = [row["one_token"][i] for i in roles]
    gap = np.mean([(d["yes"] if d["yes"] is not None else -30.)
                   - (d["no"] if d["no"] is not None else -30.) for d in observations])
    return (float(np.clip(gap, -30, 30)), 1., float(any(d["yes"] is not None for d in observations)),
            float(any(d["no"] is not None for d in observations)))


def read_receipts(panel_rows, spec, panel_hash, split):
    observed = {name: signed(item["path"], item["sha256"]) for name, item in spec.items()}
    for archive in observed.values():
        if (archive["panel_sha256"], archive["split"]) != (panel_hash, split):
            raise ValueError("Collection receipt is for another split")
        if [r["id"] for r in archive["rows"]] != [r["id"] for r in panel_rows]:
            raise ValueError("Collection receipt reorders the signed questions")
    return {name: value["rows"] for name, value in observed.items()}


def arrays(tasks, receipts, models):
    embeddings, _ = paper.encode_rows(tasks)
    query = np.array([embeddings[row["id"]] for row in tasks])
    base = receipts["base"]
    shape = np.array([[r["k"], np.log1p(len(t["question"])),
                       *(int(r["terminal_worker"] == role) for role in range(3))]
                      for t, r in zip(tasks, base, strict=True)])
    obs = []
    for r in base:
        call = r["calls"][-1]
        tier = call.get("tier2")
        if tier is None:
            raise ValueError("Formal Base collector did not record output-token logprobs")
        obs.append([np.log1p(call["completion_tokens"]), int(call["finish"] == "length"),
                    int(tier["available"]), tier["mean_logprob"], tier["min_logprob"], tier["low_prob_frac"]])
    tiered = {"tier": np.asarray(obs)}
    for label in VERIFIERS[1:]:
        other = np.array([family_signal(row, label) for row in receipts["verification"]])
        tiered[label] = np.column_stack((obs, other))
    rewards = np.array([[row["correct"], *(receipts[name][i]["last"]["correct"] for name in models)]
                        for i, row in enumerate(base)], dtype=float)
    if not np.isfinite(rewards).all():
        raise ValueError("Formal replay rejected a missing grade")
    local = np.array([[r["calls"][-1]["completion_tokens"],
                       sum(call["completion_tokens"] for call in r["calls"][:-1])] for r in base])
    expert = np.array([[receipts[name][i]["last"]["completion_tokens"] for name in models] for i in range(len(base))])
    return dict(query=query, shape=shape, tier=tiered, reward=rewards, local=local, expert=expert)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-15)


def model_design(train):
    v = train["query"]
    offset = v.mean(axis=0)
    _, _, basis = np.linalg.svd(v - offset, full_matrices=False)
    centers = v3.fit_clusters([{"embedding": row} for row in v])
    return {"offset": offset, "pca": basis[:3], "centers": centers}


def inputs(data, space):
    query = data["query"]
    z = (query - space["offset"]) @ np.asarray(space["pca"]).T
    pre = np.column_stack((data["shape"], query))
    sim = normalize(query) @ np.asarray(space["centers"]).T
    affinity = np.exp((sim - sim.max(axis=1, keepdims=True)) / .15)
    affinity /= affinity.sum(axis=1, keepdims=True)
    return pre, z, affinity


def head_features(shape, affinity, p0, pm, observed):
    return np.column_stack((logit(pm), logit(p0), logit(observed), logit(observed) - logit(p0), shape, affinity))


def length_matrix(shape, projected, p0):
    return np.column_stack((shape, projected, p0))


def ridge_tokens(x, tokens):
    y = np.log1p(tokens)
    center = x.mean(axis=0)
    centered = x - center
    coef = np.linalg.solve(centered.T @ centered + np.eye(centered.shape[1]), centered.T @ (y - y.mean()))
    intercept = float(y.mean() - center @ coef)
    smearing = float(np.exp(y - x @ coef - intercept).mean())
    return dict(coef=coef, intercept=intercept, smearing=smearing)


def quality_heads(train, space):
    x, z, affinity = inputs(train, space)
    y = train["reward"]
    fold = v3.hybrid.split_folds(y[:, 0])
    pre_oof = np.zeros_like(y)
    detector_oof = {key: np.zeros(len(x)) for key in VERIFIERS}
    for index in np.unique(fold):
        fit, hold = (fold != index), (fold == index)
        for i in range(y.shape[1]):
            pre_oof[hold, i] = predict(logistic(x[fit], y[fit, i], .1), x[hold])
        for name, p in detector_oof.items():
            zt = train["tier"][name]
            p[hold] = predict(logistic(zt[fit], y[fit, 0], .1), zt[hold])
    pre = [logistic(x, y[:, i], .1) for i in range(y.shape[1])]
    policies = {}
    for name, baseline in detector_oof.items():
        matrices = [head_features(train["shape"], affinity, pre_oof[:, 0], candidate, baseline)
                    for candidate in pre_oof.T[1:]]
        heads = [logistic(matrix, y[:, i + 1], .1) for i, matrix in enumerate(matrices)]
        gaps = np.stack([predict(model, matrix) - baseline for model, matrix in zip(heads, matrices)], axis=1)
        policies[name] = {"detector": logistic(train["tier"][name], y[:, 0], .1), "heads": heads,
                          "training_gap_projection": gaps}
    lengths = [ridge_tokens(length_matrix(train["shape"], z, pre_oof[:, 0]), row)
               for row in np.column_stack((train["local"][:, 0], train["expert"])).T]
    return {"pre": pre, "detectors": policies, "lengths": lengths, "pre_oof": pre_oof[:, 0]}


def evaluate_strategy(data, fit, space, lam, theta, mode, per_token, check_fee):
    x, z, affinity = inputs(data, space)
    pre = np.array([predict(head, x) for head in fit["pre"]]).T
    p0, new = pre[:, 0], pre[:, 1:]
    design = length_matrix(data["shape"], z, p0)
    length = np.array([np.maximum(1., np.exp(np.clip(design @ m["coef"] + m["intercept"], 0., 9.))
                                   * m["smearing"] - 1.) for m in fit["lengths"]]).T
    predicted = length * per_token
    bypass_gains = new - p0[:, None] - lam * (predicted[:, 1:] - predicted[:, :1]) - theta
    base = data["reward"][:, 0]
    local = data["local"]
    ran = np.zeros(len(base), dtype=int)
    costs = local.sum(axis=1) * per_token[0]
    checks = (mode != "tier" and mode != "bypass")
    if mode == "base":
        return base, costs
    if mode.startswith("fixed-"):
        expert = int(mode.split("-")[1])
        return data["reward"][:, expert + 1], local[:, 1] * per_token[0] + data["expert"][:, expert] * per_token[expert+1]
    if mode == "bypass":
        scheduled = np.max(bypass_gains, axis=1) > 0
    else:
        head = fit["detectors"][mode]
        lookup = np.asarray(head["training_gap_projection"])
        neighbors = np.argsort(np.abs(np.asarray(fit["pre_oof"]) - p0[:, None]), axis=1, kind="stable")[:, :48]
        could_gain = np.maximum(0., np.max(lookup[neighbors] - lam * predicted[:, None, 1:] - theta, axis=2))
        value = could_gain.mean(axis=1) - lam * check_fee * checks
        scheduled = np.max(bypass_gains, axis=1) > np.maximum(0., value)
        continue_ = ~scheduled & (value > 0.)
        visible = predict(head["detector"], data["tier"][mode])
        after = np.column_stack([predict(m, head_features(data["shape"], affinity, p0, new[:, i], visible))
                                 for i, m in enumerate(head["heads"])])
        gains = after - visible[:, None] - lam * predicted[:, 1:] - theta
        options = np.argmax(gains, axis=1)
        use = continue_ & (np.max(gains, axis=1) > 0)
        if checks:
            # No same-family worker exists for Gemma authors.
            available = data["tier"][mode][:, -3] == 1
            continue_ &= available
            use &= available
            costs += check_fee * continue_
        costs[use] += data["expert"][use, options[use]] * per_token[1 + options[use]]
        ran[use] = 1 + options[use]
    pick = np.argmax(bypass_gains, axis=1)
    costs[scheduled] = (local[scheduled, 1] * per_token[0] +
                        data["expert"][scheduled, pick[scheduled]] * per_token[1 + pick[scheduled]])
    ran[scheduled] = 1 + pick[scheduled]
    reward = data["reward"][np.arange(len(base)), ran]
    return reward, costs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("lock", "evaluate"))
    for name in ("panel", "config", "approval", "out", "policy"):
        cli.add_argument(f"--{name}", type=Path, required=name != "policy")
    cli.add_argument("--approval-sha256", required=True)
    cli.add_argument("--policy-sha256")
    args = cli.parse_args()
    v3.require_isolated_cpu()
    manifest = args.panel / "manifest.json"
    phase = "track3-lock" if args.phase == "lock" else "track3-release-blind"
    checked = {"evaluator": Path(__file__), "panel": manifest, "config": args.config}
    if args.phase == "evaluate":
        if not args.policy:
            cli.error("--policy is required")
        checked["policy"] = args.policy
    require_approval(args.approval, args.approval_sha256, phase, checked)
    config = json.loads(args.config.read_bytes())
    models = config["models"]
    rates = np.asarray(config["token_prices"])
    fee = float(config["verification_fee"])
    if len(models) != 3 or len(set(models)) != 3 or rates.shape != (4,) or np.any(rates <= 0.) or fee < 0.:
        raise ValueError("Expected a three-specialist roster and fixed positive local tariffs")
    panel_hash = sha(manifest.read_bytes())

    def cohort(split):
        rows = read_selection(args.panel, split, policy=args.policy, policy_sha=args.policy_sha256,
                              approval=args.approval, approval_sha=args.approval_sha256)
        receipts = read_receipts(rows, config["receipts"][split], panel_hash, split)
        return arrays(rows, receipts, models)

    if args.phase == "lock":
        train, val = cohort("train"), cohort("val")
        space = model_design(train)
        fit = quality_heads(train, space)
        elected = {}
        menu = [("base", 0.), *((f"fixed-{i}", 0.) for i in range(len(models))),
                *product(("bypass", *VERIFIERS), THRESHOLDS)]
        for lam in LAMBDAS:
            def key(cfg):
                reward, cost = evaluate_strategy(val, fit, space, lam, cfg[1], cfg[0], rates, fee)
                return float(np.mean(reward - lam * cost))
            elected[f"{lam:g}"] = max(menu, key=key)
        result = {"panel_sha256": panel_hash, "models": models, "token_prices": rates,
                  "verification_fee": fee, "space": space, "fit": fit, "selected": elected}
    else:
        locked = signed(args.policy, args.policy_sha256)
        if (locked["models"], locked["token_prices"], locked["verification_fee"]) != (models, rates.tolist(), fee):
            raise ValueError("Model roster or pricing differs from the lock")
        blind = cohort("blind")
        result = {"panel_sha256": panel_hash, "policy_sha256": args.policy_sha256, "works": {}}
        for text, (mode, theta) in locked["selected"].items():
            lam = float(text)
            reward, cost = evaluate_strategy(blind, locked["fit"], locked["space"], lam, theta, mode, rates, fee)
            result["works"][text] = {"policy": mode, "theta": theta, "n": len(cost),
                    "accuracy": float(reward.mean()), "cost": float(cost.mean()),
                    "utility": float(np.mean(reward - lam * cost))}
    with args.out.open("x") as stream:
        json.dump(paper.pure(result), stream, ensure_ascii=False, indent=2)
    print(sha(args.out.read_bytes()))


if __name__ == "__main__":
    main()
