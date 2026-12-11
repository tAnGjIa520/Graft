"""Offline hybrid routing. Execution-time probabilities never select the pre-action."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.special import expit, logit

from cache_replay import canonical, digest
import cascade as v2
from fugu_ultra_repro.graft.certify import betting_sequential_certify

POINTS = tuple(product((0., .05, .15, .30, .50), (5, 10, 20)))
GRID = (0., .005, .01, .02, .04, .06, .10, 1e6)
FALLBACK = GRID[-1]
ARMS = ("v2.0", "v2.1a", "v2.1b", "v2.1c")
FIXED = ("Base", "Single-API", "last-API", "all-API", "Domain-Bandit")
BASE_CV = (.001, .01, .1, 1.)
BRANCH_CV = (.01, .05, .1, .5, 1., 5., 10.)
PRE_PCA_FIELDS = tuple(f"pca_{i}" for i in range(8))


def point(alpha, kappa):
    return f"a{alpha:g}-k{kappa}"


def embed(rows, encoder):
    texts = [row["question"] for row in rows]
    return np.vstack([encoder(texts[i:i + 32]) for i in range(0, len(texts), 32)])


def fit_pca(rows, vectors, *, split):
    if split != "graft_train" or len(rows) != 400 or len({r["id"] for r in rows}) != 400:
        raise ValueError("PCA requires the complete 400-question training split")
    if vectors.ndim != 2 or vectors.shape[0] != 400 or vectors.shape[1] < 8:
        raise ValueError("Unexpected training embedding shape")
    center = vectors.mean(axis=0)
    _, _, right = np.linalg.svd(vectors - center, full_matrices=False)
    basis = right[:8].copy()
    pivots = basis[np.arange(8), np.abs(basis).argmax(axis=1)]
    basis *= np.where(pivots < 0., -1., 1.)[:, None]
    return dict(center=center.tolist(), components=basis.tolist(),
                train_text_sha256=digest(canonical([[r["id"], r["question"]] for r in rows])),
                fitted_n=400)


def pre_features(row, projection):
    steps = row["arms"]["Base"]["route"]
    if not steps or len(steps) != len(row["probs"]):
        raise ValueError("Missing eligible plan or role log probabilities")
    return dict(zip(PRE_PCA_FIELDS, projection.tolist(), strict=True),
                multistep=int(len(steps) > 1), steps=len(steps),
                worker0=int(steps[-1] == 0), worker1=int(steps[-1] == 1),
                worker2=int(steps[-1] == 2), planner_role_logprob=row["probs"][-1],
                question_log_length=math.log1p(len(row["question"])))


def records(rows, embeddings, pca, old_features):
    projected = (embeddings - np.asarray(pca["center"])) @ np.asarray(pca["components"]).T
    pre, plain, with_verifier = {}, {}, {}
    for row, projection in zip(rows, projected, strict=True):
        if not v2.eligible(row):
            continue
        tid = row["id"]
        pre[tid] = pre_features(row, projection)
        plain[tid] = old_features[v2.TIERS[1]][tid]
        with_verifier[tid] = old_features[v2.TIERS[2]][tid]
    return dict(pre=pre, exec_plain=plain, exec_ver=with_verifier)


def split_folds(y, seed=19):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    for label in (0, 1):
        ix = rng.permutation(np.flatnonzero(y == label))
        folds[ix] = np.arange(len(ix)) % 5
    return folds


def prior(labels):
    return float((labels.sum() + 1) / (len(labels) + 2))


def fit_candidate(features, labels, penalty):
    if np.bincount(labels, minlength=2).min() < 2:
        return dict(prior=prior(labels))
    return dict(model=v2.fit_logistic(features, labels, penalty).json())


def probability(model, records):
    if "prior" in model:
        return np.full(len(records), model["prior"])
    return v2.Logistic.from_json(model["model"]).predict(records)


def fit_family(candidates, labels, penalties, folds, fold_features=None):
    """Score each candidate on the fixed outer folds and refit the selected form."""
    labels = np.asarray(labels, dtype=int)
    folds = np.asarray(folds)
    partitions = [(fold, np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
                  for fold in np.unique(folds)]
    constant = np.empty(len(labels))
    for _, fit, hold in partitions:
        constant[hold] = prior(labels[fit])
    baseline_brier = float(np.mean((constant - labels) ** 2))
    info = dict(n=len(labels), positives=int(labels.sum()), constant_oof_brier=baseline_brier)
    if np.bincount(labels, minlength=2).min() < 5:
        return dict(**info, prior=prior(labels), feature_set="smoothed_prior",
                    oof_brier=baseline_brier, oof_auroc=v2.metric(labels, constant)["auroc"]), constant

    search, best = {}, None
    for name, final_features in candidates.items():
        for penalty in penalties:
            oof = np.empty(len(labels))
            for fold, fit, hold in partitions:
                features = final_features if fold_features is None else fold_features[fold][name]
                model = fit_candidate([features[i] for i in fit], labels[fit], penalty)
                oof[hold] = probability(model, [features[i] for i in hold])
            brier = float(np.mean((oof - labels) ** 2))
            search[f"{name}:{penalty}"] = brier
            if best is None or brier < best[0]:
                best = brier, name, penalty, oof
    brier, name, penalty, oof = best
    model = fit_candidate(candidates[name], labels, penalty)
    return dict(**info, **model, feature_set=name, l2=penalty, cv_brier=search,
                oof_brier=brier, oof_auroc=v2.metric(labels, oof)["auroc"]), oof


def fit_cv(records, labels, penalties, folds=None, fold_features=None):
    labels = np.asarray(labels, dtype=int)
    folds = split_folds(labels) if folds is None else folds
    return fit_family({"features": records}, labels, penalties, folds, fold_features)


def logits(p):
    return logit(np.clip(p, 1e-6, 1. - 1e-6))


def stack_features(p_pre, p_exec):
    return [dict(logit_pre=float(a), logit_exec=float(b))
            for a, b in zip(logits(p_pre), logits(p_exec), strict=True)]


def rescue_features(pre, p_pre):
    """Domain-free compact and full variants share the same calibrated difficulty axis."""
    compact = ("multistep", "worker0", "worker1", "worker2")
    scores = logits(p_pre)
    return {
        "compact": [{**{key: row[key] for key in compact}, "logit_pre": float(p)}
                    for row, p in zip(pre, scores, strict=True)],
        "full": [{**row, "logit_pre": float(p)} for row, p in zip(pre, scores, strict=True)],
    }


def inner_predictions(features, labels, folds, outer_fold):
    """Build inputs for one outer fold without ever reading its outcome labels."""
    fit = np.flatnonzero(folds != outer_fold)
    hold = np.flatnonzero(folds == outer_fold)
    model, inner = fit_cv([features[i] for i in fit], labels[fit], BASE_CV, folds[fit])
    predictions = np.empty(len(labels))
    predictions[fit] = inner
    predictions[hold] = probability(model, [features[i] for i in hold])
    return predictions


def fit_models(rows, sets):
    rows = [r for r in rows if v2.eligible(r)]
    ids = [r["id"] for r in rows]
    y = np.array([r["arms"]["Base"]["correct"] for r in rows])
    y_new = np.array([r["arms"]["last-API"]["correct"] for r in rows])
    shared_folds = split_folds(y)
    models, oof = {}, {}
    inputs = {key: [sets[key][tid] for tid in ids] for key in ("pre", "exec_plain", "exec_ver")}
    nested = {}
    for key, features in inputs.items():
        models[key], oof[key] = fit_cv(features, y, BASE_CV, shared_folds)
        nested[key] = {fold: inner_predictions(features, y, shared_folds, fold) for fold in range(5)}

    for stack, execution in (("plain_stack", "exec_plain"), ("ver_stack", "exec_ver")):
        outer_features = {fold: {"features": stack_features(nested["pre"][fold], nested[execution][fold])}
                          for fold in range(5)}
        models[stack], oof[stack] = fit_cv(stack_features(oof["pre"], oof[execution]), y, BASE_CV,
                                          shared_folds, outer_features)

    for label, name in ((0, "rescue"), (1, "harm")):
        subset = np.flatnonzero(y == label)
        cohort = [inputs["pre"][i] for i in subset]
        folds = shared_folds[subset]
        outer_features = {fold: rescue_features(cohort, nested["pre"][fold][subset]) for fold in range(5)}
        models[name], scores = fit_family(rescue_features(cohort, oof["pre"][subset]),
                                          (y_new[subset] != label).astype(int),
                                          BRANCH_CV, folds, outer_features)
        oof[name] = np.full(len(y), np.nan)
        oof[name][subset] = scores

    can_verify = np.array([bool(sets["exec_ver"][tid]["verifier_available"]) for tid in ids])
    verified = can_verify & (oof["plain_stack"] >= .20) & (oof["plain_stack"] <= .80)
    dz_plain = logits(oof["plain_stack"]) - logits(oof["pre"])
    dz_ver = logits(oof["ver_stack"]) - logits(oof["pre"])
    tables = {str(label): dict(delta_plain=dz_plain[y == label].tolist(),
                               delta_ver=dz_ver[y == label].tolist(),
                               can_verify=can_verify[y == label].tolist()) for label in (0, 1)}
    train_oof = [dict(id=tid, local_correct=int(y[i]), fold=int(shared_folds[i]), p_pre=float(oof["pre"][i]),
                      p_exec_raw=float(oof["exec_plain"][i]), p_ver_raw=float(oof["exec_ver"][i]),
                      p_exec=float(oof["plain_stack"][i]), p_ver=float(oof["ver_stack"][i]),
                      p_exec_selective=float(oof["ver_stack"][i] if verified[i] else oof["plain_stack"][i]),
                      q_rescue=None if y[i] else float(oof["rescue"][i]),
                      q_harm=float(oof["harm"][i]) if y[i] else None, check=int(verified[i]))
                 for i, tid in enumerate(ids)]
    return models, tables, train_oof


@dataclass(frozen=True)
class PreDecision:
    p_local: float
    rescue: float
    harm: float
    steps: int


@dataclass(frozen=True)
class RuntimeDecision:
    p_local: float
    verified_probability: float
    can_verify: bool


def projections(rows, sets, models):
    ids = [r["id"] for r in rows if v2.eligible(r)]
    inputs = {k: [sets[k][tid] for tid in ids] for k in ("pre", "exec_plain", "exec_ver")}
    p_pre, p_plain, p_ver = [probability(models[k], inputs[k]) for k in ("pre", "exec_plain", "exec_ver")]
    plain = probability(models["plain_stack"], stack_features(p_pre, p_plain))
    verifier = probability(models["ver_stack"], stack_features(p_pre, p_ver))
    branches = rescue_features(inputs["pre"], p_pre)
    q_rescue, q_harm = [probability(models[k], branches.get(models[k]["feature_set"], inputs["pre"]))
                        for k in ("rescue", "harm")]
    precal, execal = {}, {}
    for i, row in enumerate(r for r in rows if v2.eligible(r)):
        tid = row["id"]
        precal[tid] = PreDecision(float(p_pre[i]), float(q_rescue[i]), float(q_harm[i]),
                                  len(row["arms"]["Base"]["route"]))
        execal[tid] = RuntimeDecision(float(plain[i]), float(verifier[i]),
                                      bool(sets["exec_ver"][tid]["verifier_available"]))
    return precal, execal


def cutoff(pre, check, alpha, kappa, theta):
    reward = 1. - alpha
    local_cost = pre.steps + check
    penalty = alpha * (v2.capped_cost(local_cost + kappa, kappa) - v2.capped_cost(local_cost, kappa))
    numerator = reward * pre.rescue - penalty - theta
    denominator = reward * (pre.rescue + pre.harm)
    if denominator == 0:
        return np.inf if numerator >= 0 else -np.inf
    return numerator / denominator


def restore_tables(tables):
    return {label: {k: np.asarray(value, dtype=bool if k == "can_verify" else float)
                    for k, value in group.items()} for label, group in tables.items()}


def simulated_actions(scenarios, pre, use_verifier, alpha, kappa, theta):
    z_pre = logits(pre.p_local)
    p_plain = expit(z_pre + scenarios["delta_plain"])
    check = np.zeros_like(p_plain, dtype=bool)
    p_final = p_plain
    if use_verifier:
        check = scenarios["can_verify"] & (.20 <= p_plain) & (p_plain <= .80)
        p_final = np.where(check, expit(z_pre + scenarios["delta_ver"]), p_plain)
    limit = np.where(check, cutoff(pre, 1, alpha, kappa, theta),
                     cutoff(pre, 0, alpha, kappa, theta))
    return check, p_final <= limit


def expected(pre, table, use_verifier, alpha, kappa, theta):
    p, rescue, harm, steps = pre.p_local, pre.rescue, pre.harm, pre.steps
    adjusted = (1 - p) * rescue + p * (1 - harm)
    keep = v2.utility(p, steps, alpha, kappa)
    bypass = v2.utility(adjusted, steps - 1 + kappa, alpha, kappa) - theta
    cascade = 0.
    for label in (0, 1):
        weight, effect = (p, -harm) if label else (1 - p, rescue)
        check, esc = simulated_actions(table[str(label)], pre, use_verifier, alpha, kappa, theta)
        realized_cost = steps + check.astype(int) + kappa * esc
        capped_cost = np.minimum(1., realized_cost / (5 * max(1, kappa)))
        per_scenario = (1 - alpha) * (label + esc * effect) - alpha * capped_cost - theta * esc
        cascade += weight * float(per_scenario.mean())
    return keep, bypass, cascade


def pre_action(pre, table, use_verifier, alpha, kappa, theta):
    if theta == FALLBACK:
        return "KEEP"
    keep, bypass, cascade = expected(pre, table, use_verifier, alpha, kappa, theta)
    if max(bypass, cascade) <= keep + 1e-12:
        return "KEEP"
    return "BYPASS" if bypass >= cascade else "CASCADE"


def runtime_action(pre, runtime, with_verifier, alpha, kappa, theta):
    check = with_verifier and runtime.can_verify and .20 <= runtime.p_local <= .80
    p = runtime.verified_probability if check else runtime.p_local
    return int(check), int(p <= cutoff(pre, check, alpha, kappa, theta))


def realized(row, action, check, escalation, kappa):
    base = row["arms"]["Base"]
    use_api = action == "BYPASS" or bool(escalation)
    source = row["arms"]["last-API"] if use_api else base
    if source["correct"] not in (0, 1):
        raise ValueError("Missing cached outcome")
    calls = v2.cost(base["calls"], kappa)
    cost = calls + int(check) + kappa * use_api - int(action == "BYPASS")
    if action == "BYPASS" and cost != v2.cost(row["arms"]["last-API"]["calls"], kappa):
        raise ValueError("Bypass cost disagrees with the cached Last-API route")
    return dict(correct=source["correct"], action=action, cost=cost,
                check=int(check), escalate=int(use_api), post_local_escalate=int(escalation))


def run_arm(row, arm, alpha, kappa, theta, pre, runtime, tables, legacy_probs, rates):
    if not v2.eligible(row) or theta == FALLBACK:
        return realized(row, "KEEP", 0, 0, kappa)
    tid = row["id"]
    before = pre[tid]
    if arm in ARMS[:2]:
        if arm == ARMS[0]:
            rescue, harm = rates["groups"].get(v2.odds_group(row), rates["global_rates"])
        else:
            rescue, harm = before.rescue, before.harm
        upgrade = v2.decision_gain(legacy_probs[tid], rescue, harm, before.steps, 0, alpha, kappa) >= theta
        return realized(row, "CASCADE", 0, int(upgrade), kappa)
    use_verifier = arm == ARMS[3]
    action = pre_action(before, tables, use_verifier, alpha, kappa, theta)
    if action != "CASCADE":
        return realized(row, action, 0, 0, kappa)
    check, upgrade = runtime_action(before, runtime[tid], use_verifier, alpha, kappa, theta)
    return realized(row, action, check, upgrade, kappa)


def named(rows, results, alpha, kappa):
    counts = {a: sum(r.get("action") == a for r in results) for a in ("KEEP", "BYPASS", "CASCADE")}
    valid = sum(v2.eligible(r) for r in rows)
    return {**v2.summarize(results, alpha, kappa), "pre_actions": counts,
            "pre_action_fraction": {k: n / len(rows) for k, n in counts.items()},
            "eligible": valid, "post_local_escalations": sum(r.get("post_local_escalate", 0) for r in results)}


def select(rows, policy, alpha, kappa, thresholds):
    baselines = [v2.utility(r["arms"]["Base"]["correct"], v2.cost(r["arms"]["Base"]["calls"], kappa),
                            alpha, kappa) for r in rows]
    curve = []
    for theta in thresholds:
        values = policy(theta)
        differences = [v2.utility(r["correct"], r["cost"], alpha, kappa) - b
                       for b, r in zip(baselines, values, strict=True)]
        cert = betting_sequential_certify(differences)
        forecast = cert["log_capital_null"] * 385 / len(rows)
        curve.append(dict(theta=theta, mean_delta=float(np.mean(differences)), projected_capital=float(forecast),
                          cs=cert, scores=named(rows, values, alpha, kappa)))
    qualified = [x for x in curve if x["mean_delta"] > 0 and x["projected_capital"] > math.log(20)]
    selected = max(qualified, key=lambda x: (x["mean_delta"], x["cs"]["final_lb"], x["theta"]),
                   default=curve[-1])
    return dict(selected=selected, curve=curve)
