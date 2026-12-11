"""Fits CPU calibration models; freezes validation thresholds before blind scoring."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest, rankdata

from fugu_ultra_repro.graft.certify import betting_sequential_certify

ALPHAS = (0., .05, .15, .30)
KAPPAS = (5, 10)
THRESHOLDS = (0., .01, .02, .04, .06, .08, .12, 1e6)
TIERS = ("Tier 1", "Tier 1+2", "Tier 1+2+3a all", "Tier 1+2+3a selective")


def features_matrix(records, names):
    return np.array([[record.get(name) for name in names] for record in records], dtype=float)


@dataclass
class Logistic:
    names: list
    fill: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def predict(self, records):
        x = features_matrix(records, self.names)
        x = (np.where(np.isfinite(x), x, self.fill) - self.fill) / self.scale
        return expit(x @ self.weights[1:] + self.weights[0])

    def json(self):
        return dict(names=self.names, fill=self.fill.tolist(), scale=self.scale.tolist(),
                    weights=self.weights.tolist())

    @classmethod
    def from_json(cls, value):
        return cls(value["names"], *(np.array(value[k]) for k in ("fill", "scale", "weights")))


def fit_logistic(records, y, l2, names=None):
    if names is None:
        names = sorted(set().union(*(r.keys() for r in records)))
    x = features_matrix(records, names)
    columns = x.T
    fill = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in columns])
    x = np.where(np.isfinite(x), x, fill) - fill
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.
    x = np.column_stack((np.ones(len(y)), x / scale))
    penalty = np.r_[0., np.repeat(l2, len(names))]

    def loss(w):
        z = x @ w
        value = (np.logaddexp(0., z) - y * z).mean() + .5 * np.dot(penalty, w ** 2)
        grad = x.T @ (expit(z) - y) / len(y) + penalty * w
        return value, grad

    outcome = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not outcome.success:
        raise ValueError(f"CPU logistic optimizer did not converge: {outcome.message}")
    return Logistic(names, fill, scale, outcome.x)


@dataclass
class StumpBoost:
    names: list
    initial: float
    stages: list

    def predict(self, records):
        x = features_matrix(records, self.names)
        z = np.repeat(self.initial, len(records))
        for column, cut, left, right in self.stages:
            z += np.where(x[:, column] <= cut, left, right)
        return expit(z)


def fit_stumps(records, y, names, rounds=25):
    """Depth-one gradient-boosted trees, learning rate .15 and L2 leaf penalty 5."""
    x = features_matrix(records, names)
    splits, masks = [], []
    for index, column in enumerate(x.T):
        match = np.isfinite(column)
        if match.sum() < 16:
            continue
        for cut in np.unique(np.quantile(column[match], np.arange(.1, 1., .1))):
            mask = column <= cut
            if 8 <= mask.sum() <= len(y) - 8:
                splits.append((index, float(cut)))
                masks.append(mask)
    initial = np.log((y.sum() + 1) / (len(y) - y.sum() + 1))
    if not masks:
        return StumpBoost(names, initial, [])
    masks = np.array(masks, dtype=float)
    z, stages = np.repeat(initial, len(y)), []
    for _ in range(rounds):
        p = expit(z)
        grad, hess = y - p, p * (1 - p)
        left_g, left_h = masks @ grad, masks @ hess
        right_g, right_h = grad.sum() - left_g, hess.sum() - left_h
        idx = int(np.argmax(left_g ** 2 / (left_h + 5) + right_g ** 2 / (right_h + 5)))
        left = .15 * left_g[idx] / (left_h[idx] + 5)
        right = .15 * right_g[idx] / (right_h[idx] + 5)
        stages.append([*splits[idx], float(left), float(right)])
        z += np.where(masks[idx], left, right)
    return StumpBoost(names, initial, stages)


def metric(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if not len(y):
        return dict(n=0, auroc=None, brier=None, ece=None, tpr_at_fpr_20=None)
    pos, neg = y.sum(), len(y) - y.sum()
    auc, tpr = None, None
    if pos and neg:
        auc = (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
        # Detection treats a local error as positive and escalates low p(correct).
        cuts = np.r_[-np.inf, np.unique(p)]
        tpr = max(float((p[y == 0] <= c).mean()) for c in cuts if (p[y == 1] <= c).mean() <= .20)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean())
              for b in np.unique(bins))
    return dict(n=len(y), auroc=float(auc) if auc is not None else None,
                brier=float(np.mean((p - y) ** 2)), ece=float(ece), tpr_at_fpr_20=tpr)


def fit_cv(records, y, seed=19):
    names = sorted(set().union(*(r.keys() for r in records)))
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    for outcome in (0, 1):
        ix = rng.permutation(np.flatnonzero(y == outcome))
        folds[ix] = np.arange(len(ix)) % 5
    candidates = [.001, .01, .1, 1.]
    outputs = {c: np.empty(len(y)) for c in candidates}
    boosted = np.empty(len(y))
    for fold in range(5):
        mask = folds == fold
        train = [records[i] for i in np.flatnonzero(~mask)]
        holdout = [records[i] for i in np.flatnonzero(mask)]
        for strength in candidates:
            outputs[strength][mask] = fit_logistic(train, y[~mask], strength, names).predict(holdout)
        boosted[mask] = fit_stumps(train, y[~mask], names).predict(holdout)
    strength = min(candidates, key=lambda c: metric(y, outputs[c])["brier"])
    p = np.clip(outputs[strength], 1e-6, 1 - 1e-6)
    platt_input = [{"logit": float(v)} for v in np.log(p / (1 - p))]
    platt = fit_logistic(platt_input, y, .001)
    model = fit_logistic(records, y, strength, names)
    return dict(model=model.json(), l2=strength, gbdt=vars(fit_stumps(records, y, names)),
                platt=platt.json(), cv={str(c): metric(y, v) for c, v in outputs.items()},
                gbdt_cv=metric(y, boosted))


def odds_group(row):
    route = row["arms"]["Base"]["route"]
    return f"{route[-1]}:{int(len(route) > 1)}"


def fit_branch_rates(train, prior=10.):
    counts = defaultdict(lambda: np.zeros((2, 2), dtype=int))
    total = np.zeros((2, 2), dtype=int)
    for row in train:
        a, b = row["arms"]["Base"], row["arms"]["last-API"]
        if a["state"] == b["state"] == "complete":
            pair = (a["correct"], b["correct"])
            counts[odds_group(row)][pair] += 1
            total[pair] += 1
    if not total.sum():
        raise ValueError("No eligible paired rows for rescue/harm estimates")
    global_rates = np.array([(total[0, 1] + 1) / (total[0].sum() + 2),
                             (total[1, 0] + 1) / (total[1].sum() + 2)])
    return dict(global_rates=global_rates.tolist(), groups={
        key: ((np.array([size[0, 1], size[1, 0]]) + prior * global_rates) /
              (size.sum(axis=1) + prior)).tolist() for key, size in counts.items()},
        counts={key: value.tolist() for key, value in counts.items()}, prior=prior)


def eligible(row):
    return row["arms"]["Base"]["state"] == "complete"


def predictions(rows, maps, models, tag, tier):
    model = Logistic.from_json(models[tier][tag])
    if tag == "platt":
        raw = predictions(rows, maps, models, "model", tier)
        return {k: float(model.predict([{"logit": float(np.log(p / (1 - p)))}])[0])
                for k, x in raw.items() for p in [np.clip(x, 1e-6, 1 - 1e-6)]}
    local = [row for row in rows if eligible(row)]
    output = model.predict([maps[tier][row["id"]] for row in local])
    return {row["id"]: float(p) for row, p in zip(local, output, strict=True)}


def cost(calls, kappa):
    return sum(kappa if w == 3 else 1 for w in calls)


def capped_cost(value, kappa):
    return min(1., value / (5 * max(1, kappa)))


def utility(r, call_cost, alpha, kappa):
    return (1 - alpha) * r - alpha * capped_cost(call_cost, kappa)


def decision_gain(p, rescue, harm, base_cost, check, alpha, kappa):
    added = capped_cost(base_cost + check + kappa, kappa) - capped_cost(base_cost + check, kappa)
    return (1 - alpha) * ((1 - p) * rescue - p * harm) - alpha * added


def check_candidate(tier, p12):
    return tier == TIERS[2] or (tier == TIERS[3] and .20 <= p12 <= .80)


def design(row, tier, probability, p12, rates, alpha, kappa, verifier_features):
    tid = row["id"]
    if not eligible(row):
        return False, -np.inf
    check = check_candidate(tier, p12[tid]) and bool(verifier_features[tid].get("verifier_available", 1))
    p = probability[tid] if tier in TIERS[:2] or check else p12[tid]
    rescue, harm = rates["groups"].get(odds_group(row), rates["global_rates"])
    return check, decision_gain(p, rescue, harm, len(row["arms"]["Base"]["calls"]), check, alpha, kappa)


def execute(row, action, threshold, kappa):
    check, gain = action
    active = threshold != THRESHOLDS[-1]
    upgraded = active and gain >= threshold
    check = active and check
    base = row["arms"]["Base"]
    chosen = row["arms"]["last-API"] if upgraded else base
    if chosen["correct"] is None:
        raise ValueError("A frozen route lacks its cached outcome")
    return dict(correct=chosen["correct"], cost=cost(base["calls"], kappa) + int(check) + kappa * upgraded,
                check=int(check), escalate=int(upgraded))


def choose_threshold(rows, designs, alpha, kappa):
    base = np.array([utility(r["arms"]["Base"]["correct"], cost(r["arms"]["Base"]["calls"], kappa),
                             alpha, kappa) for r in rows])
    curve = []
    for threshold in THRESHOLDS:
        values = [execute(r, d, threshold, kappa) for r, d in zip(rows, designs, strict=True)]
        differences = [utility(r["correct"], r["cost"], alpha, kappa) - b
                       for r, b in zip(values, base, strict=True)]
        cs = betting_sequential_certify(differences)
        projected = cs["log_capital_null"] * 385 / len(rows)
        curve.append(dict(threshold=threshold, mean=float(np.mean(differences)),
                          projected_log_capital=float(projected), projected=bool(projected > np.log(20)),
                          validation_cs=cs, escalation_rate=float(np.mean([r["escalate"] for r in values])),
                          verifier_rate=float(np.mean([r["check"] for r in values]))))
    qualified = [v for v in curve if v["projected"] and v["mean"] > 0]
    selected = max(qualified, key=lambda v: (v["mean"], v["validation_cs"]["final_lb"], v["threshold"]),
                   default=curve[-1])
    return dict(selected=selected, curve=curve)


def make_lock(train, val, train_maps, val_maps):
    rates = fit_branch_rates(train)
    training = [row for row in train if eligible(row)]
    labels = np.array([r["arms"]["Base"]["correct"] for r in training])
    models = {tier: fit_cv([train_maps[tier][r["id"]] for r in training], labels)
              for tier in TIERS[:3]}
    p12 = predictions(val, val_maps, models, "model", TIERS[1])
    probability = {tier: predictions(val, val_maps, models, "model",
                                     TIERS[2] if tier == TIERS[3] else tier) for tier in TIERS}
    validation = [r for r in val if r["arms"]["Base"]["correct"] is not None
                  and (not eligible(r) or r["arms"]["last-API"]["correct"] is not None)]
    rng = np.random.default_rng(730)
    validation = [validation[i] for i in rng.permutation(len(validation))]
    selections = {}
    for alpha, kappa in product(ALPHAS, KAPPAS):
        point = f"a{alpha:g}-k{kappa}"
        selections[point] = {}
        for tier in TIERS:
            plans = [design(r, tier, probability[tier], p12, rates, alpha, kappa, val_maps[TIERS[2]])
                     for r in validation]
            selections[point][tier] = choose_threshold(validation, plans, alpha, kappa)
    return dict(models=models, rates=rates, selections=selections, validation_n=len(validation),
                train_n=len(training), validation_eligible=sum(eligible(r) for r in validation))


def audience_control(row, name, point, kappa):
    arm = row["bandit"][point] if name == "Domain-Bandit" else row["arms"][name]
    if arm["correct"] is None:
        raise ValueError("Control missing on blind panel")
    return dict(correct=arm["correct"], cost=cost(arm["calls"], kappa), check=0, escalate=0)


def random_score(task_id, tier):
    return int.from_bytes(hashlib.sha256(f"731:{tier}:{task_id}".encode()).digest()[:8], "big") / 2 ** 64


def summarize(rows, alpha, kappa):
    return dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                accuracy=float(np.mean([r["correct"] for r in rows])),
                cost=float(np.mean([r["cost"] for r in rows])),
                utility=float(np.mean([utility(r["correct"], r["cost"], alpha, kappa) for r in rows])),
                verifier_calls=sum(r["check"] for r in rows), escalations=sum(r["escalate"] for r in rows))


def paired(proposed, baseline, order, alpha, kappa):
    differences = np.array([a["correct"] - b["correct"] for a, b in zip(proposed, baseline, strict=True)])
    wins, losses = int((differences == 1).sum()), int((differences == -1).sum())
    n = wins + losses
    delta = [utility(proposed[i]["correct"], proposed[i]["cost"], alpha, kappa)
             - utility(baseline[i]["correct"], baseline[i]["cost"], alpha, kappa) for i in order]
    cs = betting_sequential_certify(delta)
    return dict(wins=wins, losses=losses, ties=len(order) - n, mean_utility_delta=float(np.mean(delta)),
                mcnemar_p_two=float(binomtest(wins, n).pvalue) if n else 1.,
                mcnemar_p_greater=float(binomtest(wins, n, alternative="greater").pvalue) if n else 1.,
                utility_cs=cs)


def evaluate(rows, maps, lock, order):
    models = lock["models"]
    p12 = predictions(rows, maps, models, "model", TIERS[1])
    probability = {tier: predictions(rows, maps, models, "model",
                                     TIERS[2] if tier == TIERS[3] else tier) for tier in TIERS}
    groups = {"overall": list(range(len(rows))), **{
        domain: [i for i, row in enumerate(rows) if row["domain"] == domain]
        for domain in sorted({r["domain"] for r in rows})}}
    ablations = {}
    for tier in TIERS[:3]:
        ablations[tier + " Platt"] = predictions(rows, maps, models, "platt", tier)
        gbdt = StumpBoost(**models[tier]["gbdt"])
        ablations[tier + " GBDT"] = {r["id"]: float(p) for r, p in zip(
            (r for r in rows if eligible(r)), gbdt.predict([maps[tier][r["id"]] for r in rows if eligible(r)]),
            strict=True)}
    probability[TIERS[3]] = {tid: p if .20 <= p12[tid] <= .80
                             and maps[TIERS[2]][tid].get("verifier_available", 1) else p12[tid]
                              for tid, p in probability[TIERS[3]].items()}
    quality = {}
    for name, values in {**probability, **ablations}.items():
        quality[name] = {}
        for group, indices in groups.items():
            kept = [rows[i] for i in indices if eligible(rows[i])]
            quality[name][group] = metric([r["arms"]["Base"]["correct"] for r in kept],
                                          [values[r["id"]] for r in kept])
    output, diagnostic = {}, {}
    for alpha, kappa in product(ALPHAS, KAPPAS):
        point = f"a{alpha:g}-k{kappa}"
        arms = {name: [audience_control(r, name, point, kappa) for r in rows]
                for name in ("Base", "Single-API", "last-API", "all-API", "Domain-Bandit")}
        diagnostic[point] = {}
        for tier in TIERS:
            selected = lock["selections"][point][tier]["selected"]
            plans = [design(r, tier, probability[tier], p12, lock["rates"], alpha, kappa, maps[TIERS[2]])
                     for r in rows]
            arms[tier] = [execute(r, d, selected["threshold"], kappa)
                          for r, d in zip(rows, plans, strict=True)]
            sweep = {str(threshold): summarize([execute(r, d, threshold, kappa)
                                                 for r, d in zip(rows, plans, strict=True)], alpha, kappa)
                     for threshold in THRESHOLDS}
            diagnostic[point][tier] = dict(points=sweep, pareto_thresholds=pareto(sweep))
            val_eligible = selected["escalation_rate"]
            # Random comparator targets a validation-locked total escalation rate.
            threshold = min(1., val_eligible * lock["validation_n"] /
                            max(1, lock["validation_eligible"]))
            arms[f"Random Cascade ({tier})"] = [execute(
                r, (False, 0. if eligible(r) and random_score(r["id"], tier) < threshold else -np.inf),
                0., kappa) for r in rows]
        score = {}
        for group, indices in groups.items():
            stats = {k: summarize([v[i] for i in indices], alpha, kappa) for k, v in arms.items()}
            score[group] = dict(stats=stats, pareto=pareto(stats))
        comparisons = {name: {other: paired(arms[name], arms[other], order, alpha, kappa)
                              for other in ("Base", "Single-API", "last-API")} for name in TIERS}
        output[point] = dict(scores=score, paired=comparisons)
    return dict(calibration=quality, comparisons=output, diagnostic_threshold_curve=diagnostic)


def pareto(stats):
    return [key for key, point in stats.items() if not any(
        other["accuracy"] >= point["accuracy"] and other["cost"] <= point["cost"]
        and (other["accuracy"] > point["accuracy"] or other["cost"] < point["cost"])
        for other in stats.values())]
