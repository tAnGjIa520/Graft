"""Fold-local cost and EVOI components for cached routing."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x, y, alpha=4.):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(x) or alpha <= 0:
            raise ValueError("invalid Ridge training data")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite Ridge training data")
        mean, scale = x.mean(0), np.maximum(x.std(0), 1e-12)
        z = (x-mean)/scale
        intercept = y.mean()
        coef = np.linalg.solve(z.T @ z + alpha*np.eye(x.shape[1]), z.T @ (y-intercept))
        return cls(mean, scale, coef, float(intercept))

    def predict(self, x):
        return (np.asarray(x)-self.mean)/self.scale @ self.coef + self.intercept


STRUCTURE = ("planned_steps", "question_log_length", "role_0", "role_1", "role_2",
             "planner_role_logprob")


def structure(item):
    return [item["pre"][k] for k in STRUCTURE]


def evoi_features(item, p0, pm_pre, clusters):
    x = [p0, max(pm_pre), *structure(item), *clusters]
    assert len(x) == 14
    return x


def length_features(items, mean, components):
    embeddings = np.stack([item["embedding"] for item in items])
    pc = (embeddings-mean) @ components.T
    return np.column_stack(([structure(item) for item in items], pc))


def positive_max(values):
    return np.maximum(0., np.max(values, axis=-1))


def evoi_target(pre_margin, post_margin):
    # Preserve signed targets and keep the operating threshold out of both maxima.
    return positive_max(post_margin)-positive_max(pre_margin)


def choose_action(roster, pre, post, information, lam, fee, theta, mode, checks):
    keep = ("keep", "", 0)
    if mode == "keep" or theta is None:
        return keep
    if mode == "bypass":
        selected = int(np.argmax(pre))
        return ("bypass", roster[selected], 0) if pre[selected] > theta else keep
    if mode == "hybrid":
        if information <= lam*fee:
            return choose_action(roster, pre, post, information, lam, fee, theta, "bypass", 0)
    selected = int(np.argmax(post))
    return ("cascade", roster[selected], checks) if post[selected] > theta else ("keep", "", checks)


class TokenLength:
    def __init__(self, items, targets, folds, alpha=4.):
        values, folds = np.asarray(targets, float), np.asarray(folds)

        def fit(ix):
            vectors = np.stack([items[i]["embedding"] for i in ix])
            center = vectors.mean(0)
            _, _, vt = np.linalg.svd(vectors-center, full_matrices=False)
            picked = [items[i] for i in ix]
            x = length_features(picked, center, vt[:3])
            valid = np.isfinite(values[ix]) & (values[ix] > 0.)
            head = Ridge.fit(x[valid], np.log(values[ix][valid]), alpha)
            return center, vt[:3], head

        self.oof = np.empty(len(items))
        self.raw_oof = np.empty(len(items))
        for fold in np.unique(folds):
            train = np.flatnonzero(folds != fold)
            hold = np.flatnonzero(folds == fold)
            center, pc, head = fit(train)
            x = length_features([items[i] for i in hold], center, pc)
            self.raw_oof[hold] = head.predict(x)
            valid = np.isfinite(values[train]) & (values[train] > 0.)
            x_train = length_features([items[i] for i in train], center, pc)
            smear = np.mean(values[train][valid]/np.exp(head.predict(x_train[valid])))
            self.oof[hold] = np.exp(self.raw_oof[hold])*smear
        valid = np.isfinite(values) & (values > 0.)
        self.smear = float(np.mean(values[valid]/np.exp(self.raw_oof[valid])))
        self.center, self.pc, self.head = fit(np.arange(len(items)))

    def predict(self, items):
        x = length_features(items, self.center, self.pc)
        return np.exp(self.head.predict(x))*self.smear


def choose_peers(author, labels, tier, probabilities, raw, *, criterion="brier"):
    author, labels, tier = map(np.asarray, (author, labels, tier))
    result, evidence = {}, {}
    for a in range(3):
        mask = author == a
        if not mask.any():
            raise ValueError(f"no OOF tasks for author {a}")
        evidence[a] = {}
        for w in set(range(3))-{a}:
            if criterion == "brier":
                score = np.mean((labels[mask]-np.asarray(probabilities[w])[mask])**2)
            elif criterion == "partial":
                controls = np.column_stack((np.ones(mask.sum()), tier[mask]))
                pair = np.column_stack((labels[mask], np.asarray(raw[w])[mask]))
                residual = pair-controls @ np.linalg.lstsq(controls, pair, rcond=None)[0]
                scale = np.linalg.norm(residual[:, 0])*np.linalg.norm(residual[:, 1])
                score = -float(residual[:, 0] @ residual[:, 1])/scale if scale else 0.
            else:
                raise ValueError("unknown peer selection criterion")
            evidence[a][w] = float(score)
        result[a] = min(evidence[a], key=lambda w: (evidence[a][w], w))
    return result, evidence
