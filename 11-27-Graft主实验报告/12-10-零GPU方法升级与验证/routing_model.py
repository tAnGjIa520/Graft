"""Train-only nested Graft v2 prediction using the archived feature contract."""
from functools import lru_cache

import numpy as np
import audit_icml_r3_offline as audit
from routing_core import Ridge, TokenLength, choose_action, choose_peers, evoi_features, evoi_target

paper, v3 = audit.paper, audit.v3
ORTHO = "Orthogonal-1Peer"
PARTIAL = "Partial-1Peer"
TIER = v3.TIER
VARIANTS = (TIER, v3.FUSION1, v3.FUSION, audit.SELF, ORTHO, PARTIAL)


def worker_logit(state, w):
    return state["peers"]["All-3 Panel"][f"w{w}_cal"]


def worker_features(state, w):
    return {"tier": float(v3.logit(state[TIER])), "worker": worker_logit(state, w)}


class Stack:
    def __init__(self, first, standard, candidates, choices):
        self.first, self.standard, self.candidates, self.choices = first, standard, candidates, choices

    def predict(self, items):
        states = self.first.predict(items)
        standard = {name: model.predict([audit.observer(s, name) for s in states])
                    for name, model in self.standard.items()}
        peers = {w: m.predict([worker_features(s, w) for s in states]) for w, m in self.candidates.items()}
        for i, (item, state) in enumerate(zip(items, states, strict=True)):
            state["det"] = {TIER: state[TIER], **{name: arr[i] for name, arr in standard.items()},
                            **{name: peers[mapping[item["author"]]][i] for name, mapping in self.choices.items()}}
        return states


class Expert(v3.CrossFit):
    @lru_cache(maxsize=None)
    def stacked(self, group):
        ix = self.indices(group)
        upstream = self.out_of_fold(group, self.upstream)
        y, folds = self.y0[ix], self.folds[ix]
        standard = {name: v3.fit_calibrated([audit.observer(s, name) for s in upstream], y, folds)
                    for name in (v3.FUSION1, v3.FUSION, audit.SELF)}
        def worker_models(states, labels, assignment):
            return {w: v3.fit_calibrated([worker_features(s, w) for s in states], labels, assignment)
                    for w in range(3)}
        oof = {w: np.empty(len(y)) for w in range(3)}
        for fold in group:
            keep, hold = folds != fold, folds == fold
            first = self.upstream(tuple(f for f in group if f != fold))
            train_states = first.predict(v3.pick(self.items, ix[keep]))
            models = worker_models(train_states, y[keep], folds[keep])
            for w, model in models.items():
                oof[w][hold] = model.predict([worker_features(upstream[i], w) for i in np.flatnonzero(hold)])
        args = ([self.items[i]["author"] for i in ix], y, [s[TIER] for s in upstream], oof,
                {w: [worker_logit(s, w) for s in upstream] for w in oof})
        selections = {name: choose_peers(*args, criterion=criterion)
                      for name, criterion in ((ORTHO, "brier"), (PARTIAL, "partial"))}
        stack = Stack(self.upstream(group), standard, worker_models(upstream, y, folds),
                      {name: result[0] for name, result in selections.items()})
        stack.selection_evidence = {name: result[1] for name, result in selections.items()}
        return stack

    @lru_cache(maxsize=None)
    def capability(self, group):
        ix = self.indices(group)
        items = v3.pick(self.items, ix)
        states = self.out_of_fold(group, self.stacked)
        heads = {name: v3.fit_calibrated(audit.compact15(items, states, name), self.ym[ix], self.folds[ix])
                 for name in VARIANTS}
        heads["2-Peer-18d"] = v3.fit_calibrated(v3.capability_features(items, states, v3.FUSION),
                                               self.ym[ix], self.folds[ix])
        return heads

    def predict_group(self, items, group):
        stack = self.stacked(group)
        states, heads = stack.predict(items), self.capability(group)
        predictions = {name: model.predict(audit.compact15(items, states, name))
                       for name, model in heads.items() if name != "2-Peer-18d"}
        predictions["2-Peer-18d"] = heads["2-Peer-18d"].predict(v3.capability_features(items, states, v3.FUSION))
        for i, state in enumerate(states):
            state["expert"] = {name: value[i] for name, value in predictions.items()}
            state["choices"] = stack.choices
        return states


class Router:
    def __init__(self, rows, records, roster, *, token_prices=True):
        self.roster = tuple(roster)
        self.token_prices = token_prices
        self.rows = [r for r in rows if r["id"] in records and
                     all(r["specialists"][m]["last"] is not None for m in roster)]
        self.items = [records[r["id"]] for r in self.rows]
        self.labels = np.array([r["arms"]["Base"]["correct"] for r in self.rows])
        self.folds = v3.hybrid.split_folds(self.labels)
        self.groups = tuple(map(int, np.unique(self.folds)))
        self.models = [Expert(self.items, self.labels, np.array([r["specialists"][m]["last"]["correct"]
                       for r in self.rows]), self.folds) for m in roster]
        self.oof = {}
        for fold in self.groups:
            self.oof.update(self.fold_predictions(self.groups, fold))

    @lru_cache(maxsize=None)
    def fold_predictions(self, group, fold):
        hold = np.flatnonzero(self.folds == fold)
        query = v3.pick(self.items, hold)
        fitted = tuple(f for f in group if f != fold)
        return dict(zip((self.rows[i]["id"] for i in hold),
                        self.predict_items(query, fitted), strict=True))

    def information(self, price, detector):
        final = fit_information(self.oof, self.roster, price, detector)
        by_fold = {}
        for outer in self.groups:
            inner = tuple(f for f in self.groups if f != outer)
            bundles = {k: v for fold in inner for k, v in self.fold_predictions(inner, fold).items()}
            fitted = fit_information(bundles, self.roster, price, detector)
            by_fold.update((k, fitted) for k in self.fold_predictions(self.groups, outer))
        return final, by_fold

    @lru_cache(maxsize=None)
    def costs(self, group):
        ix = np.flatnonzero(np.isin(self.folds, group))
        rows = v3.pick(self.rows, ix)
        folds = self.folds[ix]
        items = v3.pick(self.items, ix)
        def fit(selector):
            targets = np.asarray([paper.tokens(selector(r)) for r in rows], dtype=float)
            return TokenLength(items, targets, folds)
        return (fit(lambda r: r["arms"]["Base"]["answers"][-1]),
                [fit(lambda r: r["specialists"][m]["last"]) for m in self.roster])

    def predict_items(self, items, group):
        if not items:
            return []
        states = [model.predict_group(items, group) for model in self.models]
        if self.token_prices:
            local, experts = self.costs(group)
            local_lengths = local.predict(items)
            lengths = [m.predict(items) for m in experts]
        else:
            local_lengths = np.ones(len(items))
            lengths = [np.ones(len(items)) for _ in self.roster]
        return [dict(item=item, states=tuple(s[i] for s in states), local=lc,
                     lengths=np.asarray([prediction[i] for prediction in lengths]))
                for i, (item, lc) in enumerate(zip(items, local_lengths, strict=True))]

    def predict(self, rows, records):
        ids = [r["id"] for r in rows if r["id"] in records]
        return dict(zip(ids, self.predict_items([records[k] for k in ids], self.groups), strict=True))


def scores(bundle, roster, price, detector):
    states, item = bundle["states"], bundle["item"]
    p0 = np.mean([s["pre"] for s in states])
    pm = np.asarray([s["glm_pre"] for s in states])
    if price.tariffs:
        cm = bundle["lengths"]*np.array([price.tariffs[m] for m in roster])
        local = bundle["local"]*price.tariffs[str(item["author"])]
    else:
        cm = np.array([price.fixed[m] for m in roster])
        local = 1.
    det = v3.FUSION if detector == "2-Peer-18d" else detector
    pre = pm-p0-price.lam*(cm-local)
    post = np.array([s["expert"][detector]-s["det"][det] for s in states])-price.lam*cm
    return evoi_features(item, p0, pm, states[0]["clusters"]), pre, post


def fit_information(bundles, roster, price, detector):
    data = [scores(b, roster, price, detector) for b in bundles.values()]
    x, pre, post = (np.asarray(col) for col in zip(*data, strict=True))
    return Ridge.fit(x, evoi_target(pre, post))


def actions(rows, bundles, peers, roster, price, config, heads):
    mode, theta, detector, constant = config
    result = []
    for row in rows:
        tid = row["id"]
        if mode == "constant":
            result.append(paper.last_action(row, constant))
        elif tid not in bundles:
            result.append(paper.KEEP)
        else:
            bundle = bundles[tid]
            author = bundle["item"]["author"]
            tier = np.mean([s["det"][TIER] for s in bundle["states"]])
            actual = TIER if mode in ("keep", "bypass", "cascade") or (mode == "selective" and
                            not .25 <= tier <= .75) else detector
            planned = actual
            alternatives = [w for w in paper.ROLES if w != author]
            if actual in (ORTHO, PARTIAL):
                used = [bundle["states"][0]["choices"][actual][author]]
            elif actual == audit.SELF:
                used = [author]
            elif actual == v3.FUSION1:
                used = alternatives[:1]
            elif actual in (v3.FUSION, "2-Peer-18d"):
                used = alternatives
            else:
                used = []
            if not all(peers[tid][w]["context_status"] == "ok" for w in used):
                used, actual = [], TIER
            x, pre, post = scores(bundle, roster, price, actual)
            if mode == "hybrid":
                value = float(heads[planned].predict(x))
                check_count = {TIER: 0, v3.FUSION: 2, "2-Peer-18d": 2}.get(planned, 1)
                if value <= price.lam*price.verify*check_count:
                    result.append(choose_action(roster, pre, post, value, price.lam, 0., theta, "bypass", 0))
                    continue
            else:
                value = 0.
            result.append(choose_action(roster, pre, post, value, price.lam, len(used)*price.verify,
                                        theta, mode, len(used)))
    return result
