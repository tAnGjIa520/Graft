"""Evaluate cached Graft v3 decisions after a train-only fit and validation lock."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.special import expit

import cascade
import hybrid
from cache_replay import canonical, digest, write
from collect_peer_verify import Cache, PROTOCOL, ROLES, SPLITS, eligible, load_panel, make_query
from diag_iid_pool import DOMAIN_TEST, ENCODER_HASH, SEEDS, require_isolated_cpu, stratify
from fugu_ultra_repro.graft.certify import betting_sequential_certify
from fugu_ultra_repro.graft.features import FrozenEncoder
from run_v21 import EXPECTED, MODEL


LAMBDAS = (0., .002, .005, .01, .015, .02, .03, .05)
KAPPAS = (5, 10, 20)
DOMAINS = tuple(DOMAIN_TEST)
VERIFY_COSTS = (0., .1, .2, .5)
OLD_POINTS = ((.15, 5), (.15, 10), (.05, 5))
SELECTIVE_WINDOWS = ((.35, .65), (.25, .75), (.15, .85))
THRESHOLDS = (0., .005, .01, .02, .04, .06, .10, math.inf)
MAX_STEPS = 5
TIER = "Tier1+2"
FUSION1 = "Fusion-1Peer"
FUSION = "Fusion-2Peer"
FUSION3 = "Fusion-All3"
FUSIONS = {FUSION1:"1-Peer", FUSION:"2-Peer", FUSION3:"All-3 Panel"}
OBSERVERS = (TIER, "Self-Verify", "1-Peer", "2-Peer", "All-3 Panel", *FUSIONS)
CHECKS = {TIER:0, "Self-Verify":1, "1-Peer":1, "2-Peer":2, "All-3 Panel":3,
          FUSION1:1, FUSION:2, FUSION3:3}
SELECTIVE = "Graft v3 (Selective-Verify)"
HYBRID = "Graft v3 (Hybrid)"
HYBRID_SELECTIVE = "Graft v3 (Hybrid-Selective)"
CORE = ("Static Pre-Exec", "v2.0", "v2.1b", "Graft v3 (Cascade)",
        HYBRID, SELECTIVE, HYBRID_SELECTIVE)
ABLATIONS = tuple(f"Cascade / {name}" for name in OBSERVERS)
REFERENCES = ("Base", "Single-GLM-low", "Last-GLM-low", "All-GLM", "Domain-Bandit",
              "Random Cascade", "Static Pre-Exec")
TIER_FIELDS = (
    "finish_stop", "finish_length", "finish_loop", "completion_tokens", "budget_ratio", "log_chars",
    "answer_tag", "nonempty", "code_fence", "code_ast", "hesitation", "multistep", "steps", "worker0",
    "worker1", "worker2", "planner_role_logprob", "upstream_answer_agrees", "tier2_available",
    "mean_logprob", "std_logprob", "p10_logprob", "p05_logprob", "min_logprob", "mean_entropy",
    "p95_entropy", "max_entropy", "low_prob_frac", "ans_mean_logprob", "ans_min_logprob",
    "ans_mean_entropy", "ans_max_entropy", "ans_margin_mean", "ans_margin_min",
)


def logit(p):
    return hybrid.logits(np.asarray(p))


def peer_record(record):
    return {"score": float(record.get("score", 0.)), "has_yes": int(record.get("yes_seen", False)),
            "has_no": int(record.get("no_seen", False))}


def peer_features(author, calibrated):
    """Only comparable, calibrated log odds can cross the worker boundary."""
    self_score = float(calibrated[author])
    peer0, peer1 = (float(calibrated[r]) for r in ROLES if r != author)
    authors = {f"author_{r}": int(author == r) for r in ROLES}
    peer = {"peer_cal_mean": (peer0+peer1)/2, "peer_cal_min": min(peer0, peer1),
            "peer_cal_max": max(peer0, peer1), "peer_cal_diff": abs(peer0-peer1),
            "peer0_cal_logit": peer0, "peer1_cal_logit": peer1}
    return {
        "Self-Verify": {**authors, "self_cal_logit": self_score},
        "1-Peer": {**authors, "peer0_cal_logit": peer0},
        "2-Peer": {**authors, **peer},
        "All-3 Panel": {**authors, **{f"w{r}_cal": float(calibrated[r]) for r in ROLES},
                       "self_cal_logit":self_score, "peer_cal_mean":peer["peer_cal_mean"],
                       "peer_cal_min":peer["peer_cal_min"], "self_minus_peer_cal":self_score-peer["peer_cal_mean"],
                       "all3_cal_mean":sum(calibrated)/3, "all3_cal_min":min(calibrated)},
    }


def records(rows, vectors, telemetry, verification):
    """Use an explicit feature allowlist, with worker identity kept alongside raw scores."""
    result = {}
    for row in rows:
        if not eligible(row):
            continue
        tid = row["id"]
        replies = verification[tid]
        if set(replies) != set(ROLES) or any(
            replies[r]["worker"] != r or replies[r]["protocol"] != PROTOCOL for r in ROLES
        ):
            raise ValueError("Unexpected verifier roles or cache protocol")
        tier = {key:telemetry[cascade.TIERS[1]][tid].get(key) for key in TIER_FIELDS}
        route = row["arms"]["Base"]["route"]
        structure = {"planned_steps":len(route), "question_log_length":math.log1p(len(row["question"])),
                     **{f"role_{r}":int(route[-1] == r) for r in ROLES}}
        embedding = np.asarray(vectors[tid])
        pre = {**structure, "planner_role_logprob":row["probs"][-1],
               **{f"minilm_{i}":float(x) for i,x in enumerate(embedding)}}
        result[tid] = {"structure":structure, "pre":pre, "embedding":embedding, TIER:tier,
                       "author":route[-1], "worker_raw":{r:peer_record(replies[r]) for r in ROLES}}
    return result


@dataclass
class Binary:
    model: dict
    calibration: dict

    def predict(self, x):
        raw = hybrid.probability(self.model, x)
        return hybrid.probability(self.calibration, [{"logit":float(s)} for s in logit(raw)])


def fit_calibrated(x, y, folds):
    model, oof = hybrid.fit_cv(x, y, hybrid.BASE_CV, folds)
    calibration = hybrid.fit_candidate([{"logit":float(z)} for z in logit(oof)], y, .1)
    return Binary(model, calibration)


def pick(x, indices):
    return [x[i] for i in indices]


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_clusters(items):
    x = unit_rows(np.stack([r["embedding"] for r in items]))
    rng = np.random.default_rng(19)
    centers = x[rng.choice(len(x), size=6, replace=False)]
    for _ in range(30):
        labels = np.argmax(x @ centers.T, axis=1)
        updated = unit_rows(np.stack([x[labels==r].mean(axis=0) if np.any(labels==r) else centers[r]
                                      for r in range(6)]))
        if np.allclose(centers, updated, atol=1e-7):
            break
        centers = updated
    # A fold-independent reference ordering aligns feature columns without looking at holdout embeddings.
    order = np.argsort(centers @ np.random.default_rng(619).normal(size=x.shape[1]), kind="stable")
    return centers[order]


def calibrate_workers(items, labels):
    return {role:hybrid.fit_candidate([r["worker_raw"][role] for r in items], labels, .1) for role in ROLES}


@dataclass
class FirstStage:
    p0: Binary
    pm: Binary
    tier: Binary
    workers: dict
    centers: np.ndarray

    def predict(self, items):
        pre = [r["pre"] for r in items]
        p0, pm = self.p0.predict(pre), self.pm.predict(pre)
        tier = self.tier.predict([r[TIER] for r in items])
        calibration = [logit(hybrid.probability(self.workers[w],[r["worker_raw"][w] for r in items]))
                       for w in ROLES]
        similarities = unit_rows(np.stack([r["embedding"] for r in items])) @ self.centers.T
        affinities = np.exp((similarities-similarities.max(axis=1,keepdims=True))/.15)
        affinities /= affinities.sum(axis=1,keepdims=True)
        return [{"pre":float(p0[i]), "glm_pre":float(pm[i]), TIER:float(tier[i]),
                 "peers":peer_features(item["author"],[x[i] for x in calibration]), "clusters":affinities[i]}
                for i,item in enumerate(items)]


def observer_features(first, name):
    if name in FUSIONS:
        return {"tier_cal_logit":float(logit(first[TIER])), **first["peers"][FUSIONS[name]]}
    return first["peers"][name]


@dataclass
class DetectorStack:
    first: FirstStage
    observers: dict

    def predict(self, items):
        scores = self.first.predict(items)
        predictions = {n:m.predict([observer_features(s,n) for s in scores]) for n,m in self.observers.items()}
        for i,s in enumerate(scores):
            s["det"] = {TIER:s[TIER], **{n:float(v[i]) for n,v in predictions.items()}}
        return scores


@dataclass
class Capability:
    joint: Binary
    conditional: tuple
    selected: str = "joint"

    def both(self, x, p0):
        joint = self.joint.predict(x)
        conditional = (1-p0)*self.conditional[0].predict(x) + p0*self.conditional[1].predict(x)
        return {"joint":joint, "conditional":conditional}

    def predict(self, x, p0):
        return self.both(x,p0)[self.selected]


def capability_features(items, states, detector):
    compact = []
    observer = FUSIONS.get(detector,detector)
    for item,state in zip(items,states,strict=True):
        pre_base = float(logit(state["pre"]))
        p0 = float(logit(state["det"][detector]))
        context = {"z_pre_glm":float(logit(state["glm_pre"])), "z_pre_base":pre_base,
                   "base_logit":p0, "delta_logit":p0-pre_base, **item["structure"],
                   **{f"cluster_{i}":float(v) for i,v in enumerate(state["clusters"])}}
        if observer in ("1-Peer","2-Peer","All-3 Panel"):
            first = state["peers"][observer]
            if observer == "1-Peer":
                peer = [first["peer0_cal_logit"]]
            else:
                # All-3 includes the self verifier in its detector score, but these statistics use its two peers.
                two = state["peers"]["2-Peer"]
                peer = [two["peer0_cal_logit"], two["peer1_cal_logit"]]
            context.update(peer_cal_mean=sum(peer)/len(peer), peer_cal_min=min(peer), peer_cal_max=max(peer))
        compact.append(context)
    return compact


def fit_capability(x, y0, ym, folds):
    joint = fit_calibrated(x,ym,folds)
    labels = [np.flatnonzero(y0==i) for i in (0,1)]
    conditional = tuple(fit_calibrated(pick(x,ids),ym[ids],folds[ids]) for ids in labels)
    return Capability(joint,conditional)


class CrossFit:
    """Memoize models by fold set. A prediction never fits on any excluded fold."""
    def __init__(self, items, y0, ym, folds):
        self.items,self.y0,self.ym,self.folds = items,y0,ym,folds
        self.all = tuple(int(f) for f in np.unique(folds))
        self._first,self._stack = {},{}

    def indices(self, group):
        return np.flatnonzero(np.isin(self.folds,group))

    def upstream(self, group):
        if group not in self._first:
            ix = self.indices(group)
            items = pick(self.items,ix)
            pre = [r["pre"] for r in items]
            y0,ym,folds = self.y0[ix],self.ym[ix],self.folds[ix]
            self._first[group] = FirstStage(fit_calibrated(pre,y0,folds),fit_calibrated(pre,ym,folds),
                                            fit_calibrated([r[TIER] for r in items],y0,folds),
                                            calibrate_workers(items,y0),fit_clusters(items))
        return self._first[group]

    def out_of_fold(self, group, fit_model):
        predictions = {}
        for fold in group:
            remaining = tuple(f for f in group if f!=fold)
            hold = self.indices((fold,))
            state = fit_model(remaining).predict(pick(self.items,hold))
            predictions.update(zip(hold,state,strict=True))
        return [predictions[i] for i in self.indices(group)]

    def stacked(self, group):
        if group not in self._stack:
            ix = self.indices(group)
            upstream_oof = self.out_of_fold(group,self.upstream)
            obs = {name:fit_calibrated([observer_features(s,name) for s in upstream_oof],
                                       self.y0[ix],self.folds[ix]) for name in OBSERVERS if name!=TIER}
            self._stack[group] = DetectorStack(self.upstream(group),obs)
        return self._stack[group]

    def capability(self, group):
        ix = self.indices(group)
        states = self.out_of_fold(group,self.stacked)
        items = pick(self.items,ix)
        return {name:fit_capability(capability_features(items,states,name),self.y0[ix],
                                     self.ym[ix],self.folds[ix]) for name in OBSERVERS}

    def train(self):
        n = len(self.y0)
        oof = {name:np.empty(n) for name in ("pre","glm_pre",*OBSERVERS)}
        gm = {name:{kind:np.empty(n) for kind in ("joint","conditional")} for name in OBSERVERS}
        for fold in self.all:
            group = tuple(f for f in self.all if f!=fold)
            hold = self.indices((fold,))
            items = pick(self.items,hold)
            state = self.stacked(group).predict(items)
            capability = self.capability(group)
            for attr in ("pre","glm_pre"):
                oof[attr][hold] = [s[attr] for s in state]
            for name, head in capability.items():
                p0 = np.array([s["det"][name] for s in state])
                oof[name][hold] = p0
                for kind,value in head.both(capability_features(items,state,name),p0).items():
                    gm[name][kind][hold] = value
        fitted = self.capability(self.all)
        audit = {}
        for name,probs in gm.items():
            stats = {kind:cascade.metric(self.ym,scores) for kind,scores in probs.items()}
            choice = min(stats,key=lambda kind:stats[kind]["brier"])
            fitted[name].selected = choice
            audit[name] = {"brier":{k:x["brier"] for k,x in stats.items()},
                           "auroc":{k:x["auroc"] for k,x in stats.items()}, "selected":choice}
        return self.stacked(self.all),fitted,oof,{name:gm[name][head.selected] for name,head in fitted.items()},audit


def train_models(train, features, vectors, telemetry):
    valid = [r for r in train if eligible(r)]
    x = [features[r["id"]] for r in valid]
    y0 = np.array([r["arms"]["Base"]["correct"] for r in valid],dtype=int)
    ym = np.array([r["arms"]["last-API"]["correct"] for r in valid],dtype=int)
    if not (set(y0)=={0,1} and set(ym)<={0,1}):
        raise ValueError("Expected complete binary outcomes for valid training plans")
    folds = hybrid.split_folds(y0)
    stack,heads,oof,head_oof,audit = CrossFit(x,y0,ym,folds).train()
    train_vectors = np.stack([vectors[r["id"]] for r in train])
    pca = hybrid.fit_pca(train,train_vectors,split="graft_train")
    old_sets = hybrid.records(train,train_vectors,pca,telemetry)
    old_models,old_tables,_ = hybrid.fit_models(train,old_sets)
    legacy = cascade.fit_cv([telemetry[cascade.TIERS[1]][r["id"]] for r in valid],y0)
    return {"stack":stack, "heads":heads, "head_oof":head_oof, "oof":oof,
            "capability_audit":audit, "legacy_pca":pca, "legacy":legacy,
            "legacy_rates":cascade.fit_branch_rates(train), "old_models":old_models,
            "old_tables":hybrid.restore_tables(old_tables), "effective_train_n":len(valid),
            "detector_train_oof":{name:cascade.metric(y0,oof[name]) for name in OBSERVERS}}


class Utility:
    def __init__(self, kappa, c_verify, *, lam=None, alpha=None):
        self.kappa, self.c_verify, self.alpha, self.lam = kappa, c_verify, alpha, lam
        self.span = 1. if alpha is not None else 1. + lam*(MAX_STEPS*kappa + 3*c_verify)

    def __call__(self, success, cost):
        if self.alpha is None:
            return success - self.lam*cost
        return (1-self.alpha)*success - self.alpha*np.minimum(1., cost/(5*self.kappa))

    def historic_params(self, theta):
        if self.alpha is not None:
            return self.alpha, theta
        frac = self.lam*5*self.kappa
        alpha = frac/(1+frac)
        return alpha, (1-alpha)*theta


def frozen_prediction(rows, features, vectors, telemetry, fit):
    valid = [r for r in rows if eligible(r)]
    ids = [r["id"] for r in valid]
    x = [features[tid] for tid in ids]
    states = fit["stack"].predict(x)
    pg = {name:head.predict(capability_features(x,states,name), np.array([s["det"][name] for s in states]))
          for name,head in fit["heads"].items()}
    prior = fit["oof"]["pre"]
    score = np.array([s["pre"] for s in states])
    neighbours = np.argsort(np.abs(score[:, None] - prior[None, :]), axis=1, kind="stable")[:, :48]
    output = {
        tid: {"pre": states[i]["pre"], "glm_pre": states[i]["glm_pre"],
              "det": states[i]["det"],
              "glm_exec": {name: pg[name][i] for name in pg}, "neighbours": neighbours[i]}
        for i, tid in enumerate(ids)
    }
    old_sets = hybrid.records(rows, np.stack([vectors[r["id"]] for r in rows]), fit["legacy_pca"], telemetry)
    old_pre, old_run = hybrid.projections(rows, old_sets, fit["old_models"])
    legacy = cascade.predictions(rows, telemetry, {cascade.TIERS[1]: fit["legacy"]}, "model", cascade.TIERS[1])
    return output, old_pre, old_run, legacy


def observed(row, name, utility, *, check=0, extra_cost=0., action="FIXED"):
    arm = row["arms"][name]
    if arm["state"] == "cache_missing":
        return None
    return (int(arm["correct"]), float(cascade.cost(arm["calls"], utility.kappa)+extra_cost+check*utility.c_verify),
            check, int(3 in arm["calls"]), action)


def keep(row, u, check=0, action="KEEP"):
    return observed(row, "Base", u, check=check, action=action)


def cascade_outcome(row, u, upgraded, count):
    return observed(row, "last-API" if upgraded else "Base", u, check=count,
                    extra_cost=1. if upgraded else 0., action="CASCADE")


def hybrid_future(pred, steps, u, theta, fit, detector, window):
    """Estimate after-Base utility using training OOF scenarios and their actual check counts."""
    p0, pm = pred["pre"], pred["glm_pre"]
    ix = pred["neighbours"]
    scores = fit["oof"]

    def projected(name):
        base = expit(logit(p0) + logit(scores[name][ix])-logit(scores["pre"][ix]))
        glm = expit(logit(pm) + logit(fit["head_oof"][name][ix])-logit(scores["glm_pre"][ix]))
        return base,glm

    base,glm = projected(detector)
    if window is None:
        checks = np.full(len(ix),CHECKS[detector])
    else:
        tier,tier_glm = projected(TIER)
        verify = (tier>=window[0]) & (tier<=window[1])
        base,glm = np.where(verify,base,tier),np.where(verify,glm,tier_glm)
        checks = CHECKS[detector]*verify
    paid = checks*u.c_verify
    future_keep = u(base,steps+paid)
    future_new = u(glm,steps+u.kappa+paid)-theta
    utility = u(p0,steps)+float(np.mean(np.maximum(future_keep,future_new)-u(base,steps)))
    return utility,float(np.mean(checks))


def inference_action(pred, steps, u, theta, arm, fit, window=None):
    p0, pm = pred["pre"], pred["glm_pre"]
    pre_keep = u(p0, steps)
    bypass = u(pm, steps-1+u.kappa)-theta
    if arm == "Static Pre-Exec":
        return "BYPASS" if bypass > pre_keep + 1e-12 else "KEEP", False, 0
    detector = (arm.split(" / ",1)[1] if arm in ABLATIONS else
                FUSION1 if arm==HYBRID_SELECTIVE else FUSION)
    if arm in (HYBRID,HYBRID_SELECTIVE):
        future,_ = hybrid_future(pred,steps,u,theta,fit,detector,window)
        if bypass > max(pre_keep, future) + 1e-12:
            return "BYPASS", False, 0
        if future <= pre_keep + 1e-12:
            return "KEEP", False, 0
    if window and not window[0] <= pred["det"][TIER] <= window[1]:
        detector = TIER
    count = CHECKS[detector]
    gain = u(pred["glm_exec"][detector], steps+u.kappa+count*u.c_verify) - u(
        pred["det"][detector], steps+count*u.c_verify)
    return "CASCADE", gain > theta + 1e-12, count


def policy(row, params, u, arm, fit, bundle):
    theta, window = params
    if not eligible(row) or math.isinf(theta):
        return keep(row, u)
    preds, old_pre, old_run, legacy = bundle
    rid = row["id"]
    if arm in ("v2.0", "v2.1b"):
        alpha, old_theta = u.historic_params(theta)
        outcome = hybrid.run_arm(row, hybrid.ARMS[0] if arm == "v2.0" else hybrid.ARMS[2],
                                 alpha, u.kappa, old_theta, old_pre, old_run, fit["old_tables"],
                                 legacy, fit["legacy_rates"])
        return (outcome["correct"], float(outcome["cost"]), outcome["check"], outcome["escalate"], outcome["action"])
    steps = len(row["arms"]["Base"]["calls"])
    action, escalate, count = inference_action(preds[rid], steps, u, theta, arm, fit, window)
    if action == "KEEP":
        return keep(row, u)
    if action == "BYPASS":
        return observed(row, "last-API", u, action="BYPASS")
    return cascade_outcome(row, u, escalate, count)


def paired_stats(a, b, u):
    mask = [(x,y) for x,y in zip(a, b, strict=True) if x is not None and y is not None]
    delta = [float(u(x[0],x[1])-u(y[0],y[1])) for x,y in mask]
    if not delta:
        return {"n": 0, "passed": False, "mean_delta": None}
    result = betting_sequential_certify([float(np.clip(v/u.span, -1., 1.)) for v in delta])
    if max(map(abs,delta)) > u.span + 1e-12:
        raise ValueError("Observed outcome outside prespecified certificate range")
    for field in ("min_lb", "final_lb", "stop_lb"):
        if result[field] is not None:
            result[field] *= u.span
    return {**result, "n": len(mask), "mean_delta": statistics.fmean(delta), "normalizing_span": u.span,
            "accuracy_delta": statistics.fmean(x[0]-y[0] for x,y in mask),
            "cost_saved": statistics.fmean(y[1]-x[1] for x,y in mask)}


def summarize(values, u):
    present = [v for v in values if v is not None]
    n = len(present)
    if not n:
        return {"n": 0}
    return dict(n=n, accuracy=statistics.fmean(v[0] for v in present), correct=sum(v[0] for v in present),
                cost=statistics.fmean(v[1] for v in present),
                utility=statistics.fmean(u(v[0],v[1]) for v in present),
                verifier_calls=sum(v[2] for v in present), glm_routes=sum(v[3] for v in present),
                actions=dict(Counter(v[4] for v in present)))


def lock_policy(val, u, arm, fit, bundle):
    windows = SELECTIVE_WINDOWS if arm in (SELECTIVE,HYBRID_SELECTIVE) else (None,)
    def evaluate(theta, window):
        summary = summarize([policy(r, (theta, window), u, arm, fit, bundle) for r in val], u)
        return summary["utility"], -summary["cost"], theta, (theta, window), summary
    chosen = max((evaluate(t, w) for t in THRESHOLDS for w in windows), key=lambda x:x[:3])
    return chosen[3], chosen[4]


def fixed_row(row, u, name):
    tag = {"Base": "Base", "Last-GLM-low": "last-API", "All-GLM": "all-API", "Single-GLM-low": "Single-API"}[name]
    if name in ("Last-GLM-low", "All-GLM") and not eligible(row):
        return keep(row, u)
    return observed(row, tag, u)


def lock_point(val, fit, val_bundle, u):
    locks = {arm: lock_policy(val, u, arm, fit, val_bundle) for arm in (*CORE,*ABLATIONS)}
    bandit = {}
    options = ("Base", "Last-GLM-low", "All-GLM")
    for domain in DOMAINS:
        cohort = [r for r in val if r["domain"] == domain]
        bandit[domain] = max(options, key=lambda arm: summarize([fixed_row(r,u,arm) for r in cohort],u)["utility"])
    rate = locks[HYBRID][1]["glm_routes"]/len(val)
    return locks, bandit, rate


def evaluate_point(test, fit, test_bundle, u, locked):
    locks, bandit, random_rate = locked
    values = {arm: [policy(r, cfg, u, arm, fit, test_bundle) for r in test] for arm,(cfg,_) in locks.items()}
    for arm in ("Base", "Last-GLM-low", "Single-GLM-low", "All-GLM"):
        values[arm] = [fixed_row(r, u, arm) for r in test]
    values["Domain-Bandit"] = [fixed_row(r,u,bandit[r["domain"]]) for r in test]
    values["Random Cascade"] = [
        cascade_outcome(r,u,True,0) if eligible(r) and cascade.random_score(r["id"],"graft-v3-random") < random_rate
        else keep(r,u) for r in test
    ]
    paired = {arm: {ref: paired_stats(values[arm], values[ref], u) for ref in REFERENCES if ref!=arm}
              for arm in (*CORE,*ABLATIONS)}
    sizes = {"overall": list(range(len(test))),
             **{d:[i for i,r in enumerate(test) if r["domain"]==d] for d in DOMAINS}}
    singles = [i for i,r in enumerate(values["Single-GLM-low"]) if r is not None]
    sizes["Single-GLM-matched"] = singles
    return {
        "validation_locks": {arm: {"theta": cfg[0] if math.isfinite(cfg[0]) else None, "window": cfg[1],
                                   "validation": summary} for arm,(cfg,summary) in locks.items()},
        "bandit": bandit, "random_cascade_rate": random_rate,
        "results": {group:{arm:summarize(pick(out,ids),u) for arm,out in values.items()} for group,ids in sizes.items()},
        "paired": paired,
    }


def pareto(coords):
    best_at_cost = {}
    for cost, acc in coords:
        best_at_cost[cost] = max(acc, best_at_cost.get(cost, -1.))
    efficient, best = [], -1.
    for cost, acc in sorted(best_at_cost.items()):
        if acc <= best:
            continue
        best = acc
        efficient.append((cost, acc))
    return efficient


def frontier(coords):
    """Upper convex envelope, allowing randomized mixtures of two locked policies."""
    efficient = []
    for cost, acc in pareto(coords):
        while len(efficient)>1:
            x1,y1 = efficient[-2]
            x2,y2 = efficient[-1]
            if (y2-y1)*(cost-x2) > (acc-y2)*(x2-x1):
                break
            efficient.pop()
        efficient.append((cost,acc))
    return efficient


def curve_metrics(coords, baseline_cost, ceiling, target_acc, single_cost, single_acc):
    hull = frontier(coords)
    x,y = zip(*hull, strict=True)
    points = [baseline_cost, *(v for v in x if baseline_cost < v < ceiling), ceiling]
    values = np.interp(points,x,y)
    total = math.fsum((b-a)*(y0+y1)/2
                     for a,b,y0,y1 in zip(points,points[1:],values,values[1:]))
    target_cost = float(np.interp(target_acc,y,x)) if target_acc <= y[-1]+1e-12 else None
    higher = float(np.interp(single_cost,x,y))-single_acc if single_cost is not None and single_cost >= x[0]-1e-12 else None
    return {"pareto": pareto(coords), "mixture_frontier": hull, "auacc": total,
            "normalized_auacc": total/(ceiling-baseline_cost) if ceiling>baseline_cost else None,
            "cost_to_match_last": target_cost, "accuracy_gain_at_single_cost": higher}


def frontiers(points):
    result = {}
    for kappa in KAPPAS:
        for label in sorted({p["cost_label"] for p in points if p["scheme"]=="lagrangian"}):
            work = [p for p in points if p["kappa"]==kappa and p["cost_label"]==label and p["scheme"]=="lagrangian"]
            if not work:
                continue
            result[f"k{kappa}/{label}"] = {}
            for scope in ("overall","Single-GLM-matched"):
                panels = [p["results"][scope] for p in work]
                base,last,all_,single = [panels[0][a] for a in ("Base","Last-GLM-low","All-GLM","Single-GLM-low")]
                on_single = scope == "Single-GLM-matched" and single.get("n",0)>0
                get = lambda data: (data["cost"],data["accuracy"])
                all_names=tuple(panels[0])
                summaries = {}
                for arm in (*all_names,"all evaluated arms"):
                    names = all_names if arm=="all evaluated arms" else (arm,)
                    records = [get(s[n]) for s in panels for n in names
                               if s[n].get("n",0)==base["n"] and base["n"]>0]
                    if not records:
                        continue
                    report = curve_metrics([get(base),*records],base["cost"],all_["cost"],last["accuracy"],
                                           single.get("cost") if on_single else None,
                                           single.get("accuracy") if on_single else None)
                    target=report["cost_to_match_last"]
                    report["cost_saving_at_last_accuracy"] = last["cost"]-target if target is not None else None
                    summaries[arm]=report
                result[f"k{kappa}/{label}"][scope]=summaries
    return result


def empirical_cost(train, verification, history):
    train_ids={r["id"] for r in train}
    result={}
    for role in ROLES:
        peer=[v[role] for tid,v in verification.items() if tid in train_ids and "elapsed_s" in v[role]]
        baseline=[r for r in history if r["task_id"] in train_ids and r["worker"]==role and r.get("arm") in ("base","pure")
                  and isinstance(r.get("seconds"),(float,int)) and r["seconds"]>0]
        tokens=[r["prompt_tokens"]+r["completion_tokens"] for r in baseline
                if isinstance(r.get("prompt_tokens"),int) and isinstance(r.get("completion_tokens"),int)]
        if not peer or not baseline or not tokens:
            continue
        prefill=[r["prefill_s"] for r in peer if r["prefill_s"] is not None]
        result[str(role)]={"verify_n":len(peer),"historical_local_n":len(baseline),
                           "median_verify_rtt_s":statistics.median(r["elapsed_s"] for r in peer),
                           "median_verify_prefill_s":statistics.median(prefill) if prefill else None,
                           "median_local_rtt_s":statistics.median(r["seconds"] for r in baseline),
                           "token_ratio":statistics.median(r["prompt_tokens"]+1 for r in peer)/statistics.median(tokens)}
    for row in result.values():
        row["rtt_ratio"]=row["median_verify_rtt_s"]/row["median_local_rtt_s"]
    return {"by_worker":result,"empirical_c":statistics.median(r["rtt_ratio"] for r in result.values()) if result else None}


def run_seed(partition, prepared, vectors, telemetry, verification, timings):
    train,val,test=partition.train,partition.val,partition.test
    fit=train_models(train,prepared,vectors,telemetry)
    vb=frozen_prediction(val,prepared,vectors,telemetry,fit)
    costs=empirical_cost(train,verification,timings)
    cs={str(c):c for c in VERIFY_COSTS}
    if costs["empirical_c"] is not None:
        cs["empirical_rtt"]=costs["empirical_c"]
    configs=[
        (dict(scheme="lagrangian", kappa=k, cost_label=label, c_verify=c, **{"lambda":lam}),Utility(k,c,lam=lam))
        for k in KAPPAS for label,c in cs.items() for lam in LAMBDAS
    ] + [
        (dict(scheme="old", kappa=k, cost_label=label, c_verify=c,alpha=a),Utility(k,c,alpha=a))
        for a,k in OLD_POINTS for label,c in cs.items()
    ]
    locks=[lock_point(val,fit,vb,u) for _,u in configs]
    tb=frozen_prediction(test,prepared,vectors,telemetry,fit)
    points=[{**meta,**evaluate_point(test,fit,tb,u,lock)} for (meta,u),lock in zip(configs,locks,strict=True)]
    test_valid=[r for r in test if eligible(r)]
    test_y=[r["arms"]["Base"]["correct"] for r in test_valid]
    checks={name:cascade.metric(test_y,[tb[0][r["id"]]["det"][name] for r in test_valid]) for name in OBSERVERS}
    return {"points":points,"frontiers":frontiers(points),"empirical_verify_cost":costs,
            "execution_detector":{"train_oof":fit["detector_train_oof"],"test":checks},
            "capability_train_oof":fit["capability_audit"],"training_n":len(train),
            "eligible_training_n":fit["effective_train_n"],
            "partition_ids_sha":{name:digest(canonical([r["id"] for r in rows]))
                                 for name,rows in vars(partition).items()}}


def read_verification(rows, cache_path):
    cache=Cache(cache_path,readonly=True).all()
    index=json.loads((cache_path.parent/"peer-verify-index.json").read_bytes())
    expected_sha={f"{name}.json":EXPECTED[f"{name}.json"] for name in SPLITS}
    if index["protocol"]!=PROTOCOL or index["source_sha"]!=expected_sha:
        raise ValueError("Peer verification index and historical inputs do not match")
    result={}
    for row in rows:
        if eligible(row):
            item=index["rows"][row["id"]]
            if item["answering_worker"]!=row["arms"]["Base"]["route"][-1]:
                raise ValueError("Peer record answer author mismatch")
            records={}
            for role in ROLES:
                role_id=str(role)
                original=make_query(row,role)[0]
                key=item["keys"][role_id]
                record=cache[key]
                if (item["original_keys"][role_id]!=original or record.get("original_key")!=original
                        or record.get("protocol")!=PROTOCOL or record.get("worker")!=role
                        or type(record.get("truncated")) is not bool):
                    raise ValueError("Peer record does not match the frozen verification request")
                records[role]=record
            result[row["id"]]=records
    return result


def moments(values):
    present = [x for x in values if x is not None]
    if not present:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(present), "mean": statistics.fmean(present),
            "sd": statistics.stdev(present) if len(present)>1 else 0.}


def point_id(point):
    slope = point["lambda"] if point["scheme"]=="lagrangian" else point["alpha"]
    return f"{point['scheme']}/{slope:g}/k{point['kappa']}/{point['cost_label']}"


def aggregate(results):
    points = {}
    for run in results:
        for point in run["points"]:
            points.setdefault(point_id(point),[]).append(point)
    summary = {}
    for key, runs in points.items():
        paired = {}
        for arm, refs in runs[0]["paired"].items():
            paired[arm] = {}
            for ref in refs:
                data = [p["paired"][arm][ref] for p in runs]
                paired[arm][ref] = {
                    metric: moments([d.get(metric) for d in data])
                    for metric in ("mean_delta","accuracy_delta","cost_saved","n")
                }
                paired[arm][ref]["passes"] = sum(d["passed"] for d in data)
                paired[arm][ref]["wins"] = sum((d["mean_delta"] or 0.) > 1e-12 for d in data)
                paired[arm][ref]["losses"] = sum((d["mean_delta"] or 0.) < -1e-12 for d in data)
        scores = {}
        for scope, data in runs[0]["results"].items():
            scores[scope] = {
                arm: {metric:moments([p["results"][scope][arm].get(metric) for p in runs])
                      for metric in ("n","accuracy","cost","utility","verifier_calls","glm_routes")}
                for arm in data
            }
        summary[key] = {"scores":scores,"paired":paired,"seeds_n":len(runs)}
    curve_points = {}
    for run in results:
        for key, scopes in run["frontiers"].items():
            for scope, strategies in scopes.items():
                for arm, curve in strategies.items():
                    curve_points.setdefault((key,scope,arm),[]).append(curve)
    curves = [{"point":key,"scope":scope,"arm":arm,
               **{metric:moments([p.get(metric) for p in runs]) for metric in (
                   "auacc","normalized_auacc","cost_saving_at_last_accuracy","accuracy_gain_at_single_cost")}}
              for (key,scope,arm),runs in curve_points.items()]
    detectors = {split:{arm:{metric:moments([r["execution_detector"][split][arm][metric] for r in results])
                            for metric in ("n","brier","auroc","ece","tpr_at_fpr_20")}
                       for arm in OBSERVERS} for split in ("train_oof","test")}
    return {"points":summary,"curves":curves,"execution_detector":detectors,
            "sampling_scope":"Five domain-stratified re-splits overlap across seeds; summaries are descriptive."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","peer-cache","reference-calls","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    isolation=require_isolated_cpu()
    rows,telemetry=load_panel(args.source)
    out=args.out.resolve()
    input_dirs=(args.source.resolve(),args.peer_cache.resolve().parent,args.reference_calls.resolve().parent)
    if any(out==p or p in out.parents for p in input_dirs):
        raise ValueError("Result directory must be independent of inputs")
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError("Use a fresh output directory")
    timings=[json.loads(line) for line in args.reference_calls.read_bytes().splitlines()]
    verification=read_verification(rows,args.peer_cache)
    encoder=FrozenEncoder(MODEL)
    if encoder.fingerprint!=ENCODER_HASH:
        raise ValueError("Frozen encoder revision changed")
    vectors=dict(zip((row["id"] for row in rows),hybrid.embed(rows,encoder),strict=True))
    prepared=records(rows,vectors,telemetry,verification)
    summaries = []
    for seed in SEEDS:
        result=run_seed(stratify(rows,seed),prepared,vectors,telemetry,verification,timings)
        write(out/f"seed-{seed}.json",{"seed":seed,**result})
        summaries.append(result)
        print(f"Seed {seed} complete", flush=True)
    write(out/"aggregate.json",aggregate(summaries))
    write(out/"run.json", {"seeds":SEEDS,"input_rows":len(rows),"source":args.source.name,"isolation":isolation,
                          "peer_cache_sha256":hashlib.sha256(args.peer_cache.read_bytes()).hexdigest(),
                          "reference_call_sha256":hashlib.sha256(args.reference_calls.read_bytes()).hexdigest(),
                          "paid_api_requests":0,"local_worker_requests":0})


if __name__=="__main__":
    main()
