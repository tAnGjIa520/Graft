"""Lock prospective policies from adaptation only, then evaluate the signed blind panel offline."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
import inspect
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics as st

import numpy as np

from build_prospective_panel import (ADAPT, BLIND, DOMAINS, LOCK_VERSION, canonical, check_bytes, digest,
                                    read_manifest, read_split, require, verify_lock, write)
from collect_prospective_commercial import MODELS, PROTOCOL, STRONG, TRAP, base_bundle, config
import eval_deorch_baseline as deorch
import eval_graft_v3_iid as v3
import cache_replay
import collect_peer_verify as peer
import multi_graft as legacy
from fugu_ultra_repro.graft.certify import betting_sequential_certify
from scipy.stats import binomtest

LAMBDAS = (0., .002, .005, .01, .015, .02, .03)
VERIFY = ("0", "empirical_rtt", "0.1", "0.2")
THETA = (0., .005, .01, .02, .04, .06, .10, None)
WINDOWS = ((.35, .65), (.25, .75), (.15, .85))
MAX_STEPS = 5
TOKEN_CAP = 6144
PRIMARY_LAMBDA = .01
S4_LAMBDAS = (.005, .01)
BASE = "Base"
STATIC = "Static Pre-Exec"
V2 = ("v2.0-Multi", "v2.2b")
GRAFT = ("Graft v3-Multi (Cascade)", "Graft v3-Multi (Hybrid)", "Graft v3-Multi (Selective-Verify)")
GRAFT_CERTIFIED = "Graft v3-Multi (Certified)"
GRAFT_SHADOW = "Graft v3-Multi (Certified Shadow-then-Promote)"
DEORCH = ("DeOrch-Multi (Static)", "DeOrch-Multi (Tuned)", "DeOrch-Multi (Cost-Aware)",
          "DeOrch-Multi (Cost-Aware Tuned)", "DeOrch-Multi (Online-TS Test)",
          "DeOrch-Multi (Online-TS Val-Frozen)", "DeOrch-Multi (Online-TS Test Cost-Aware)",
          "DeOrch-Multi (Online-TS Val-Frozen Cost-Aware)")
CASES = {"S1": STRONG, "S2": (TRAP,), "S3": (*STRONG, TRAP),
         "S4-R1": STRONG[:1], "S4-R2": (*STRONG[:1], TRAP), "S4-R3": (*STRONG, TRAP)}
PRICE_GRADES = dict(zip((*STRONG, TRAP), (4., 10., 15., 1.)))
ROLES = (0, 1, 2)
KEEP = ("keep", "", 0)
LEGACY_ROLE = dict(zip((*STRONG, TRAP), range(3, 7)))


def pure(obj):
    if isinstance(obj, dict):
        return {str(k):pure(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [pure(i) for i in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def safe_file(root, *parts):
    p = root
    require(not p.is_symlink(), "Input root is a symlink")
    for name in parts:
        p = p / name
        require(not p.is_symlink(), "Indirect input path")
    return p


def source_fingerprint():
    modules = (v3, v3.cascade, v3.hybrid, legacy, deorch, peer, cache_replay)
    own = [Path(__file__).with_name(n) for n in ("build_prospective_panel.py", "collect_prospective_base.py",
                                                "collect_prospective_commercial.py")]
    return {p.name:digest(p.read_bytes()) for p in (Path(__file__), *own,
            Path(inspect.getfile(betting_sequential_certify)), *(Path(m.__file__) for m in modules))}


def read_inputs(panel, base_root, commercial_root, split, seal, *, lock_path=None, lock_sha=None):
    keys = {"lock_path":lock_path, "lock_sha":lock_sha}
    tasks = read_split(panel, split, **keys)
    stage = "sealed" if split == BLIND else "adaptation"
    local, local_sha = base_bundle(base_root, split, seal)
    require(len(local["rows"]) == len(tasks), "Base row count changed")
    rows, features, peers = [], {}, {}
    for task, bundle in zip(tasks, local["rows"], strict=True):
        row = bundle["row"]
        task_id = row["id"]
        require((task["id"], task["domain"], task["question"]) == (task_id,row["domain"],row["question"]),
                "Base row identity mismatch")
        result = row["arms"]["Base"]
        require(len(result["calls"]) <= MAX_STEPS and all(w in ROLES for w in result["calls"])
                and result["correct"] in (0, 1), "Base result outside signed policy action bounds")
        row["specialists"] = {}
        if split == BLIND:
            row["s4_round"] = task["s4_round"]
        features[task_id] = bundle["features"]["tier1_plus_2"]
        peers[task_id] = {int(role):value for role,value in bundle["peers"].items()}
        if v3.eligible(row):
            require(set(peers[task_id]) == set(ROLES) and all(
                value["original_key"] == peer.make_query(row,role)[0] and
                value["context_status"] in ("ok","unfit","server_rejected")
                for role,value in peers[task_id].items()), "Peer verification does not match the cached answer")
        else:
            require(not peers[task_id], "Invalid Base plans cannot have verifier evidence")
        rows.append(row)

    signatures = {"base":local_sha}
    coverage = {}
    for model in MODELS:
        path = safe_file(commercial_root, stage, split, model, "results.json")
        data = path.read_bytes()
        signatures[model] = digest(data)
        commercial = json.loads(data)
        require((commercial["protocol"], commercial["model"], commercial["split"], commercial["manifest_sha256"],
                 commercial["base_results_sha256"], commercial["requested_model"], commercial["reasoning_effort"],
                 commercial["concurrency"]) == (PROTOCOL,model,split,seal,local_sha,MODELS[model].served,"low",
                                                MODELS[model].concurrency), "Commercial receipt contract changed")
        require(commercial["http_attempts"] <= config(model, split), "Commercial HTTP cap exceeded")
        replies = {(r["id"],r["kind"]):r["result"] for r in commercial["rows"]}
        require(len(replies) == len(commercial["rows"]), "Duplicate paid reply entry")
        expected = {(r["id"], "last") for r in rows if v3.eligible(r)}
        if split == BLIND:
            expected.update((r["id"], "single") for r in rows)
        require(set(replies) == expected, "Paid receipt does not enumerate all signed routes")
        for row in rows:
            chosen = {kind:replies.get((row["id"],kind)) for kind in ("last","single")}
            require(all(value is None or (value["correct"] in (0,1) and
                        value.get("model_returned") in (MODELS[model].served, None)) for value in chosen.values()),
                    "Unknown reward or substituted commercial model")
            row["specialists"][model] = chosen
        coverage[model] = {"intended":len(expected), "available":sum(v is not None for v in replies.values()),
                           "http_attempts":commercial["http_attempts"]}
    return rows, features, peers, signatures, coverage


def encode_rows(rows):
    encoder = v3.FrozenEncoder(v3.MODEL)
    require(encoder.fingerprint == v3.ENCODER_HASH, "Frozen MiniLM revision differs")
    vectors = dict(zip((r["id"] for r in rows), v3.hybrid.embed(rows,encoder), strict=True))
    return vectors, encoder.fingerprint


def freeze_object(stack, heads):
    return {"stack":asdict(stack), "heads":{k:asdict(v) for k,v in heads.items()}}


def restore(obj):
    first = obj["stack"]["first"]
    stage = v3.FirstStage(v3.Binary(**first["p0"]), v3.Binary(**first["pm"]), v3.Binary(**first["tier"]),
                          {int(r):v for r,v in first["workers"].items()}, np.asarray(first["centers"]))
    stack = v3.DetectorStack(stage, {n:v3.Binary(**m) for n,m in obj["stack"]["observers"].items()})
    heads = {n:v3.Capability(v3.Binary(**h["joint"]), tuple(v3.Binary(**m) for m in h["conditional"]),
                            h["selected"]) for n,h in obj["heads"].items()}
    return stack, heads


def fit_graft(train, items):
    active = [row for row in train if v3.eligible(row)]
    require(len(active) >= 30, "Too few valid Base training plans")
    output = {}
    for name in MODELS:
        rows = [r for r in active if r["specialists"][name]["last"] is not None]
        require(len(rows) >= 30, f"Insufficient labeled training coverage for {name}")
        y0 = np.array([r["arms"]["Base"]["correct"] for r in rows])
        ye = np.array([r["specialists"][name]["last"]["correct"] for r in rows])
        require(np.unique(y0).size == 2, "Expert complete-case subset lacks both Base outcomes")
        fit = v3.CrossFit([items[r["id"]] for r in rows], y0, ye, v3.hybrid.split_folds(y0))
        stack, heads, oof, expert_oof, audit = fit.train()
        output[name] = {**freeze_object(stack, heads), "audit":audit, "training_n":len(rows),
                        "oof_ids":[r["id"] for r in rows],
                        "oof_pre":oof["pre"], "oof_det":{k:oof[k] for k in v3.OBSERVERS},
                        "oof_expert":expert_oof}
    return pure(output)


def predict_graft(rows, items, fit):
    valid = [r for r in rows if v3.eligible(r)]
    x = [items[r["id"]] for r in valid]
    output = {r["id"]:{} for r in valid}
    if not valid:
        return output
    for name, model in fit.items():
        stack, heads = restore(model)
        state = stack.predict(x)
        by_detector = {det:head.predict(v3.capability_features(x,state,det),
                                        np.array([r["det"][det] for r in state])) for det,head in heads.items()}
        for i,row in enumerate(valid):
            output[row["id"]][name] = {"pre":state[i]["pre"], "expert_pre":state[i]["glm_pre"],
                                      "det":state[i]["det"], "expert":{k:float(v[i]) for k,v in by_detector.items()}}
    return output


def legacy_rows(rows):
    return [{**r, "arms":{**r["arms"],"last-API":{"state":"cache_missing"}},
             "specialists":{str(LEGACY_ROLE[k]):v for k,v in r["specialists"].items()}} for r in rows]


def legacy_features(rows, vectors, representation, pca, telemetry):
    native = legacy.pre_records(rows, np.stack([vectors[r["id"]] for r in rows]), representation, pca)
    two, three = v3.cascade.TIERS[1:3]
    return native, {two:telemetry, three:{tid:{**features,"verifier_available":0}
                                         for tid,features in telemetry.items()}}


def fit_legacy(rows, vectors, telemetry):
    paired = [r for r in rows if v3.eligible(r) and all(r["specialists"][m]["last"] is not None for m in MODELS)]
    require(len(paired) >= 30, "Insufficient common training rows for locked legacy comparators")
    native = legacy_rows(paired)
    x = np.stack([vectors[r["id"]] for r in rows])
    rep = legacy.fit_representation(rows,x,split="graft_train")
    pca = v3.hybrid.fit_pca(rows,x,split="graft_train")
    features, t = legacy_features(native,vectors,rep,pca,telemetry)
    old = v3.cascade.fit_cv([telemetry[r["id"]] for r in paired],
                            np.array([r["arms"]["Base"]["correct"] for r in paired]))
    return pure({"representation":rep,"pca":pca,"legacy_detector":old,
                 "model":legacy.fit_models(native,features,t),"training_n":len(paired)})


def predict_legacy(rows, vectors, telemetry, lock):
    native = legacy_rows(rows)
    features,t = legacy_features(native,vectors,lock["representation"],lock["pca"],telemetry)
    return legacy.predict(native,features,t,lock["model"],
                          {"models":{v3.cascade.TIERS[1]:lock["legacy_detector"]}})


def empirical_verify(train, peers):
    history = [{"task_id":r["id"],"worker":role,"arm":"base","seconds":a.get("elapsed_s"),
                "prompt_tokens":(a["usage"] or {}).get("prompt_tokens"),
                "completion_tokens":(a["usage"] or {}).get("completion_tokens")}
               for r in train for role,a in zip(r["arms"]["Base"]["calls"],r["arms"]["Base"]["answers"],strict=True)]
    data = v3.empirical_cost(train, {k: v for k, v in peers.items() if v}, history)
    require(data["empirical_c"] is not None, "No measured verifier/local RTT ratio")
    return data


def tokens(reply):
    usage = (reply.get("usage") or {}).get("completion_tokens")
    if usage is None and reply.get("http_status") == 400 and reply.get("finish_reason") == "content_filter":
        return 0
    if type(usage) is not int:
        return None
    require(0 <= usage <= TOKEN_CAP, "Observed output tokens exceed locked physical cap")
    return usage


def expected_tokens(train):
    local = {str(role):[] for role in ROLES}
    experts = {name:[] for name in MODELS}
    for row in train:
        base = row["arms"]["Base"]
        for role,reply in zip(base["calls"],base["answers"],strict=True):
            if tokens(reply) is not None:
                local[str(role)].append(tokens(reply))
        for name,values in experts.items():
            reply = row["specialists"][name]["last"]
            if reply is not None and tokens(reply) is not None:
                values.append(tokens(reply))
    require(all(local.values()) and all(experts.values()), "Token-weighted routing needs observed train usage for each worker")
    return {role:st.median(vals) for role,vals in {**local,**experts}.items()}


@dataclass(frozen=True)
class Price:
    key: str
    lam: float
    verify: float
    fixed: dict
    tariffs: dict
    expected: dict

    def local(self, role, reply=None):
        if not self.tariffs:
            return 1.
        n = self.expected[str(role)] if reply is None else tokens(reply)
        return None if n is None else self.tariffs[str(role)]*n

    def expert(self, name, reply=None):
        if not self.tariffs:
            return self.fixed[name]
        n = self.expected[name] if reply is None else tokens(reply)
        return None if n is None else self.tariffs[name]*n

    def cost(self, row, action, *, estimate=False):
        mode, expert, checks = action
        base = row["arms"]["Base"]
        n = len(base["calls"])-(mode=="bypass")
        chain = list(zip(base["calls"][:n],base["answers"][:n],strict=True))
        local = [] if mode=="single" else [self.local(r,None if estimate else a) for r,a in chain]
        if expert:
            event = row["specialists"][expert]["single" if mode=="single" else "last"]
            local.append(self.expert(expert,None if estimate else event))
        return None if None in local else math.fsum(local)+checks*self.verify

    def u(self, accuracy, cost):
        return accuracy-self.lam*cost


def realized(row, action, price):
    mode, expert, checks = action
    if expert:
        observed = row["specialists"][expert]["single" if mode=="single" else "last"]
        if observed is None:
            return None
    else:
        observed = row["arms"]["Base"]
    cost = price.cost(row,action)
    return {"correct":int(observed["correct"]),"cost":cost,"action":action,
            "utility":float(observed["correct"]) if price.lam==0. else
            None if cost is None else price.u(observed["correct"],cost)}


def prices(tariffs, expected, empirical):
    require(set(tariffs) == {*map(str,ROLES), *MODELS} and all(
        type(v) in (int,float) and v>0 and math.isfinite(v) for v in tariffs.values()),
        "Specify a positive output-token cost per worker, in local-generation-equivalent units")
    for family, fixed, live in (("heterogeneous",PRICE_GRADES,{}),
                                ("equal",{**dict.fromkeys(STRONG,5.),TRAP:1.},{}),
                                ("token",PRICE_GRADES,tariffs)):
        for label, lam in product(VERIFY,LAMBDAS):
            v = empirical if label=="empirical_rtt" else float(label)
            yield Price(f"{family}/{label}/{lam:g}",lam,v,fixed,live,expected)


def prices_for_lock(tariffs, expected, empirical):
    out = {"S1":list(prices(tariffs,expected,empirical))}
    for scenario in ("S2","S3"):
        out[scenario] = [Price(f"{scenario}/trap-{k}",PRIMARY_LAMBDA,empirical,
                               {**PRICE_GRADES,TRAP:float(k)}, {},expected) for k in (1,4)]
    for scenario in ("S4-R1","S4-R2","S4-R3"):
        out[scenario] = [Price(f"S4/heterogeneous/empirical_rtt/{lam:g}",lam,empirical,
                               PRICE_GRADES,{},expected) for lam in S4_LAMBDAS]
    return out


class MultiMatcher:
    """The existing density kernel with a separate observed denominator per action."""
    def __init__(self, training):
        vectors, scores = training
        y = np.asarray(scores)
        self.mask = y >= 0
        require(self.mask.any(axis=0).all(), "Matcher needs observed probes for every action")
        self.y = y.clip(0,1)
        seed = deorch.Matcher(vectors,np.zeros((len(vectors),2),dtype=int))
        self.probes, self.rho = seed.probes, seed.rho
        self.centroid = ((self.y*self.rho[:,None]).T @ self.probes)/(self.mask.T @ self.rho)[:,None]

    def project(self, vectors, h):
        x = deorch.unit_rows(vectors)
        cosine = np.clip(x @ self.probes.T, -1.,1.)
        l = (cosine-1.)/h+np.log(self.rho)
        # Per-action log normalization stays stable even if the nearest probe lacks that arm.
        z = np.where(self.mask[None,:,:],l[:,:,None],-np.inf)
        w = np.exp(z-np.max(z,axis=1,keepdims=True))
        scores = (w*self.y[None,:,:]).sum(axis=1)/w.sum(axis=1)
        return scores,x[:,None,:]*self.centroid[None,:,:]


def expert_labels(rows, roster):
    values = []
    for row in rows:
        base = row["arms"]["Base"]["correct"]
        cached = [row["specialists"][m]["last"] for m in roster]
        values.append([base,*(base if not v3.eligible(row) else -1 if r is None else r["correct"] for r in cached)])
    return values


def ts_actions(scores, phis, allowed, costs, posterior, rng, reveal=None):
    actions = []
    for i,(score,x) in enumerate(zip(scores,phis,strict=True)):
        # Exact projection of the shared Gaussian on the actions for this prompt.
        cv = x @ posterior.covariance @ x.T
        variance, directions = np.linalg.eigh((cv+cv.T)/2.)
        require(float(variance.min()) >= -1e-10, "Non-PSD projected Thompson covariance")
        offsets = x @ posterior.mean + directions @ (np.sqrt(np.maximum(0.,variance))*rng.standard_normal(len(score)))
        arm = int(np.argmax(np.where(allowed[i],score+offsets-costs[i],-np.inf)))
        actions.append(arm)
        if reveal is not None:
            reward = reveal(i,arm)
            if reward is not None:
                require(reward in (0,1),"TS received an invalid selected reward")
                posterior.update(x[arm],reward-score[arm])
    return actions


def matchup(rows, vectors, roster):
    return ([vectors[r["id"]] for r in rows],expert_labels(rows,roster))


def verify_ok(peers, row):
    author = row["arms"]["Base"]["route"][-1]
    records = peers[row["id"]]
    return all(records[role]["context_status"]=="ok" for role in ROLES if role!=author)


def entrymode(variant):
    return ("cascade", "hybrid", "selective")[GRAFT.index(variant)]


class PolicyData:
    def __init__(self, rows, features, peers, vectors, models):
        items = v3.records(rows,vectors,{v3.cascade.TIERS[1]:features},peers)
        self.rows, self.peers, self.vectors = rows, peers, vectors
        self.graft = predict_graft(rows,items,models["graft"])
        self.old = predict_legacy(rows,vectors,features,models["legacy"])
        self.models = models
        self._oof = {}

    def future(self, roster):
        if roster not in self._oof:
            data = self.models["graft"]
            train = [{k:i for i,k in enumerate(data[name]["oof_ids"])} for name in roster]
            shared = sorted(set(train[0]).intersection(*train[1:]))
            require(len(shared)>=20,"Insufficient aligned OOF cases for Hybrid")
            ix = [np.array([map_[k] for k in shared]) for map_ in train]
            p0 = np.mean([np.asarray(data[n]["oof_pre"])[i] for n,i in zip(roster,ix,strict=True)],axis=0)
            gap = np.stack([np.asarray(data[n]["oof_expert"][v3.FUSION])[i] -
                            np.asarray(data[n]["oof_det"][v3.FUSION])[i] for n,i in zip(roster,ix,strict=True)],axis=1)
            self._oof[roster] = (p0,gap)
        return self._oof[roster]


def graft_route(row,data,roster,price,variant,theta,window=None):
    if not v3.eligible(row) or theta is None:
        return KEEP
    key = row["id"]
    z = data.graft[key]
    kind = entrymode(variant)
    p0 = st.fmean(z[name]["pre"] for name in roster)
    tier = st.fmean(z[name]["det"][v3.TIER] for name in roster)
    available = verify_ok(data.peers,row)
    check = 2 if available and (kind != "selective" or window[0]<=tier<=window[1]) else 0
    detector = v3.FUSION if check else v3.TIER
    expert_prices = np.array([price.expert(n) for n in roster])
    if kind == "hybrid":
        bypass = {n: z[n]["expert_pre"]-p0 - price.lam*(c-price.local(row["arms"]["Base"]["calls"][-1])) - theta
                  for n,c in zip(roster,expert_prices,strict=True)}
        p_train,gap = data.future(roster)
        near = np.argsort(np.abs(p_train-p0),kind="stable")[:48]
        cascade_gain = float(np.maximum(0.,np.max(gap[near]-price.lam*expert_prices-theta,axis=1)).mean()
                             - 2*price.lam*price.verify)
        pick = max(roster,key=bypass.get)
        if bypass[pick] > max(0.,cascade_gain):
            return ("bypass",pick,0)
        if cascade_gain <= 0.:
            return KEEP
    gains = {n:z[n]["expert"][detector]-z[n]["det"][detector]-price.lam*c-theta
             for n,c in zip(roster,expert_prices,strict=True)}
    best = max(roster,key=gains.get)
    return ("cascade",best,check) if gains[best]>0 else ("keep","",check)


def old_route(row,data,roster,price,variant,theta):
    if not v3.eligible(row) or theta is None:
        return KEEP
    pred = data.old[row["id"]]
    costs = {LEGACY_ROLE[name]:price.expert(name) for name in roster}
    slope = price.lam*5*max(1.,*costs.values())
    alpha = slope/(1.+slope)
    point = legacy.Point(price.key,alpha,costs)
    ordered = sorted(costs)
    inverse = {role:name for name,role in LEGACY_ROLE.items()}
    t = theta/(1+slope)
    policy = "Static Pre-Exec Multi-Graft" if variant == STATIC else variant
    action, role = legacy.choose_pre(pred,point,t,data.models["legacy"]["model"]["tables"],policy)
    if action != "CASCADE":
        return ("bypass",inverse[role],0) if role else KEEP
    src = [pred["experts"][m] for m in ordered]
    score = pred["legacy"] if variant==V2[0] else pred["plain"]
    if variant==V2[0]:
        rescue,harm = np.asarray([p["bucket"] for p in src]).T
    else:
        rescue,harm = ([e[key] for e in src] for key in ("rescue","harm"))
    use,_,_ = legacy.choose_runtime(score,pred["steps"],rescue,harm,point,t)
    return ("cascade",inverse[int(use)],0) if use else KEEP


def last_action(row, expert):
    return ("bypass",expert,0) if v3.eligible(row) and expert else KEEP


def deorch_inputs(data,roster,price):
    mask = np.array([[True,*[v3.eligible(r)]*len(roster)] for r in data.rows],dtype=bool)
    actions = [[KEEP,*(last_action(r,m) for m in roster)] for r in data.rows]
    fees = np.array([[price.cost(r,a,estimate=True) for a in choices]
                     for r,choices in zip(data.rows,actions,strict=True)])*price.lam
    return actions,mask,fees


def vector_list(data):
    return [data.vectors[r["id"]] for r in data.rows]


def k_actions(data,roster,price,matcher,h,cost_aware):
    choices,valid,fees = deorch_inputs(data,roster,price)
    k,_ = matcher.project(vector_list(data),h)
    ind = np.argmax(np.where(valid,k-fees if cost_aware else k,-np.inf),axis=1)
    return [a[i] for a,i in zip(choices,ind,strict=True)]


def selected_reward(row, roster, arm):
    if arm==0 or not v3.eligible(row):
        return row["arms"]["Base"]["correct"]
    value = row["specialists"][roster[arm-1]]["last"]
    return None if value is None else value["correct"]


def online_routes(data,roster,price,matcher,validation,cost_aware,frozen):
    choices,valid,fees = deorch_inputs(data,roster,price)
    k,x = matcher.project(vector_list(data),deorch.DEFAULT_H_REL)
    posterior = deorch.Posterior(x.shape[-1])
    rng = np.random.default_rng(71231)
    reveal = lambda i,a:selected_reward(data.rows[i],roster,a)
    if frozen:
        vx, outcomes, allowed, estimated_costs = validation
        q,f = matcher.project(vx,deorch.DEFAULT_H_REL)
        cs = np.array(estimated_costs)*price.lam if cost_aware else np.zeros_like(q)
        ts_actions(q,f,np.asarray(allowed),cs,posterior,rng,
                   lambda i,a:None if outcomes[i][a]<0 else outcomes[i][a])
        reveal = None
    idx = ts_actions(k,x,valid,fees if cost_aware else np.zeros_like(k),posterior,rng,reveal)
    return [a[i] for a,i in zip(choices,idx,strict=True)]


def summary(values, price):
    available = [v for v in values if v is not None]
    costs = [v["cost"] for v in available if v["cost"] is not None]
    utility = [v["utility"] for v in available if v["utility"] is not None]
    n = len(available)
    return {"intended_n":len(values),"n":n,"cost_n":len(costs),
            "correct":sum(v["correct"] for v in available),
            "accuracy":st.fmean(v["correct"] for v in available) if n else None,
            "cost":st.fmean(costs) if costs else None,
            "utility":st.fmean(utility) if utility else None,
            "actions":dict(Counter(v["action"][0] for v in available)),
            "trap_calls":sum(v["action"][1]==TRAP for v in available),
            "trap_rate":sum(v["action"][1]==TRAP for v in available)/n if n else None}


def realizations(data, actions, price):
    return [realized(r,a,price) for r,a in zip(data.rows,actions,strict=True)]


def matching_score(data, actions, price):
    values = realizations(data,actions,price)
    baseline = [realized(row,KEEP,price) for row in data.rows]
    base_scale = base_bound(price)
    # Route failures are pessimistic during validation. They stay missing in blind reporting.
    return st.fmean(0. if action==KEEP else
                    (v["utility"]-b["utility"]) if v is not None and v["utility"] is not None
                    and b["utility"] is not None else -1.-price.lam*base_scale
                    for v,b,action in zip(values,baseline,actions,strict=True))


def base_bound(price):
    if not price.tariffs:
        return MAX_STEPS+max(price.fixed.values())+3*price.verify
    return TOKEN_CAP*(MAX_STEPS*max(price.tariffs[str(w)] for w in ROLES)
                      +max(price.tariffs[name] for name in MODELS))+3*price.verify


def possible(roster, style):
    if style == "base":
        return (KEEP,)
    if style == "single":
        return tuple(("single",n,0) for n in roster)
    if style == "last":
        return (KEEP, *(("bypass",n,0) for n in roster))
    verify = (0,2) if style in ("graft-cascade","graft-hybrid") else (0,)
    actions = tuple(("keep","",c) for c in verify)
    actions += tuple(("cascade",n,c) for n in roster for c in verify)
    if style in ("graft-hybrid","old-hybrid"):
        actions += tuple(("bypass",n,0) for n in roster)
    return actions


def offsets(price, steps, action):
    mode, expert, checks = action
    constant = checks*price.verify
    local_steps = 0 if mode=="single" else steps-(mode=="bypass")
    if not price.tariffs:
        return constant+local_steps+(price.fixed[expert] if expert else 0.), {}
    vars_ = {}
    local = max(price.tariffs[str(role)] for role in ROLES)*TOKEN_CAP
    if local_steps:
        prefix = min(local_steps,max(0,steps-1))
        if prefix:
            vars_["prefix"] = local*prefix
        if local_steps>prefix:
            vars_["final"] = local
    if expert:
        reply = "single" if mode=="single" else "last"
        cap = MODELS[expert].max_tokens("taco")
        vars_[f"{reply}/{expert}"] = cap*price.tariffs[expert]
    return constant, vars_


def max_pair_gap(price, left, right):
    """Pre-outcome bound with cancellation of shared local steps and expert replies."""
    best = 0.
    for steps in range(MAX_STEPS+1):
        permitted = lambda a: steps>0 or (a[0] in ("keep","single") and a[2]==0)
        for a,b in product(filter(permitted,left),filter(permitted,right)):
            ca, aa = offsets(price,steps,a)
            cb, bb = offsets(price,steps,b)
            lo = hi = ca-cb
            for key in aa.keys() | bb.keys():
                change = aa.get(key,0.)-bb.get(key,0.)
                lo += min(0.,change)
                hi += max(0.,change)
            best = max(best,abs(lo),abs(hi))
    return best


def paired_evidence(left, right, price, left_space, right_space, *, delta=.05):
    max_gap = max_pair_gap(price,left_space,right_space)
    span = 1.+price.lam*max_gap
    observed, diffs = [], []
    two = Counter()
    for a,b in zip(left,right,strict=True):
        if a is not None and b is not None:
            two[a["correct"],b["correct"]] += 1
        if a is None or b is None or a["utility"] is None or b["utility"] is None:
            diffs.append(-1.)
            continue
        if a["cost"] is not None and b["cost"] is not None:
            require(abs(a["cost"]-b["cost"])<=max_gap+1e-8,"Observed paired cost exceeds the frozen bound")
        effect = a["utility"]-b["utility"]
        require(abs(effect)<=span+1e-8,"Observed paired utility exceeds the frozen bound")
        observed.append(effect)
        diffs.append(float(np.clip(effect/span,-1.,1.)))
    require(bool(diffs), "A paired certificate needs at least one intended question")
    cs = betting_sequential_certify(diffs,delta=delta)
    now = sum(two.values())
    only_left,only_right = two[1,0],two[0,1]
    return {"certificate":cs,"delta":delta,"span":span,"max_pair_cost_gap":max_gap,
            "cs_final_lower_utility":None if cs["final_lb"] is None else cs["final_lb"]*span,
            "intended_n":len(diffs),"utility_pairs":len(observed),"accuracy_pairs":now,
            "utility_delta":st.fmean(observed) if observed else None,
            "utility_regression_rate":sum(d<0 for d in observed)/len(observed) if observed else None,
            "accuracy_harm_rate":only_right/now if now else None,
            "mcnemar": {"left_only":only_left,"right_only":only_right,
                        "pvalue":binomtest(only_left,only_left+only_right).pvalue if only_left+only_right else 1.}}


def subset(data, indices):
    out = object.__new__(PolicyData)
    out.__dict__ = {**data.__dict__, "rows":[data.rows[i] for i in indices]}
    return out


def decisions(data, roster, price, name, theta, window=None):
    if name in GRAFT:
        return [graft_route(r,data,roster,price,name,theta,window) for r in data.rows]
    return [old_route(r,data,roster,price,name,theta) for r in data.rows]


def by_policy_space(roster,name):
    style = {GRAFT[0]:"graft-cascade",GRAFT[1]:"graft-hybrid",GRAFT[2]:"graft-cascade",
             V2[0]:"old-cascade",V2[1]:"old-hybrid",STATIC:"last"}
    return possible(roster,style[name])


def tune_costs(train, val, roster, price):
    matcher = MultiMatcher(train)
    parameter = {}
    for aware in (False,True):
        ordered = (deorch.DEFAULT_H_REL,*(h for h in deorch.H_REL if h!=deorch.DEFAULT_H_REL))
        pure_quality = Price(price.key,0.,price.verify,price.fixed,price.tariffs,price.expected)
        parameter["cost_h" if aware else "quality_h"] = max(
            ordered,key=lambda h:matching_score(val,k_actions(val,roster,price,matcher,h,aware),
                                                price if aware else pure_quality))

    menu = (None,*roster)
    domain_model = {}
    for domain in DOMAINS:
        which = [i for i,r in enumerate(val.rows) if r["domain"]==domain]
        cohort = subset(val,which)
        domain_model[domain] = max(menu,key=lambda m:matching_score(
            cohort,[last_action(r,m) for r in cohort.rows],price))
    best_last = max(roster,key=lambda m:matching_score(val,[last_action(r,m) for r in val.rows],price))

    locked = {}
    for name in (*GRAFT,*V2,STATIC):
        windows = WINDOWS if name==GRAFT[2] else (None,)
        grid = ((theta,window) for theta,window in product(THETA,windows) if theta is not None or window==windows[0])
        best = max(((matching_score(val,decisions(val,roster,price,name,t,w),price),t,w) for t,w in grid),
                   key=lambda s:(s[0],s[1] is None))
        locked[name] = ({"theta":best[1],"window":best[2],"validation_delta":best[0]} if best[0]>0
                        else {"theta":None,"window":None,"validation_delta":0.})
    chosen = max(GRAFT,key=lambda n:locked[n]["validation_delta"])
    _,valid,fees = deorch_inputs(val,roster,price)
    estimated = fees/price.lam if price.lam else np.zeros_like(fees)
    actions = decisions(val,roster,price,GRAFT[0],locked[GRAFT[0]]["theta"])
    return pure({"price":asdict(price),"bandwidth":parameter,"domain":domain_model,"best_last":best_last,
                 "random_rate":sum(a[0]=="cascade" for a in actions)/len(actions),"policies":locked,
                 "graft_candidate":chosen,"ts_validation_allowed":valid,"ts_validation_costs":estimated})


def promotion(candidate, baseline, price, candidate_space, baseline_space):
    evidence = paired_evidence(candidate,baseline,price,candidate_space,baseline_space,delta=.05)
    gate = evidence["certificate"]
    stop = gate["stop_n"]
    require(bool(gate["passed"]) == (stop is not None), "Inconsistent promotion certificate")
    if stop is None:
        return evidence, baseline, baseline
    require(type(stop) is int and 1<=stop<=len(baseline), "Promotion index outside the blind stream")
    # The label at stop_n closes the gate. The first eligible candidate action follows it.
    return evidence, candidate, [*baseline[:stop],*candidate[stop:]]


def policy_outputs(data, roster, point, match_training, match_validation):
    price = Price(**point["price"])
    rows = data.rows
    results, spaces, intents = {}, {}, {}

    def add(name,routes,space):
        results[name] = realizations(data,routes,price)
        spaces[name] = space
        intents[name] = routes

    add(BASE,[KEEP]*len(rows),possible(roster,"base"))
    singles = []
    for m in roster:
        name = "Trap" if m==TRAP else m
        add(f"Last-{name}",[last_action(r,m) for r in rows],possible((m,),"last"))
        single = f"Single-{name}"
        add(single,[("single",m,0)]*len(rows),possible((m,),"single"))
        singles.append(single)
    best = point["best_last"]
    add("Best Last-New",[last_action(r,best) for r in rows],possible((best,),"last"))
    # Single-New exists only on blind. Its oracle maximum is descriptive, never a learned policy.
    ids = [i for i in range(len(rows)) if all(results[n][i] is not None for n in singles)]
    best_name = max(singles,key=lambda n:sum(results[n][i]["correct"] for i in ids))
    results["Best Single-New (descriptive)"] = results[best_name]
    spaces["Best Single-New (descriptive)"] = spaces[best_name]
    intents["Best Single-New (descriptive)"] = intents[best_name]

    add("Domain-Bandit",[last_action(r,point["domain"][r["domain"]]) for r in rows],possible(roster,"last"))
    random = [("cascade",best,0) if v3.eligible(r) and
              v3.cascade.random_score(r["id"],"paper-s1-20261202")<point["random_rate"] else KEEP for r in rows]
    add("Random Cascade",random,possible((best,),"old-cascade"))
    for name,cfg in point["policies"].items():
        add(name,decisions(data,roster,price,name,cfg["theta"],cfg["window"]),by_policy_space(roster,name))
    candidate = point["graft_candidate"]
    evidence, full, shadow = promotion(results[candidate],results[BASE],price,spaces[candidate],spaces[BASE])
    stop = evidence["certificate"]["stop_n"]
    results[GRAFT_CERTIFIED], results[GRAFT_SHADOW] = full, shadow
    spaces[GRAFT_CERTIFIED] = spaces[BASE] if stop is None else spaces[candidate]
    spaces[GRAFT_SHADOW] = (*spaces[BASE],*spaces[candidate])
    results["Graft v3-Multi (Uncertified)"], spaces["Graft v3-Multi (Uncertified)"] = results[candidate],spaces[candidate]
    baseline_intents, candidate_intents = intents[BASE], intents[candidate]
    intents[GRAFT_CERTIFIED] = baseline_intents if stop is None else candidate_intents
    intents[GRAFT_SHADOW] = baseline_intents if stop is None else [*baseline_intents[:stop],*candidate_intents[stop:]]
    intents["Graft v3-Multi (Uncertified)"] = intents[candidate]
    add("Graft v3-Multi (Greedy)",decisions(data,roster,price,GRAFT[1],0.),by_policy_space(roster,GRAFT[1]))
    matcher = MultiMatcher(match_training)
    bandwidth = point["bandwidth"]
    validation = (*match_validation,point["ts_validation_allowed"],point["ts_validation_costs"])
    for i,name in enumerate(DEORCH):
        if i<4:
            h = (deorch.DEFAULT_H_REL,bandwidth["quality_h"],deorch.DEFAULT_H_REL,bandwidth["cost_h"])[i]
            action = k_actions(data,roster,price,matcher,h,i>=2)
        else:
            action = online_routes(data,roster,price,matcher,validation,i>=6,i in (5,7))
        add(name,action,possible(roster,"last"))
    deployment = {"candidate":candidate,"evidence":evidence,"stop_n":stop,
                  "deployed_after_gate":BASE if stop is None else candidate,
                  "full_panel_post_gate_descriptive":summary(full,price),
                  "shadow_then_promote":summary(shadow,price)}
    return results,spaces,price,best_name,intents,deployment


def workpoint(data, roster, lock, train, val):
    scores, spaces, price, single, intents, deployment = policy_outputs(data,roster,lock,train,val)
    detail = {}
    for domain in ("overall",*DOMAINS):
        ids = [i for i,r in enumerate(data.rows) if domain=="overall" or r["domain"]==domain]
        refs = (BASE,"Best Last-New",GRAFT[0], "Best Single-New (descriptive)")
        detail[domain] = {"results":{name:summary(v3.pick(rows,ids),price) for name,rows in scores.items()},
                          "paired":{name:{ref:paired_evidence(v3.pick(vals,ids),v3.pick(scores[ref],ids),
                                                             price,spaces[name],spaces[ref])
                                           for ref in refs if ref!=name and ref!="Best Single-New (descriptive)"}
                                    for name,vals in scores.items() if name not in
                                    ("Best Single-New (descriptive)",GRAFT_CERTIFIED,GRAFT_SHADOW)},
                          "best_single_matched_descriptive":single}
        # The chosen on-blind Single oracle can be summarized as a descriptive paired contrast.
        detail[domain]["oracle_single_paired_descriptive"] = {
            name: _observed_delta(v3.pick(vals,ids),v3.pick(scores[refs[-1]],ids))
            for name,vals in scores.items() if name!=refs[-1]}
        detail[domain]["certified_paired_descriptive"] = {
            name:{ref:_observed_delta(v3.pick(scores[name],ids),v3.pick(scores[ref],ids))
                  for ref in (BASE,"Best Last-New")} for name in (GRAFT_CERTIFIED,GRAFT_SHADOW)}
        # Trap intent is independent of missing reward, which may depend on the chosen model.
        if TRAP in roster:
            detail[domain]["trap_intent"] = {
                name:{"n":len(ids),"routes":sum(actions[i][1]==TRAP for i in ids),
                      "rate":sum(actions[i][1]==TRAP for i in ids)/len(ids)}
                for name,actions in intents.items()}
    return {"key":price.key,"price":lock["price"],"scopes":detail,"deployment":deployment},scores


def _observed_delta(a,b):
    pairs = [(x,y) for x,y in zip(a,b,strict=True) if x is not None and y is not None
             and x["utility"] is not None and y["utility"] is not None]
    n = len(pairs)
    return {"n":n,"delta":st.fmean(x["utility"]-y["utility"] for x,y in pairs) if n else None,
            "utility_regression_rate":sum(x["utility"]<y["utility"] for x,y in pairs)/n if n else None,
            "accuracy_harm_rate":sum(x["correct"]<y["correct"] for x,y in pairs)/n if n else None}


def frontier(rows, entries):
    result = {}
    for key, settings in entries.items():
        outputs = [out for _,out in settings]
        arms = tuple(outputs[0])
        for domain in ("overall",*DOMAINS):
            common = [i for i,r in enumerate(rows) if (domain=="overall" or r["domain"]==domain)
                      and all(results[name][i] is not None and results[name][i]["cost"] is not None
                              for results in outputs for name in arms)]
            table = result.setdefault(key,{})
            if not common:
                table[domain] = {"n":0,"curves":{}}
                continue

            def xy(data):
                return st.fmean(data[i]["cost"] for i in common), st.fmean(data[i]["correct"] for i in common)

            initial = xy(outputs[0][BASE])
            coords = {name:[xy(out[name]) for out in outputs] for name in arms}
            high = max(x[0] for curves in coords.values() for x in curves)
            last = max((coords[f"Last-{name}"][0] for name in STRONG),key=lambda x:(x[1],-x[0]))
            curves = {}
            for name in arms:
                report = v3.curve_metrics([initial,*coords[name]],initial[0],high,last[1],None,None)
                c = report["cost_to_match_last"]
                curves[name] = {**report,"cost_saved_at_best_fixed_last_accuracy":None if c is None else last[0]-c}
            table[domain] = {"n":len(common),"ceiling":high,"base_cost":initial[0],"best_fixed_last":last,"curves":curves}
    return result


def sequence_at(data, cases, lam):
    # All proposals are fixed during adaptation. Only disjoint current-round labels decide promotion.
    previous, previous_name = None,BASE
    output, retained = [], []

    def run_policy(cohort, policy, price):
        if policy is None:
            return realizations(cohort,[KEEP]*len(cohort.rows),price), possible((),"base")
        roster, variant, cfg = policy
        return (realizations(cohort,decisions(cohort,roster,price,variant,cfg["theta"],cfg["window"]),price),
                by_policy_space(roster,variant))

    for i in range(1,4):
        roster = CASES[f"S4-R{i}"]
        matches = [p for p in cases[f"S4-R{i}"]["points"] if p["price"]["lam"]==lam]
        require(len(matches)==1,"A signed S4 regime needs exactly one workpoint per round")
        point = matches[0]
        price = Price(**point["price"])
        variant = point["graft_candidate"]
        proposal = (roster,variant,point["policies"][variant])
        current = [j for j,r in enumerate(data.rows) if r["s4_round"]==i]
        require(len(current)==(253,253,254)[i-1], "Wrong signed S4 round size")
        cohort = subset(data,current)
        prior, prior_space = run_policy(cohort,previous,price)
        candidate, candidate_space = run_policy(cohort,proposal,price)
        delta = .05/(i*(i+1))
        evidence = paired_evidence(candidate,prior,price,candidate_space,prior_space,delta=delta)
        record = {"round":i,"pool":roster,"candidate":variant,"prior_policy":previous_name,
                  "prior_deployed_on_round":summary(prior,price),
                  "candidate_on_round":summary(candidate,price),"paired_gate":evidence}
        if evidence["certificate"]["passed"]:
            previous, previous_name = proposal, f"R{i}/{variant}"
        output.append({**record,"policy_after_gate":previous_name})
        retained.append((previous,price))
    for result,(policy,price) in zip(output,retained,strict=True):
        scores,_ = run_policy(data,policy,price)
        result["full_760_after_gate_descriptive"] = summary(scores,price)
    return {"rounds":output,"family_delta_cap":.05,"spent_delta":sum(.05/(i*(i+1)) for i in range(1,4))}


def sequence(data, cases):
    return {f"{lam:g}":sequence_at(data,cases,lam) for lam in S4_LAMBDAS}


def ablations(data):
    active = [r for r in data.rows if v3.eligible(r)]
    y = np.array([r["arms"]["Base"]["correct"] for r in active])
    det = {name:v3.cascade.metric(y,[st.fmean(data.graft[r["id"]][expert]["det"][name] for expert in STRONG)
                                    for r in active]) for name in v3.OBSERVERS}
    return {"detectors":det,"n":len(active),"detector_aggregation":"equal mean over the three strong expert stacks",
            "capability_joint_conditional_oof":{m:model["audit"] for m,model in data.models["graft"].items()},
            "c_verify_sensitivity_source":"exp1/workpoints across all four fee labels"}


def lock_only(args, manifest_sha):
    loaded = {name:read_inputs(args.panel,args.base_run,args.commercial_run,name,manifest_sha) for name in ADAPT}
    train, train_tier, train_peers, _, _ = loaded["graft_train"]
    val, val_tier, val_peers, _, _ = loaded["graft_val"]
    vectors, encoder = encode_rows([*train,*val])
    require(len(val)==200 and Counter(row["domain"] for row in val)==dict.fromkeys(DOMAINS,50),
            "Validation selection requires all 200 frozen questions")
    records = v3.records(train,vectors,{v3.cascade.TIERS[1]:train_tier},train_peers)
    models = {"graft":fit_graft(train,records),"legacy":fit_legacy(train,vectors,train_tier)}
    validate = PolicyData(val,val_tier,val_peers,vectors,models)
    empirical = empirical_verify(train,train_peers)
    prices = prices_for_lock(args.token_prices,expected_tokens(train),empirical["empirical_c"])
    cohorts = {}
    # Store the common embedding matrices once, with correct labels per signed roster in the lock.
    tr_vectors = [vectors[r["id"]] for r in train]
    va_vectors = [vectors[r["id"]] for r in val]
    for case,roster in CASES.items():
        train_match = (tr_vectors,expert_labels(train,roster))
        locked = [tune_costs(train_match,validate,roster,price) for price in prices[case]]
        cohorts[case] = {"roster":roster,"train_labels":train_match[1],"val_labels":expert_labels(val,roster),
                         "points":locked}
    obj = {"protocol":LOCK_VERSION,"manifest_sha256":manifest_sha,"code_sha256":source_fingerprint(),
           "encoder":encoder,"models":models,"empirical_verify":empirical,"cases":cohorts,
           "train_vectors":tr_vectors,"val_vectors":va_vectors,"token_prices":args.token_prices,
           "source_sha256":{k:v[3] for k,v in loaded.items()},"coverage":{k:v[4] for k,v in loaded.items()},
           "validation": {"selection_n":len(val),"certification_n":0,
                          "ts_validation_stream_n":len(val)},
           "resolved_rows":{"graft_train":len(train),"graft_val":len(val)}}
    write(args.out/"policy-lock.json",pure(obj))
    print(digest((args.out/"policy-lock.json").read_bytes()))


def evaluate(args, manifest_sha):
    lock = verify_lock(args.policy_lock,args.policy_lock_sha256,manifest_sha)
    require(lock["code_sha256"] == source_fingerprint(), "Program or reusable scoring code differs from locked versions")
    rows, tier, peers, sha, coverage = read_inputs(args.panel,args.base_run,args.commercial_run,BLIND,manifest_sha,
                                                   lock_path=args.policy_lock,lock_sha=args.policy_lock_sha256)
    vectors, encoder = encode_rows(rows)
    require(encoder==lock["encoder"], "Encoder differs from policy lock")
    data = PolicyData(rows,tier,peers,vectors,lock["models"])
    outcomes, chart = {}, {}
    for case in ("S1","S2","S3"):
        specs = lock["cases"][case]
        train = (lock["train_vectors"],specs["train_labels"])
        val = (lock["val_vectors"],specs["val_labels"])
        replay = []
        for pt in specs["points"]:
            values, scores = workpoint(data,tuple(specs["roster"]),pt,train,val)
            replay.append(values)
            if case=="S1":
                family = values["key"].rsplit("/",1)[0]
                chart.setdefault(family,[]).append((values,scores))
        outcomes[case] = replay
    obj = {"manifest_sha256":manifest_sha,"policy_lock_sha256":args.policy_lock_sha256,
           "source_sha256":sha,"coverage":coverage,"paid_requests":0,
           "exp1":{"workpoints":outcomes["S1"],"frontiers":frontier(rows,chart)},
           "exp2":{"trap":outcomes["S2"],"mixed":outcomes["S3"]},
           "exp3":sequence(data,lock["cases"]),"exp4":ablations(data)}
    write(args.out/"blind-results.json",pure(obj))
    print(digest((args.out/"blind-results.json").read_bytes()))


def parse_tariffs(values):
    out = {}
    for entry in values:
        name, equal, value = entry.partition("=")
        require(equal and name not in out, "Each token price is a unique worker=value entry")
        out[name] = float(value)
    require(set(out)-{TRAP} == {*map(str,ROLES),*STRONG},
            "Need output-token weights for the three local and three strong commercial workers")
    require(TRAP not in out or out[TRAP]==out[STRONG[0]], "Trap uses the GLM-5.3-flash token tariff")
    out[TRAP] = out[STRONG[0]]
    return out


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--lock-only",action="store_true")
    modes.add_argument("--evaluate-blind",action="store_true")
    for key in ("panel","base-run","commercial-run","out"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--policy-lock",type=Path)
    p.add_argument("--policy-lock-sha256")
    p.add_argument("--token-price",action="append",default=[],metavar="WORKER=VALUE")
    args = p.parse_args(argv)
    if args.lock_only:
        require(args.policy_lock is None and args.policy_lock_sha256 is None,
                "Lock construction only accepts adaptation inputs")
        args.token_prices = parse_tariffs(args.token_price)
    else:
        require(not args.token_price,"Blind cost assumptions come only from the hashed policy lock")
    v3.require_isolated_cpu()
    _, manifest_sha = read_manifest(args.panel)
    args.out = args.out.resolve()
    input_roots = [p.resolve() for p in (args.panel,args.base_run,args.commercial_run)]
    require(all(args.out!=r and r not in args.out.parents for r in input_roots),
            "Use an independent evaluation output directory")
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (args.out/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = "policy-lock.json" if args.lock_only else "blind-results.json"
        require(not (args.out/result).exists(), "This prospective result has already been committed")
        if args.lock_only:
            lock_only(args,manifest_sha)
        else:
            evaluate(args,manifest_sha)


if __name__=="__main__":
    main()
