"""Multiple experts with marginal calibration, Plackett coupling and action selection."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax

import cascade as original
import hybrid as v21
from cache_replay import canonical, digest
from fugu_ultra_repro.graft.certify import betting_sequential_certify

GRID = (0., .005, .01, .02, .04, .06, .10, 1e6)
FALLBACK = GRID[-1]
EPS = 1e-6
FITTED_VARIANTS = ("v2.0-Multi", "v2.2a", "v2.2b", "v2.2c", "Static Pre-Exec Multi-Graft")
GREEDY = "Greedy v2.2b (theta=0)"
VARIANTS = (*FITTED_VARIANTS, "Uncertified v2.2b", GREEDY)


def normalize(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def distance(x, centers):
    return ((x[:, None] - centers[None, :]) ** 2).sum(axis=2)


def fit_representation(rows, embeddings, *, split):
    if split != "graft_train" or len(rows) != 400 or len({row["id"] for row in rows}) != 400:
        raise ValueError("Unsupervised representation requires all 400 distinct training IDs")
    x = normalize(embeddings)
    if x.ndim != 2 or x.shape[0] != 400 or x.shape[1] < 4:
        raise ValueError("Unexpected embedding matrix")
    rng = np.random.default_rng(19)
    chosen = [int(rng.integers(len(x)))]
    for _ in range(5):
        weights = distance(x, x[chosen]).min(axis=1)
        if weights.sum() == 0:
            raise ValueError("Fewer than six distinct training embeddings")
        chosen.append(int(rng.choice(len(x), p=weights / weights.sum())))
    centers = x[chosen].copy()
    for _ in range(100):
        d = distance(x, centers)
        assign = d.argmin(axis=1)
        updated = centers.copy()
        for j in range(len(centers)):
            member = x[assign == j]
            updated[j] = member.mean(axis=0) if len(member) else x[d.min(axis=1).argmax()]
        if np.allclose(updated, centers, atol=1e-9, rtol=0):
            centers = updated
            break
        centers = updated
    d = distance(x, centers)
    tau = max(float(np.median(d.min(axis=1))), 1e-8)
    mean = x.mean(axis=0)
    _, _, v = np.linalg.svd(x - mean, full_matrices=False)
    basis = v[:4].copy()
    pivots = basis[np.arange(4), np.abs(basis).argmax(axis=1)]
    basis *= np.where(pivots < 0, -1, 1)[:, None]
    return dict(centers=centers.tolist(), tau=tau, mean=mean.tolist(), pca=basis.tolist(), n=len(rows),
                seed=19, question_hash=digest(canonical([[r["id"], r["question"]] for r in rows])))


def pre_records(rows, vectors, representation, legacy_pca):
    x = normalize(vectors)
    soft = softmax(-distance(x, np.asarray(representation["centers"])) / representation["tau"], axis=1)
    reduced = (x - representation["mean"]) @ np.asarray(representation["pca"]).T
    legacy = (vectors - legacy_pca["center"]) @ np.asarray(legacy_pca["components"]).T
    result = {}
    for i, r in enumerate(rows):
        if not original.eligible(r):
            continue
        old = v21.pre_features(r, legacy[i])
        descriptor = {k: z for k, z in old.items() if not k.startswith("pca_")}
        compact = {**descriptor, **{f"cluster_{j}": float(z) for j,z in enumerate(soft[i])}}
        result[r["id"]] = dict(soft=compact, full={**compact, **{
            f"pca_{j}": float(z) for j,z in enumerate(reduced[i])}}, legacy=old)
    return result


def joint11(p, q, psi):
    """Plackett joint for two Bernoulli margins with positive odds ratio psi."""
    p, q, psi = np.broadcast_arrays(p, q, psi)
    if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(psi).all()
            and (psi > 0).all() and ((0 <= p)&(p <= 1)&(0 <= q)&(q <= 1)).all()):
        raise ValueError("Invalid Bernoulli margins or odds ratio")
    a = psi - 1
    b = 1 + a*(p+q)
    c = psi*p*q
    rad = np.sqrt(np.maximum(0., b*b - 4*a*c))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(b >= 0., 2*c/(b+rad), (b-rad)/(2*a))
    return np.clip(x, np.maximum(0.,p+q-1), np.minimum(p,q))


def conditional(p, m, psi):
    p = np.clip(np.asarray(p), EPS, 1-EPS)
    j = joint11(p, m, psi)
    return np.clip((m-j)/(1-p),0,1), np.clip((p-j)/p,0,1)


def fit_psi(y0, ym, p0, pm):
    def loss(log_psi):
        j = joint11(p0, pm, np.exp(log_psi))
        cells = np.where(y0==1, np.where(ym==1,j,p0-j), np.where(ym==1,pm-j,1-p0-pm+j))
        return float(-np.log(np.clip(cells,1e-12,1.)).sum())
    fitted = minimize_scalar(loss, bounds=(-8.,8.), method="bounded")
    if not fitted.success:
        raise ValueError("Copula likelihood fit failed")
    return float(np.exp(fitted.x))


def marginal(feature_sets, labels, folds):
    model, oof = v21.fit_family(feature_sets, labels, v21.BASE_CV, folds)
    outer = {}
    for fold in np.unique(folds):
        fit = np.flatnonzero(folds != fold)
        hold = np.flatnonzero(folds == fold)
        inner_model, inner = v21.fit_family({k:[v[i] for i in fit] for k,v in feature_sets.items()},
                                           labels[fit],v21.BASE_CV,folds[fit])
        table = np.empty(len(labels))
        table[fit] = inner
        apply = feature_sets.get(inner_model["feature_set"], next(iter(feature_sets.values())))
        table[hold] = v21.probability(inner_model,[apply[i] for i in hold])
        outer[fold] = table
    return model, oof, outer


def keyed(rows, role, which="last"):
    return np.array([r["specialists"][str(role)][which]["correct"] for r in rows],dtype=int)


def direct_features(soft, full, p0):
    compact = ("multistep", "worker0", "worker1", "worker2")
    scores = v21.logits(p0)
    return {
        "soft_compact": [{**{k:v for k,v in row.items() if k in compact or k.startswith("cluster_")},
                          "logit_p0":float(z)} for row,z in zip(soft,scores,strict=True)],
        "legacy_compact": [{**{k:row[k] for k in compact},"logit_p0":float(z)}
                            for row,z in zip(soft,scores,strict=True)],
        "soft_full": [{**row,"logit_p0":float(z)} for row,z in zip(full,scores,strict=True)],
    }


def execution_choice(base, stack):
    candidates = {"base":base,"stack":stack}
    def score(key):
        metrics = candidates[key]
        auroc = metrics["oof_auroc"]
        return metrics["oof_brier"], -auroc if auroc is not None else float("inf")
    return min(candidates,key=score)


def event_choice(copula, direct):
    return "direct" if direct["brier"] < copula["brier"] else "copula"


def bypass_probability(p0, rescue, harm):
    return (1-p0)*rescue+p0*(1-harm)


def fit_models(rows, features, telemetry):
    rows = [r for r in rows if original.eligible(r)]
    ids = [r["id"] for r in rows]
    y0 = np.array([r["arms"]["Base"]["correct"] for r in rows])
    folds = v21.split_folds(y0)
    sets = {key:[features[i][key] for i in ids] for key in ("full","soft","legacy")}
    model0, p0, outer0 = marginal({k:sets[k] for k in ("full","soft")},y0,folds)
    old_pre, old_oof = v21.fit_cv(sets["legacy"],y0,v21.BASE_CV,folds)
    old_nested = {fold:v21.inner_predictions(sets["legacy"],y0,folds,fold) for fold in np.unique(folds)}
    del old_pre
    execution, selected_oof = {}, {}
    for tag, subset in (("plain",original.TIERS[1]),("verifier",original.TIERS[2])):
        raw = [telemetry[subset][i] for i in ids]
        base, unstacked = v21.fit_cv(raw,y0,v21.BASE_CV,folds)
        nested = {fold:v21.inner_predictions(raw,y0,folds,fold) for fold in np.unique(folds)}
        nested_stack = {fold:{"features":v21.stack_features(outer0[fold],nested[fold])} for fold in nested}
        stack, stacked = v21.fit_cv(v21.stack_features(p0,unstacked),y0,v21.BASE_CV,folds,nested_stack)
        selected = execution_choice(base,stack)
        execution[tag] = dict(base=base,stack=stack,selected=selected)
        selected_oof[tag] = unstacked if selected=="base" else stacked
    verify = np.array([bool(telemetry[original.TIERS[2]][i]["verifier_available"]) for i in ids])
    tables = {str(y):dict(delta_plain=(v21.logits(selected_oof["plain"][y0==y])-v21.logits(p0[y0==y])).tolist(),
                         delta_ver=(v21.logits(selected_oof["verifier"][y0==y])-v21.logits(p0[y0==y])).tolist(),
                         can_verify=verify[y0==y].tolist()) for y in (0,1)}
    experts, audit = {}, {}
    for role in (3,4,5,6):
        ym = keyed(rows,role)
        model, pm, outerm = marginal({k:sets[k] for k in ("full","soft")},ym,folds)
        copula_r, copula_h = np.empty(len(rows)), np.empty(len(rows))
        for fold in np.unique(folds):
            fit, hold = folds!=fold, folds==fold
            psi = fit_psi(y0[fit],ym[fit],outer0[fold][fit],outerm[fold][fit])
            copula_r[hold],copula_h[hold] = conditional(outer0[fold][hold],outerm[fold][hold],psi)
        psi = fit_psi(y0,ym,p0,pm)
        compare, direct_models = {}, {}
        for label,name,copula in ((0,"rescue",copula_r),(1,"harm",copula_h)):
            ix = np.flatnonzero(y0==label)
            cohort = [sets["legacy"][i] for i in ix]
            expected = (ym[ix]!=label).astype(int)
            features_by_fold = {fold:v21.rescue_features(cohort,old_nested[fold][ix]) for fold in np.unique(folds)}
            _, legacy = v21.fit_family(v21.rescue_features(cohort,old_oof[ix]),expected,v21.BRANCH_CV,
                                       folds[ix],features_by_fold)
            soft = [sets["soft"][i] for i in ix]
            full = [sets["full"][i] for i in ix]
            nested_direct = {fold:direct_features(soft,full,outer0[fold][ix]) for fold in np.unique(folds)}
            direct, direct_oof = v21.fit_family(direct_features(soft,full,p0[ix]),expected,v21.BRANCH_CV,
                                                folds[ix],nested_direct)
            copula_stats = original.metric(expected,copula[ix])
            direct_stats = original.metric(expected,direct_oof)
            selected = event_choice(copula_stats,direct_stats)
            direct_models[name] = dict(model=direct,selected=selected)
            compare[name] = dict(copula=copula_stats,direct=direct_stats,
                                 subset_regression=original.metric(expected,legacy),
                                 selected=selected,direct_feature_set=direct["feature_set"],direct_l2=direct.get("l2"))
        projected = [dict(r, arms={**r["arms"], "last-API":{
            **r["arms"]["last-API"], "correct":int(ym[i]), "state":"complete"}}) for i,r in enumerate(rows)]
        experts[str(role)] = dict(marginal=model,psi=psi,buckets=original.fit_branch_rates(projected),events=direct_models)
        audit[str(role)] = compare
    return dict(base=model0,execution=execution,experts=experts,tables=tables,audit=audit)


def model_p(model, items):
    name = model["feature_set"]
    return np.clip(v21.probability(model,[item.get(name,item.get("soft")) for item in items]),EPS,1-EPS)


def predict(rows, features, telemetry, model, old_lock):
    valid = [r for r in rows if original.eligible(r)]
    ids = [r["id"] for r in valid]
    pre = [features[k] for k in ids]
    p0 = model_p(model["base"],pre)
    legacy = original.predictions(rows,telemetry,old_lock["models"],"model",original.TIERS[1])
    runtime = {}
    for tag, group in (("plain",original.TIERS[1]),("verifier",original.TIERS[2])):
        entry = model["execution"][tag]
        base_p = v21.probability(entry["base"],[telemetry[group][i] for i in ids])
        runtime[tag] = (base_p if entry["selected"]=="base"
                        else v21.probability(entry["stack"],v21.stack_features(p0,base_p)))
    marginal, rescue, harm, buckets, copula_rates = {}, {}, {}, {}, {}
    direct_inputs = direct_features([item["soft"] for item in pre],[item["full"] for item in pre],p0)
    for role, expert in model["experts"].items():
        pm = model_p(expert["marginal"],pre)
        key = int(role)
        marginal[key] = pm
        copula_rates[key] = conditional(p0,pm,expert["psi"])
        rates = {}
        for i,event in enumerate(("rescue","harm")):
            spec = expert["events"][event]
            direct = spec["model"]
            rates[event] = (v21.probability(direct,direct_inputs.get(direct["feature_set"],direct_inputs["legacy_compact"]))
                            if spec["selected"]=="direct" else copula_rates[key][i])
        rescue[key],harm[key] = rates["rescue"],rates["harm"]
        buckets[int(role)] = [expert["buckets"]["groups"].get(original.odds_group(r),expert["buckets"]["global_rates"])
                              for r in valid]
    return {r["id"]:dict(p0=float(p0[i]), steps=len(r["arms"]["Base"]["calls"]),
                         plain=float(runtime["plain"][i]), verifier=float(runtime["verifier"][i]),
                         can_verify=bool(telemetry[original.TIERS[2]][r["id"]]["verifier_available"]),
                         legacy=legacy[r["id"]], experts={k:dict(
                             marginal=float(marginal[k][i]),rescue=float(rescue[k][i]),harm=float(harm[k][i]),
                             copula_rescue=float(copula_rates[k][0][i]),copula_harm=float(copula_rates[k][1][i]),
                             implied_marginal=float(bypass_probability(p0[i],rescue[k][i],harm[k][i])),
                             bucket=buckets[k][i]) for k in marginal})
            for i,r in enumerate(valid)}


@dataclass(frozen=True)
class Point:
    name: str
    alpha: float
    costs: dict

    def cap(self, x):
        return np.minimum(1., np.asarray(x) / (5*max(1., *self.costs.values())))

    def utility(self, correct, cost):
        return (1-self.alpha)*correct-self.alpha*self.cap(cost)


def points():
    families = {
        "S1-C1-k5": {3:5,4:5,5:5}, "S1-C1-k10": {3:10,4:10,5:10},
        "S1-C2": {3:5,4:3,5:8},
        "S2-trap-k1": {6:1}, "S2-trap-k2": {6:2},
        "S3-C2-trap-k1": {3:5,4:3,5:8,6:1}, "S3-C2-trap-k2": {3:5,4:3,5:8,6:2},
    }
    all_ = [Point(f"{name}-a{a:g}",a,costs) for name,costs in families.items() for a in (0.,.05,.15,.30)]
    for i, costs in enumerate(({3:5},{3:5,4:3,5:8},{3:5,4:3,5:8,6:1}),1):
        all_.append(Point(f"S4-r{i}",.15,costs))
    return all_


def choose_runtime(score, local_cost, rescue, harm, point, theta):
    roles = tuple(sorted(point.costs))
    weights = np.array([point.costs[role] for role in roles])
    x = np.asarray(score)[...,None]
    local = np.asarray(local_cost)[...,None]
    gains=(1-point.alpha)*((1-x)*rescue-x*harm)-point.alpha*(point.cap(local+weights)-point.cap(local))-theta
    ind=gains.argmax(axis=-1)
    use=np.max(gains,axis=-1)>=0
    return np.where(use,np.asarray(roles)[ind],0),ind,use


def expected_actions(pre, point, theta, tables, verifier=False, allow_cascade=True):
    p,steps=pre["p0"],pre["steps"]
    roles=tuple(sorted(point.costs))
    rescue=np.array([pre["experts"][m]["rescue"] for m in roles])
    harm=np.array([pre["experts"][m]["harm"] for m in roles])
    weights=np.array([point.costs[m] for m in roles])
    results=[("KEEP",0,float(point.utility(p,steps)))]
    for m in roles:
        expert = pre["experts"][m]
        success = bypass_probability(p,expert["rescue"],expert["harm"])
        results.append(("BYPASS",m,float(point.utility(success,steps-1+point.costs[m])-theta)))
    if allow_cascade:
        expected=0.
        for label,prob in ((0,1-p),(1,p)):
            sample=tables[str(label)]
            plain=expit(v21.logits(p)+sample["delta_plain"])
            check=sample["can_verify"]&(plain>=.20)&(plain<=.80) if verifier else np.zeros_like(plain,dtype=bool)
            score=np.where(check,expit(v21.logits(p)+sample["delta_ver"]),plain) if verifier else plain
            _,ind,use=choose_runtime(score,steps+check,rescue,harm,point,theta)
            reward=label+use*(-harm[ind] if label else rescue[ind])
            cost=steps+check+use*weights[ind]
            expected+=prob*float(np.mean(point.utility(reward,cost)-theta*use))
        results.append(("CASCADE",0,expected))
    return results


def choose_pre(pre, point, theta, tables, variant):
    if theta==FALLBACK:
        return "KEEP",0
    if variant in ("v2.0-Multi","v2.2a"):
        return "CASCADE",0
    actions=expected_actions(pre,point,theta,tables,variant=="v2.2c",variant!="Static Pre-Exec Multi-Graft")
    champion=max(actions[1:],key=lambda action:action[2])
    return champion[:2] if champion[2]>actions[0][2]+1e-12 else ("KEEP",0)


def row_tokens(reply):
    usage = reply.get("usage") or {}
    value = usage.get("completion_tokens")
    return (value if type(value) is int else 0, int(type(value) is not int))


def token_stats(replies):
    counts=[row_tokens(r) for r in replies]
    return sum(z[0] for z in counts),sum(z[1] for z in counts)


def result(correct,cost,replies,route,role=0,check=0):
    tokens,missing=token_stats(replies)
    return dict(correct=int(correct),cost=float(cost),tokens=tokens,token_usage_missing=missing,
                action=route,role=int(role),check=int(check),escalate=int(role!=0))


def base_replies(row):
    return row["arms"]["Base"]["answers"]


def realize(row, point, action, role=0, check=0):
    base = row["arms"]["Base"]
    replies = base_replies(row)
    if check:
        # v2 logs did not retain verifier completion usage. Keep observed totals and disclose this call.
        replies = [*replies,{}]
    if role:
        final=row["specialists"][str(role)]["last"]
        if final is None:
            raise ValueError("The selected Last-New route is not cached")
        if action=="BYPASS":
            replies=replies[:-1]
        return result(final["correct"],len(base["calls"])+check+point.costs[role]-(action=="BYPASS"),
                      [*replies,final],action,role,check)
    return result(base["correct"],len(base["calls"])+check,replies,action,check=check)


def execute(row, estimates, point, theta, tables, variant):
    if not original.eligible(row) or theta==FALLBACK:
        return realize(row,point,"KEEP")
    pre=estimates[row["id"]]
    action,role=choose_pre(pre,point,theta,tables,variant)
    if action!="CASCADE":
        return realize(row,point,action,role)
    check=variant=="v2.2c" and pre["can_verify"] and .20<=pre["plain"]<=.80
    score=pre["legacy"] if variant=="v2.0-Multi" else pre["verifier"] if check else pre["plain"]
    experts=[pre["experts"][m] for m in sorted(point.costs)]
    if variant=="v2.0-Multi":
        rescue,harm=np.asarray([m["bucket"] for m in experts]).T
    else:
        prefix = "copula_" if variant=="v2.2a" else ""
        rescue=np.asarray([m[prefix+"rescue"] for m in experts])
        harm=np.asarray([m[prefix+"harm"] for m in experts])
    role,_,_=choose_runtime(score,pre["steps"]+check,rescue,harm,point,theta)
    return realize(row,point,action,int(role),int(check))


def certify(proposed, previous, point, order, delta=.05):
    diffs=[float(point.utility(proposed[i]["correct"],proposed[i]["cost"])
                 -point.utility(previous[i]["correct"],previous[i]["cost"])) for i in order]
    return {**betting_sequential_certify(diffs,delta=delta),"delta":delta,"mean_delta":float(np.mean(diffs))}


def select(rows, estimates, point, tables, variant):
    base = [realize(r,point,"KEEP") for r in rows]
    order = np.random.default_rng(730).permutation(len(rows))
    curve=[]
    for theta in GRID:
        trial = [execute(r,estimates,point,theta,tables,variant) for r in rows]
        cert = certify(trial,base,point,order)
        scale=385/len(rows)
        curve.append(dict(theta=theta,mean=cert["mean_delta"],projected=cert["log_capital_null"]*scale,
                          accuracy=float(np.mean([r["correct"] for r in trial])),
                          cost=float(np.mean([r["cost"] for r in trial])),
                          rate=float(np.mean([r["escalate"] for r in trial]))))
    qualified=[v for v in curve if v["mean"]>0 and v["projected"]>np.log(20.)]
    certified=max(qualified,key=lambda z:(z["mean"],z["theta"]),default=curve[-1])
    unc=max(curve[:-1],key=lambda z:(z["mean"],z["theta"]))
    return dict(certified=certified,uncertified=unc,curve=curve)
