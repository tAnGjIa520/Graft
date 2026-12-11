"""CPU-only fit/blind entry points. All labels and replies are read from signed caches."""
import argparse
from collections import Counter
from pathlib import Path
import os

from run_v21 import disable_network

if __name__ == "__main__":
    disable_network()

import numpy as np

import cascade as original
import hybrid as v21
from cache_replay import digest, read, write
from collect_specialists import ROLE_MODELS, model_path
from fugu_ultra_repro.graft.certify import round_delta
from fugu_ultra_repro.graft.features import FrozenEncoder
from multi_graft import (FITTED_VARIANTS, GREEDY, VARIANTS, Point, certify, execute, fit_models,
                         fit_representation, points, pre_records, predict, realize, result, select)
from run_v21 import MODEL, load, require_disjoint, signed_split

COLLECTED = (4,5,6)
SPLITS = {"graft_train": 400, "graft_val": 200, "blind": 385}
APPROVED_V21_LOCK = "27d8b61da4e94e6a83809c6fd8717250ce623bc3ef5864be36087f0d6b46c3f8"


def glazed(path, expected=None):
    payload=path.read_bytes()
    checksum=digest(payload)
    if expected is not None and checksum!=expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    import json
    return json.loads(payload),checksum


def verify_reply(reply):
    if (reply.get("correct") not in (0,1) or type(reply.get("usage",{}).get("completion_tokens")) is not int
            or type(reply.get("cache_key")) is not str or len(reply["cache_key"])!=64):
        raise ValueError("Missing collection metadata")


def assemble(source, work, split):
    rows, features, order=signed_split(source,split,SPLITS[split])
    for row in rows:
        prior=row["arms"]
        valid=original.eligible(row)
        row["specialists"]={"3":{
            "last":dict(correct=prior["last-API"]["correct"],usage=prior["last-API"]["answers"][-1]["usage"])
            if valid else None,
            "single":dict(correct=prior["Single-API"]["correct"],usage=prior["Single-API"]["answers"][-1]["usage"])
            if prior["Single-API"]["state"]=="complete" else None,
        }}
    hashes, collection = {}, {}
    for role in COLLECTED:
        path=work/"specialists"/f"{split}-r{role}.json"
        data,checksum=glazed(path)
        hashes[path.name]=checksum
        if ((data["role"],data["model"],data["split"],data["smoke"],data["paid_requests"])
                != (role,ROLE_MODELS[role][0],split,False,0)
                or Path(data["snapshot"]) != model_path(role).resolve()):
            raise ValueError(f"Invalid data contract: {path.name}")
        collection[str(role)]=dict(routes=data["routes"],think_unclosed=data["think_unclosed"],
                                   score_sha256=data["score_sha256"])
        if [r["id"] for r in rows]!=[r["id"] for r in data["rows"]]:
            raise ValueError("Expert data IDs are incomplete or misaligned")
        for row, available in zip(rows,data["rows"],strict=True):
            expectation={"single","last"} if original.eligible(row) else {"single"}
            if set(available["routes"])!=expectation:
                raise ValueError(f"Incomplete single and last coverage at {row['id']}")
            for reply in available["routes"].values():
                verify_reply(reply)
            row["specialists"][str(role)]=available["routes"]
    return rows,features,order,hashes,collection


def direct(row, point, role):
    reply=row["specialists"][str(role)]["single"]
    if reply is None:
        return None
    return result(reply["correct"],point.costs[role],[reply],"FIXED",role)


def last(row, point, role):
    if not original.eligible(row):
        return realize(row,point,"KEEP")
    return realize(row,point,"BYPASS",role)


def all_glm(row, point):
    a=row["arms"]["all-API"]
    return result(a["correct"],sum(point.costs[3] if role==3 else 1 for role in a["calls"]),
                  a["answers"],"FIXED",3 if 3 in a["calls"] else 0)


def controls(rows, point, locked, random_rate):
    score={"Base":[realize(r,point,"KEEP") for r in rows]}
    available=sorted(point.costs)
    if 3 in available:
        score["All-GLM"]=[all_glm(r,point) for r in rows]
    for role in available:
        score[f"Single-New-r{role}"]=[direct(r,point,role) for r in rows]
        score[f"Last-New-r{role}"]=[last(r,point,role) for r in rows]
    score["Best Single-New"]=score[f"Single-New-r{locked['best_single']}"]
    score["Best Last-New"]=score[f"Last-New-r{locked['best_last']}"]
    bandit=locked["bandit"]
    score["Domain-Bandit"]=[last(r,point,bandit[r["domain"]]) if bandit[r["domain"]] else
                           realize(r,point,"KEEP") for r in rows]
    rng=lambda r,s:original.random_score(r["id"],s)
    score["Random Cascade"]=[]
    for r in rows:
        if original.eligible(r) and rng(r,"p1-escalation") < random_rate:
            chosen=available[min(len(available)-1,int(len(available)*rng(r,"p1-target")))]
            score["Random Cascade"].append(realize(r,point,"CASCADE",chosen))
        else:
            score["Random Cascade"].append(realize(r,point,"KEEP"))
    if any(x is None for v in score.values() for x in v):
        raise ValueError("A final control is missing from the frozen panel")
    return score


def control_lock(val, point):
    choices=sorted(point.costs)
    # The legacy GLM direct control has 71 unavailable validation counterfactuals.
    covered=[r for r in val if all(r["specialists"][str(j)]["single"] is not None for j in choices)]
    if not covered:
        raise ValueError("No common validation subset for the best-single control")
    def mean(values):
        return float(np.mean([point.utility(v["correct"],v["cost"]) for v in values]))
    single=max(choices,key=lambda j:mean([direct(r,point,j) for r in covered]))
    last_choice=max(choices,key=lambda j:mean([last(r,point,j) for r in val]))
    bandit={}
    for domain in sorted({r["domain"] for r in val}):
        group=[r for r in val if r["domain"]==domain]
        bandit[domain]=max([0,*choices],key=lambda j:mean([
            last(r,point,j) if j else realize(r,point,"KEEP") for r in group]))
    return dict(best_single=single,best_last=last_choice,bandit=bandit,common_single_validation_n=len(covered))


def fitting(args):
    lock_path=args.run/"p1-lock.json"
    if lock_path.exists():
        raise FileExistsError("Existing frozen P1 policy")
    old=load(args.source,"cascade-lock.json")
    v1,sha=glazed(args.v21_lock,APPROVED_V21_LOCK)
    train, tf, _, train_hashes, train_audit=assemble(args.source,args.run,"graft_train")
    val, vf, _, val_hashes, val_audit=assemble(args.source,args.run,"graft_val")
    require_disjoint(train,val)
    encoder=FrozenEncoder(MODEL)
    if encoder.fingerprint!=v1["encoder_fingerprint"]:
        raise ValueError("MiniLM fingerprint changed")
    x=v21.embed(train,encoder)
    rep=fit_representation(train,x,split="graft_train")
    features=pre_records(train,x,rep,v1["pca"])
    model=fit_models(train,features,tf)
    val_features=pre_records(val,v21.embed(val,encoder),rep,v1["pca"])
    pred=predict(val,val_features,vf,model,old)
    table=v21.restore_tables(model["tables"])
    locks={}
    for pt in points():
        variants={v:select(val,pred,pt,table,v) for v in FITTED_VARIANTS}
        greedy=[execute(row,pred,pt,0.,table,"v2.2b") for row in val]
        baseline=[realize(row,pt,"KEEP") for row in val]
        greedy_summary=summary(greedy,pt)
        greedy_summary.update(theta=0.,mean=float(np.mean([
            pt.utility(a["correct"],a["cost"])-pt.utility(b["correct"],b["cost"])
            for a,b in zip(greedy,baseline,strict=True)])))
        locks[pt.name]=dict(alpha=pt.alpha,costs=pt.costs,selection=variants,
                            greedy_fixed=greedy_summary,controls=control_lock(val,pt))
    write(lock_path,dict(model=model,representation=rep,locks=locks,encoder=encoder.fingerprint,
                         v21_sha256=sha,specialist_sha256={**train_hashes,**val_hashes},
                         train_collection=train_audit,val_collection=val_audit,train_n=len(train),val_n=len(val),
                         paid_requests=0,local_vllm_requests=0))


def summary(values,point):
    bucket=Counter(str(v["role"]) for v in values)
    n=len(values)
    return dict(n=n,correct=sum(v["correct"] for v in values),
                accuracy=float(np.mean([v["correct"] for v in values])),
                cost=float(np.mean([v["cost"] for v in values])),
                utility=float(np.mean([point.utility(v["correct"],v["cost"]) for v in values])),
                mean_known_completion_tokens=float(np.mean([v["tokens"] for v in values])),
                token_usage_missing=sum(v["token_usage_missing"] for v in values),
                complete_token_coverage=sum(v["token_usage_missing"]==0 for v in values),
                actions=dict(Counter(v["action"] for v in values)),new_target_calls=dict(bucket),
                trap_share=bucket["6"]/n,escalations=sum(v["escalate"] for v in values),
                verification_calls=sum(v["check"] for v in values))


def join_stats(arms,groups,point):
    result={}
    for group,inds in groups.items():
        scores={a:summary([v[i] for i in inds],point) for a,v in arms.items()}
        for s in scores.values():s["accuracy"]=s["correct"]/s["n"]
        result[group]=dict(scores=scores,pareto=original.pareto(scores))
    return result


def evaluate_point(rows, pred, pt, table, lock, order, groups):
    arms=controls(rows,pt,lock["controls"],lock["selection"]["v2.2b"]["certified"]["rate"])
    for name in VARIANTS:
        variant="v2.2b" if name in ("Uncertified v2.2b",GREEDY) else name
        if name==GREEDY:
            theta=0.
        else:
            key="uncertified" if name=="Uncertified v2.2b" else "certified"
            theta=lock["selection"][variant][key]["theta"]
        arms[name]=[execute(r,pred,pt,theta,table,variant) for r in rows]
    certificate=certify(arms["v2.2b"],arms["Base"],pt,order)
    deploy=certificate["passed"]
    arms["Certified v2.2b"]=arms["v2.2b"] if deploy else arms["Base"]
    pairs={name:{ref:certify(arms[name],arms[ref],pt,order)
                 for ref in ("Base","Best Single-New","Best Last-New","Domain-Bandit","Static Pre-Exec Multi-Graft")}
           for name in (*VARIANTS,"Certified v2.2b")}
    stats=join_stats(arms,groups,pt)
    return dict(results=stats,certificate=certificate,paired=pairs,deploy="v2.2b" if deploy else "Base"),arms


def round_sequence(frozen, order, delta=.05):
    """Reserve disjoint certification slices so prior decisions do not select current labels."""
    indices=np.array_split(np.asarray(order),len(frozen))
    previous=frozen[0][2]
    result=[]
    for i,((pt,candidate,base),sample) in enumerate(zip(frozen,indices,strict=True),1):
        risk=round_delta(delta,i)
        cert=certify(candidate,previous,pt,sample,risk)
        before=summary(previous,pt)
        if cert["passed"]:
            previous=candidate
        result.append(dict(name=pt.name,delta=risk,n=len(sample),certificate=cert,
                           deployed_candidate=cert["passed"],previous=before,candidate=summary(candidate,pt),
                           deployed=summary(previous,pt)))
    return result


def calibration_report(rows, pred, groups):
    report = {}
    for role in (3,4,5,6):
        by_domain = {}
        for domain, indices in groups.items():
            pairs = [(rows[i], pred[rows[i]["id"]]["experts"][role]) for i in indices
                     if original.eligible(rows[i])]
            labels = [(row["arms"]["Base"]["correct"], row["specialists"][str(role)]["last"]["correct"], p)
                      for row,p in pairs]
            values = {
                "marginal": [(p["marginal"], expert) for base,expert,p in labels],
                "bypass_marginal": [(p["implied_marginal"], expert) for base,expert,p in labels],
                "rescue": [(p["rescue"], expert) for base,expert,p in labels if base==0],
                "harm": [(p["harm"], 1-expert) for base,expert,p in labels if base==1],
            }
            by_domain[domain] = {
                name: dict(n=len(items), predicted_mean=float(np.mean([p for p,_ in items])) if items else None,
                           observed_mean=float(np.mean([y for _,y in items])) if items else None)
                for name,items in values.items()}
        report[str(role)] = by_domain
    return report


def blind(args):
    lock_path=args.run/"p1-lock.json"
    lock=read(lock_path)
    dest=args.run/"p1-blind.json"
    if dest.exists():
        raise FileExistsError("Existing frozen P1 results")
    for name,sha in lock["specialist_sha256"].items():
        glazed(args.run/"specialists"/name,sha)
    old=load(args.source,"cascade-lock.json")
    v1,_=glazed(args.v21_lock,lock["v21_sha256"])
    rows, ft, order, hashes, collection=assemble(args.source,args.run,"blind")
    train,val=[load(args.source,f"{s}.json")["rows"] for s in ("graft_train","graft_val")]
    require_disjoint(train,rows)
    require_disjoint(val,rows)
    if sorted(order)!=list(range(len(rows))):
        raise ValueError("Invalid frozen order")
    encoder=FrozenEncoder(MODEL)
    if encoder.fingerprint!=lock["encoder"]:
        raise ValueError("Frozen encoder changed")
    features=pre_records(rows,v21.embed(rows,encoder),lock["representation"],v1["pca"])
    pred=predict(rows,features,ft,lock["model"],old)
    table=v21.restore_tables(lock["model"]["tables"])
    groups={"overall":list(range(len(rows))),**{domain:[i for i,r in enumerate(rows) if r["domain"]==domain]
             for domain in sorted({r["domain"] for r in rows})}}
    out,rounds={},[]
    for pt in points():
        frozen=lock["locks"][pt.name]
        if pt.name.startswith("S4-"):
            # S4 compares all historical policies in one fixed final cost unit.
            choice=frozen["selection"]["v2.2b"]["certified"]["theta"]
            candidate=[execute(r,pred,pt,choice,table,"v2.2b") for r in rows]
            base=[realize(r,pt,"KEEP") for r in rows]
            fixed_cost=Point(pt.name,pt.alpha,{3:5,4:3,5:8,6:1})
            rounds.append((fixed_cost,candidate,base))
        else:
            out[pt.name],_=evaluate_point(rows,pred,pt,table,frozen,order,groups)
    write(dest,dict(points=out,rounds=round_sequence(rounds,order),
                    calibration_report=calibration_report(rows,pred,groups),specialist_blind_hashes=hashes,
                    collection=collection,lock_sha256=digest(lock_path.read_bytes()),paid_requests=0,
                    local_vllm_requests=0,token_scope="known completion tokens plus explicit missing calls",
                    certification_scope="fixed panel and pointwise tests; S4 disjoint preassigned slices"))


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("fit","blind"))
    for location in ("source","run","v21-lock"):
        p.add_argument("--"+location,type=Path,required=True)
    a=p.parse_args()
    if a.run.resolve()==a.source.resolve() or a.source.resolve() in a.run.resolve().parents:
        p.error("Use an independent P1 run directory")
    (fitting if a.phase=="fit" else blind)(a)


if __name__=="__main__":
    main()
