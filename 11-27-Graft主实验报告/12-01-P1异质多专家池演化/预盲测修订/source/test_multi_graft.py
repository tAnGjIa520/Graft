import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np

from cache_replay import grade_with_original
from collect_specialists import (Cache, LocalServer, DOMAINS, ROLE_MODELS, process_choice, strip_think, targets,
                                 verify_snapshot)
import hybrid as v21
from multi_graft import (FITTED_VARIANTS, GREEDY, Point, bypass_probability, choose_pre, choose_runtime, conditional,
                         direct_features, event_choice, execution_choice, execute, expected_actions,
                         fit_models, fit_psi, fit_representation, joint11, marginal,
                         points, pre_records, realize)
from run_p1_multi import calibration_report, control_lock, evaluate_point, fitting, round_sequence


def example(i=0, base=1, length=1):
    arm=dict(state="complete",correct=base,calls=[0]*length,route=[0]*length,
             answers=[dict(usage={"completion_tokens":10})]*length)
    return dict(id=f"t-{i}", question=f"Prompt {i}", domain=DOMAINS[i%4], probs=[-.2]*length,
                arms={"Base":arm,"last-API":{**arm,"correct":int(i%5!=0)}},
                specialists={str(r):{"single":{"correct":1,"usage":{"completion_tokens":40}},
                                     "last":{"correct":int((i+r)%5<3),"usage":{"completion_tokens":50}}}
                             for r in (3,4,5,6)})


def cdf():
    return v21.restore_tables({"0":{"delta_plain":[-4,-3],"delta_ver":[-5,-4],"can_verify":[True,False]},
                               "1":{"delta_plain":[3,4],"delta_ver":[4,5],"can_verify":[True,True]}})


def pre(local=.55):
    return dict(p0=local,steps=3,plain=.08,verifier=.03,legacy=.10,can_verify=True,experts={
        4:dict(marginal=local*.50+(1-local)*.72,rescue=.72,harm=.50,bucket=(.66,.51)),
        5:dict(marginal=local*.88+(1-local)*.46,rescue=.46,harm=.12,bucket=(.10,.40)),
        6:dict(marginal=local*.10+(1-local)*.01,rescue=.01,harm=.90,bucket=(.02,.95)),
    })


class Tests(unittest.TestCase):
    def test_plackett_frechet_marginals_and_odds(self):
        p, q = np.meshgrid([.001,.2,.5,.9,.999],[.001,.3,.6,.95,.999])
        np.testing.assert_allclose(joint11(p,q,1),p*q)
        for psi in (.001,.2,1.,3.,1000.):
            x=joint11(p,q,psi)
            self.assertTrue((x<=np.minimum(p,q)).all())
            self.assertTrue((x>=np.maximum(0,p+q-1)).all())
            np.testing.assert_allclose(x*(1-p-q+x),psi*(p-x)*(q-x),atol=1e-9,rtol=1e-6)
            r,h=conditional(p,q,psi)
            np.testing.assert_allclose(p*(1-h)+(1-p)*r,q)
        for psi in (1e-8,1,1e8):
            self.assertEqual(joint11(0,.9,psi),0)
            self.assertAlmostEqual(joint11(1,.9,psi),.9)
        with self.assertRaises(ValueError):
            joint11(.2,.3,-1)

    def test_plackett_fits_positive_association(self):
        y=np.repeat([0,1],100)
        z=y.copy()
        z[::17]=1-z[::17]
        self.assertGreater(fit_psi(y,z,np.full(len(y),.5),np.full(len(y),.5)),2.)

    def test_representation_is_fixed_and_train_only(self):
        rows=[example(i) for i in range(400)]
        x=np.random.default_rng(4).normal(size=(400,16))
        info=fit_representation(rows,x,split="graft_train")
        self.assertEqual(info,fit_representation(rows,x,split="graft_train"))
        self.assertEqual(np.asarray(info["centers"]).shape,(6,16))
        self.assertEqual(np.asarray(info["pca"]).shape,(4,16))
        with self.assertRaises(ValueError):
            fit_representation(rows,x,split="blind")
        legacy=v21.fit_pca(rows,x,split="graft_train")
        a=pre_records(rows[:1],x[:1],info,legacy)
        rows[0]["domain"]="altered"
        rows[0]["arms"]["Base"]["correct"]^=1
        b=pre_records(rows[:1],x[:1],info,legacy)
        self.assertEqual(a,b)
        self.assertAlmostEqual(sum(z for k,z in a["t-0"]["soft"].items() if k.startswith("cluster_")),1.)

    def test_nested_marginal_excludes_outer_labels(self):
        y=np.array([0,1]*30)
        folds=v21.split_folds(y)
        sets={"full":[dict(x=i%11,z=i%4) for i in range(len(y))],
              "soft":[dict(x=i%11) for i in range(len(y))]}
        model,p,outer=marginal(sets,y,folds)
        flipped=y.copy()
        flipped[folds==2]^=1
        np.testing.assert_array_equal(outer[2],marginal(sets,flipped,folds)[2][2])
        self.assertIn(model["feature_set"],sets)
        self.assertEqual(len(p),len(y))

    def test_fit_has_per_expert_copula_and_subset_audits(self):
        import cascade
        rows=[example(i,base=i%2) for i in range(80)]
        x=np.random.default_rng(8).normal(size=(400,12))
        train=[example(i,base=i%2) for i in range(400)]
        rep=fit_representation(train,x,split="graft_train")
        pr=pre_records(rows,x[:len(rows)],rep,v21.fit_pca(train,x,split="graft_train"))
        tf={g:{r["id"]:dict(signal=i%9,verifier_available=1) for i,r in enumerate(rows)}
            for g in cascade.TIERS[1:3]}
        fitted=fit_models(rows,pr,tf)
        for role in (3,4,5,6):
            self.assertGreater(fitted["experts"][str(role)]["psi"],0.)
            for event in ("rescue","harm"):
                audit=fitted["audit"][str(role)][event]
                self.assertEqual(audit["selected"],event_choice(audit["copula"],audit["direct"]))
                self.assertIn(audit["direct_feature_set"],{"soft_compact","legacy_compact","soft_full"})
                self.assertIn("subset_regression",audit)
        for item in fitted["execution"].values():
            self.assertEqual(item["selected"],execution_choice(item["base"],item["stack"]))

    def test_multiaction_uses_same_penalty_and_cost_units(self):
        point=Point("test",.15,{4:3,5:8,6:1})
        now=pre()
        theta=.025
        outcomes=expected_actions(now,point,theta,cdf())
        self.assertEqual(len(outcomes),5)
        keep,bypass,*_,cascade=outcomes
        self.assertAlmostEqual(keep[2],point.utility(now["p0"],3))
        self.assertAlmostEqual(bypass[2],point.utility(now["experts"][4]["marginal"],5)-theta)
        utility=0.
        for label in (0,1):
            for shift in cdf()[str(label)]["delta_plain"]:
                score=1/(1+np.exp(-(v21.logits(now["p0"])+shift)))
                gains=[]
                for m,k in point.costs.items():
                    e=now["experts"][m]
                    gains.append(((1-point.alpha)*((1-score)*e["rescue"]-score*e["harm"])
                                  -point.alpha*(point.cap(3+k)-point.cap(3))-theta,m))
                gain, m=max(gains)
                if gain<0:
                    reward,cost,penalty=label,3,0
                else:
                    branch=now["experts"][m]
                    reward=1-branch["harm"] if label else branch["rescue"]
                    cost,penalty=3+point.costs[m],theta
                utility+=(now["p0"] if label else 1-now["p0"])*float(point.utility(reward,cost)-penalty)/2
        self.assertAlmostEqual(utility,cascade[2])
        self.assertEqual(len(expected_actions(now,point,theta,cdf(),allow_cascade=False)),4)
        self.assertEqual(float(point.cap(40)),1.)

    def test_direct_selection_and_execution_tie_break_are_oof_only(self):
        self.assertEqual(event_choice({"brier":.21},{"brier":.20}),"direct")
        self.assertEqual(event_choice({"brier":.2},{"brier":.2}),"copula")
        self.assertEqual(execution_choice({"oof_brier":.20,"oof_auroc":.7},
                                          {"oof_brier":.20,"oof_auroc":.8}),"stack")
        self.assertEqual(execution_choice({"oof_brier":.19,"oof_auroc":.6},
                                          {"oof_brier":.2,"oof_auroc":.8}),"base")

    def test_features_are_label_free_and_bypass_uses_selected_conditionals(self):
        compact=dict(multistep=1,worker0=0,worker1=1,worker2=0)
        soft={**compact,"cluster_0":.3}
        full={**soft,"pca_0":-.5}
        vals=direct_features([soft],[full],[.4])
        self.assertEqual(set(vals["legacy_compact"][0]),set(compact)|{"logit_p0"})
        self.assertEqual(set(vals["soft_compact"][0]),set(soft)|{"logit_p0"})
        self.assertEqual(set(vals["soft_full"][0]),set(full)|{"logit_p0"})
        item=pre()
        item["experts"][4]["marginal"]=.99
        pt=Point("unit",.15,{4:3})
        keep,bypass=expected_actions(item,pt,.02,cdf(),allow_cascade=False)
        self.assertAlmostEqual(bypass[2],pt.utility(bypass_probability(.55,.72,.50),5)-.02)
        self.assertNotAlmostEqual(bypass[2],pt.utility(.99,5)-.02)

    def test_trap_is_ignored_in_joint_pool(self):
        pt=Point("s3",.15,{4:3,5:8,6:1})
        item=pre()
        roles=(4,5,6)
        targets,_,_=choose_runtime([.01,.2,.5,.9,.999],3,
            [item["experts"][r]["rescue"] for r in roles],[item["experts"][r]["harm"] for r in roles],pt,.01)
        self.assertNotIn(6,targets)
        self.assertNotEqual(choose_pre(item,pt,.01,cdf(),"v2.2b")[1],6)
        self.assertEqual(choose_pre(item,Point("s2",.15,{6:1}),.04,cdf(),"v2.2b"),("KEEP",0))

    def test_exact_cost_and_token_scope(self):
        pt=Point("test",.15,{4:3})
        row=example(1,length=3)
        vals=[realize(row,pt,"KEEP"),realize(row,pt,"BYPASS",4),realize(row,pt,"CASCADE",4,1)]
        self.assertEqual([v["cost"] for v in vals],[3,5,7])
        self.assertEqual([v["tokens"] for v in vals],[30,70,80])
        self.assertEqual([v["token_usage_missing"] for v in vals],[0,0,1])

    def test_round_certification_uses_disjoint_rows_and_previous_deployment(self):
        p=[Point(f"S4-r{i}",.15,{3:5,4:3,5:8,6:1}) for i in (1,2,3)]
        base=[dict(correct=0,cost=1,tokens=0,token_usage_missing=0,role=0,check=0,action="KEEP",escalate=0)]*384
        gain=[{**r,"correct":1} for r in base]
        result=round_sequence([(p[0],gain,base),(p[1],base,base),(p[2],gain,base)],list(range(384)))
        self.assertEqual([r["n"] for r in result],[128,128,128])
        self.assertEqual([r["deployed_candidate"] for r in result],[True,False,False])
        self.assertEqual(result[-1]["deployed"]["accuracy"],1.)
        self.assertLess(sum(r["delta"] for r in result),.05)
        checks=[]
        def trace(trial,previous,pt,sample,risk):
            checks.append((previous,set(sample),risk))
            return dict(passed=pt.name=="S4-r1")
        with patch("run_p1_multi.certify",side_effect=trace):
            round_sequence([(p[0],gain,base),(p[1],base,base),(p[2],gain,base)],list(range(384)))
        self.assertTrue(all(not (x[1]&y[1]) for i,x in enumerate(checks) for y in checks[i+1:]))
        self.assertIs(checks[2][0],gain)

    def test_offline_no_network_sockets(self):
        code="""from run_v21 import disable_network
import socket
disable_network()
for family in (socket.AF_INET,socket.AF_INET6):
    try: socket.socket(family)
    except PermissionError: continue
    raise SystemExit(2)
"""
        subprocess.run([sys.executable,"-c",code],check=True,timeout=10)

    def test_qwq_reasoning_and_grading(self):
        self.assertEqual(strip_think("<think>wrong</think>\n<answer>42</answer>"),
                         ("<answer>42</answer>",False,1))
        self.assertEqual(strip_think("template supplied opening </think> OK"),("OK",False,1))
        self.assertEqual(strip_think("<think>truncated <answer>42</answer>"),
                         ("<think>truncated <answer>42</answer>",True,0))
        c={"message":{"reasoning_content":"some reasoning","content":""},"finish_reason":"length"}
        self.assertEqual(process_choice(5,c),("<think>some reasoning",True,0))
        c["finish_reason"]="stop"
        self.assertEqual(process_choice(5,c),("<think>some reasoning",True,0))
        path=Path(os.environ["GRAFT_P1_SCORE_SCRIPT"])
        sys.path.insert(0,str(path.parent))
        answer,*_=strip_think("<think><answer>11</answer></think><answer>42</answer>")
        self.assertEqual(grade_with_original(path,dict(domain="dapo",answer=42),answer),1)
        code,*_=strip_think("<think>plan</think>\n```python\nprint(42)\n```")
        self.assertEqual(grade_with_original(path,dict(domain="taco",tests=[["","42"]]),code),1)

    def test_cache_content_resume_and_local_decode_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"test.sqlite"
            c=Cache(p)
            c.save("k",{"v":1})
            self.assertEqual(Cache(p).get("k"),{"v":1})
            c.save("k",{"v":2})
            self.assertEqual(c.get("k"),{"v":1})
        qwq=LocalServer(5,32768)
        trap=LocalServer(6,32768)
        row=example(1)
        a=qwq.payload(row,[],0)
        b=trap.payload(row,[],2)
        self.assertEqual(a["max_tokens"],8192)
        self.assertEqual(b["seed"]-a["seed"],2)
        self.assertEqual(b["chat_template_kwargs"],{"enable_thinking":False})

    def test_fit_opens_only_train_and_validation(self):
        seen=[]
        def only_training(_,__,split):
            seen.append(split)
            return [],{},None,{},{}
        args=Mock(run=Path("/tmp/none/graft-p1"))
        with patch("run_p1_multi.load"), patch("run_p1_multi.glazed",return_value=({}, "test")), patch(
                "run_p1_multi.assemble",side_effect=only_training), patch("run_p1_multi.require_disjoint",side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError,"stop"):
                fitting(args)
        self.assertEqual(seen,["graft_train","graft_val"])

    def test_locked_point_emits_strong_controls_and_certificate(self):
        import multi_graft
        rows=[example(i,base=i%2) for i in range(32)]
        for r in rows:
            r["arms"]["all-API"]={**r["arms"]["Base"],"calls":[3]}
        rows[0]["specialists"]["3"]["single"]=None
        point=Point("s1",.15,{3:5,4:3,5:8})
        controls=control_lock(rows,point)
        self.assertEqual(controls["common_single_validation_n"],31)
        rows[0]["specialists"]["3"]["single"]={"correct":1,"usage":{"completion_tokens":80}}
        predictions={r["id"]:pre() for r in rows}
        for r in rows:
            predictions[r["id"]]["experts"][3]=dict(marginal=.65,rescue=.50,harm=.15,bucket=(.4,.2))
            for expert in predictions[r["id"]]["experts"].values():
                expert["copula_rescue"]=expert["rescue"]
                expert["copula_harm"]=expert["harm"]
        frozen=dict(controls=controls,selection={arm:{
            "certified":dict(theta=1e6,rate=0.),"uncertified":dict(theta=.04,rate=.50)}
            for arm in FITTED_VARIANTS})
        out, arms=evaluate_point(rows,predictions,point,cdf(),frozen,list(range(32)),
                                 {"overall":list(range(32))})
        self.assertTrue({"Single-New-r3","Last-New-r4","Best Single-New",
                         "Best Last-New","All-GLM","Domain-Bandit","Certified v2.2b",
                         "Uncertified v2.2b","Static Pre-Exec Multi-Graft"}<=set(arms))
        self.assertEqual(out["deploy"],"Base")
        self.assertIn(GREEDY,arms)
        self.assertEqual(arms[GREEDY],[execute(r,predictions,point,0.,cdf(),"v2.2b") for r in rows])
        self.assertEqual(set(out["paired"]["v2.2b"]),
                         {"Base","Best Single-New","Best Last-New","Domain-Bandit","Static Pre-Exec Multi-Graft"})
        self.assertEqual(out["results"]["overall"]["scores"]["Certified v2.2b"]["n"],32)

    def test_calibration_report_conditional_denominators(self):
        rows = [example(i,base=i%2) for i in range(4)]
        pred = {r["id"]: {"experts": {role: dict(marginal=.5,implied_marginal=.425,rescue=.25,harm=.4)
                                      for role in (3,4,5,6)}} for r in rows}
        report = calibration_report(rows,pred,{"overall":list(range(4)),"one":[0]})
        self.assertEqual(report["3"]["overall"]["marginal"]["n"],4)
        self.assertEqual(report["3"]["overall"]["rescue"]["n"],2)
        self.assertEqual(report["3"]["overall"]["harm"]["predicted_mean"],.4)
        self.assertIsNone(report["3"]["one"]["harm"]["observed_mean"])

    def test_synthetic_stage_points_and_model_metadata(self):
        sets=points()
        self.assertEqual(len(sets),31)
        self.assertEqual(len({pt.name for pt in sets}),31)
        for role in ROLE_MODELS:
            self.assertTrue(verify_snapshot(role))


if __name__=="__main__":
    unittest.main()
