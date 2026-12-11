from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import unittest
from unittest.mock import patch

import httpx
import numpy as np

import collect_peer_verify as collector
import eval_graft_v3_iid as v3


def fake_reply(worker, score=1.):
    return {"worker":worker,"protocol":collector.PROTOCOL,"score":score,"yes_seen":True,"no_seen":True,
            "prompt_tokens":100,"elapsed_s":.2,"prefill_s":None}


def row(domain, i, author=0, local=1, glm=0):
    return {"id":f"{domain}-{i}","domain":domain,"question":f"Synthetic reasoning item {domain}-{i}",
            "probs":[-.5,-.7],"arms":{
                "Base":{"state":"complete","route":[(author+1)%3,author],"calls":[(author+1)%3,author],
                        "correct":local,"answers":[{"text":"first"},{"text":"last"}]},
                "last-API":{"state":"complete","calls":[(author+1)%3,3],"correct":glm},
                "Single-API":{"state":"complete" if i%3 else "cache_missing","calls":[3],"correct":glm},
                "all-API":{"state":"complete","calls":[3,3],"correct":glm},
            }}


class CollectionTests(unittest.TestCase):
    def test_exact_domain_free_prompt_hash_and_role_specific_thinking(self):
        r = row("dapo",0)
        first, body = collector.make_query(r,2)
        altered = {**r,"domain":"taco","id":"arbitrary"}
        self.assertEqual(collector.make_query(altered,2),(first,body))
        self.assertEqual(body["max_tokens"],1)
        self.assertEqual(body["temperature"],0.)
        self.assertTrue(body["logprobs"])
        self.assertEqual(body["top_logprobs"],20)
        self.assertEqual(body["chat_template_kwargs"],{"enable_thinking":False})
        self.assertNotIn("chat_template_kwargs",collector.make_query(r,1)[1])

    def test_aggregate_top_tokens_and_report_a_missing_variant(self):
        filler = [{"token":f"z{i}","logprob":-20-i} for i in range(18)]
        top = [{"token":"Yes","logprob":-1.},{"token":" yes","logprob":-2.},*filler]
        reply = {"choices":[{"logprobs":{"content":[{"top_logprobs":top}]}}],
                 "usage":{"completion_tokens":1,"prompt_tokens":45}}
        result = collector.parse_logprobs(reply,.1)
        yes = math.log(math.exp(-1)+math.exp(-2))
        self.assertAlmostEqual(result["score"],yes+37)
        self.assertTrue(result["yes_seen"])
        self.assertFalse(result["no_seen"])
        self.assertIsNone(result["prefill_s"])
        reply["usage"]["completion_tokens"]=2
        with self.assertRaisesRegex(ValueError,"exactly one"):
            collector.parse_logprobs(reply,.1)

    def test_cache_and_loopback_contract(self):
        seen=[]
        def respond(request):
            seen.append((request.method,request.url.host,request.url.port,request.url.path))
            return httpx.Response(200,json={"data":[]})
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            collector.trusted_local(client,1,"models")
            with self.assertRaises(ValueError):
                collector.trusted_local(client,3,"models")
            with self.assertRaises(ValueError):
                collector.trusted_local(client,1,"https://unapproved.example/v1/models")
        self.assertEqual(seen,[("GET","127.0.0.1",18102,"/v1/models")])
        with TemporaryDirectory() as directory:
            path=Path(directory)/"cache.sqlite"
            save=collector.Cache(path)
            save.save("same",fake_reply(2))
            save.save("same",fake_reply(0))
            self.assertEqual(collector.Cache(path,readonly=True).all(),{"same":fake_reply(2)})

    def test_context_preserves_question_ends_and_complete_answer(self):
        r=row("musique",0)
        r["question"]="UNCHANGED_HEAD"+" X"*900+" UNCHANGED_TAIL"
        answer="FULL PROPOSED ANSWER: "+("a"*64)
        r["arms"]["Base"]["answers"][-1]["text"]=answer
        length=lambda _,payload:len(payload["messages"][0]["content"])
        original=collector.fit_context(r,2,32768,length)
        protected=collector.fit_context(r,2,400,length)
        self.assertEqual(original.key,collector.make_query(r,2)[0])
        self.assertFalse(original.truncated)
        self.assertTrue(protected.truncated)
        self.assertEqual(protected,collector.fit_context(r,2,400,length))
        self.assertEqual(protected.original_key,original.key)
        self.assertNotEqual(protected.key,original.key)
        user=protected.payload["messages"][0]["content"]
        self.assertTrue(all(span in user for span in ("UNCHANGED_HEAD","UNCHANGED_TAIL",answer,collector.OMISSION)))
        self.assertLess(protected.sent_tokens+1,400)
        r["arms"]["Base"]["answers"][-1]["text"]=answer*25
        impossible=collector.fit_context(r,2,400,length)
        self.assertIsNone(impossible.payload)

    def test_context_rejection_is_classified_separately_from_other_http_errors(self):
        def response(_):
            return httpx.Response(400,json={"error":{"message":"maximum context length is 32768"}})
        with httpx.Client(transport=httpx.MockTransport(response)) as client:
            with self.assertRaises(collector.ContextLimitError):
                collector.trusted_local(client,0,"chat/completions","POST",{})

    def test_truncated_cache_index_is_bound_to_original_historical_prompt(self):
        r=row("taco",0)
        with TemporaryDirectory() as directory:
            path=Path(directory)/"peer-verify.sqlite"
            store=collector.Cache(path)
            originals={str(w):collector.make_query(r,w)[0] for w in collector.ROLES}
            keys={str(w):f"prepared-{w}" for w in collector.ROLES}
            for w in collector.ROLES:
                store.save(keys[str(w)],{**fake_reply(w),"truncated":True,"original_key":originals[str(w)]})
            ix={"protocol":collector.PROTOCOL,"source_sha":{f"{n}.json":v3.EXPECTED[f"{n}.json"]
                for n in collector.SPLITS},"rows":{r["id"]:{"answering_worker":0,"keys":keys,"original_keys":originals}}}
            (path.parent/"peer-verify-index.json").write_text(json.dumps(ix))
            self.assertTrue(v3.read_verification([r],path)[r["id"]][2]["truncated"])
            with self.assertRaisesRegex(ValueError,"frozen verification request"):
                v3.read_verification([{**r,"question":"Changed question"}],path)


class EvaluationTests(unittest.TestCase):
    def test_true_domains_and_grade_labels_do_not_enter_features(self):
        r=row("dapo",1,author=2,local=1,glm=0)
        key=r["id"]
        vec={key:np.zeros(8)}
        tele={v3.cascade.TIERS[1]:{key:{"mean_logprob":-.5,"domain_id":99,"correct":True}}}
        replies={key:{i:fake_reply(i,i+1.) for i in collector.ROLES}}
        expected=v3.records([r],vec,tele,replies)
        changed={**r,"domain":"taco","arms":{**r["arms"],"Base":{**r["arms"]["Base"],"correct":0}}}
        altered=v3.records([changed],vec,tele,replies)
        self.assertEqual({k:v for k,v in expected[key].items() if k!="embedding"},
                         {k:v for k,v in altered[key].items() if k!="embedding"})
        self.assertNotIn("domain_id",expected[key][v3.TIER])
        aligned=v3.peer_features(2,[1.,2.,3.])
        self.assertEqual(aligned["Self-Verify"]["self_cal_logit"],3.)
        self.assertEqual([aligned["2-Peer"][f"peer{i}_cal_logit"] for i in (0,1)],[1.,2.])
        self.assertNotIn("self_cal_logit",aligned["2-Peer"])

    def test_worker_scale_and_bias_are_calibrated_separately(self):
        x=np.linspace(-2,2,80)
        y=(x>0.).astype(int)
        scales=(1.,4.2,2.2)
        biases=(.5,-3.,1.)
        items=[{"worker_raw":{w:{"score":scales[w]*a+biases[w],"has_yes":1,"has_no":1}
                             for w in collector.ROLES}} for a in x]
        models=v3.calibrate_workers(items,y)
        predicted=[v3.hybrid.probability(models[w],[r["worker_raw"][w] for r in items]) for w in collector.ROLES]
        np.testing.assert_allclose(predicted[0],predicted[1],atol=1e-8)
        np.testing.assert_allclose(predicted[0],predicted[2],atol=1e-8)
        aligned=v3.peer_features(0,[float(v3.logit(p[68])) for p in predicted])
        self.assertAlmostEqual(aligned["2-Peer"]["peer_cal_diff"],0.,places=7)

    def test_compact_capability_excludes_all_384_raw_embedding_dimensions(self):
        item={"pre":{f"minilm_{i}":0. for i in range(384)},"structure":{
            "planned_steps":2,"question_log_length":1.,"role_0":1,"role_1":0,"role_2":0}}
        s={"pre":.4,"glm_pre":.65,v3.TIER:.42,"det":dict.fromkeys(v3.OBSERVERS,.6),
           "peers":v3.peer_features(0,[.3,.5,.7]),"clusters":np.ones(6)/6}
        for observer in v3.OBSERVERS:
            x=v3.capability_features([item],[s],observer)[0]
            self.assertIn(len(x),(15,18))
            self.assertFalse(any(key.startswith("minilm_") for key in x))
            self.assertAlmostEqual(x["delta_logit"],float(v3.logit(.6)-v3.logit(.4)))
        for name in v3.FUSIONS:
            fusion=v3.observer_features(s,name)
            self.assertIn("tier_cal_logit",fusion)
            self.assertFalse(set(v3.TIER_FIELDS)&fusion.keys())

    def test_outer_heldout_labels_do_not_change_stack_or_capability_predictions(self):
        rng=np.random.default_rng(84)
        embeds=rng.normal(size=(80,8))
        items=[{"structure":{"planned_steps":2},"pre":{"one":float(a[0])},"embedding":a,
                v3.TIER:{"mean_logprob":float(a[1])},"author":i%3,
                "worker_raw":{w:{"score":float(a[2+w])*(w+1),"has_yes":1,"has_no":1}
                              for w in collector.ROLES}} for i,a in enumerate(embeds)]
        y=np.arange(80)%2
        ym=np.asarray(rng.random(80)>.4,dtype=int)
        folds=v3.hybrid.split_folds(y)
        held=np.flatnonzero(folds==0)
        xhold=[items[i] for i in held]
        y2,ym2=y.copy(),ym.copy()
        y2[held]=1-y2[held]
        ym2[held]=1-ym2[held]
        group=tuple(f for f in range(5) if f!=0)
        outputs=[]
        with patch.object(v3.hybrid,"BASE_CV",(.1,)):
            for a,b in ((y,ym),(y2,ym2)):
                cf=v3.CrossFit(items,a,b,folds)
                s=cf.stacked(group).predict(xhold)
                base=np.asarray([t["det"][v3.FUSION] for t in s])
                models=cf.capability(group)
                outputs.append((base,models[v3.FUSION].both(v3.capability_features(xhold,s,v3.FUSION),base)))
        np.testing.assert_array_equal(outputs[0][0],outputs[1][0])
        for key in ("joint","conditional"):
            np.testing.assert_array_equal(outputs[0][1][key],outputs[1][1][key])

    def test_cost_sensitive_actions_and_paired_missing_single(self):
        r=row("taco",0)
        u5=v3.Utility(5,.2,lam=.02)
        u20=v3.Utility(20,.2,lam=.02)
        p={"pre":.4,"glm_pre":.60,"det":{v3.TIER:.60,v3.FUSION:.4},
           "glm_exec":{v3.TIER:.6,v3.FUSION:.60}}
        self.assertEqual(v3.inference_action(p,2,u5,0.,"Static Pre-Exec",{}),("BYPASS",False,0))
        self.assertEqual(v3.inference_action(p,2,u20,0.,"Static Pre-Exec",{}),("KEEP",False,0))
        self.assertEqual(v3.inference_action(p,2,u5,0.,"Graft v3 (Selective-Verify)",{},(.35,.65))[2],2)
        self.assertEqual(v3.inference_action(p,2,u5,0.,"Graft v3 (Selective-Verify)",{},(.45,.55))[2],0)
        self.assertEqual(v3.cascade_outcome(r,u5,True,2),(0,7.4,2,1,"CASCADE"))
        self.assertIsNone(v3.fixed_row(r,u5,"Single-GLM-low"))
        b=[v3.keep(r,u20),v3.keep(r,u20)]
        a=[v3.cascade_outcome(r,u20,True,2),None]
        stat=v3.paired_stats(a,b,u20)
        self.assertEqual(stat["n"],1)
        self.assertEqual(stat["accuracy_delta"],-1.)
        self.assertAlmostEqual(stat["cost_saved"],-20.4)

    def test_hybrid_selective_cost_is_shared_by_forecast_and_actual_route(self):
        det={v3.TIER:.55,v3.FUSION1:.35}
        pg={v3.TIER:.4,v3.FUSION1:.95}
        pred={"pre":.45,"glm_pre":.45,"det":det,"glm_exec":pg,"neighbours":np.array([0,1])}
        fit={"oof":{"pre":np.array([.45,.45]),"glm_pre":np.array([.45,.45]),
                    v3.TIER:np.array([.55,.1]),v3.FUSION1:np.array([.35,.15])},
             "head_oof":{v3.TIER:np.array([.40,.25]),v3.FUSION1:np.array([.95,.45])}}
        window=(.35,.65)
        u1,u2=v3.Utility(5,.2,lam=.05),v3.Utility(5,.5,lam=.05)
        low,checks=v3.hybrid_future(pred,2,u1,0.,fit,v3.FUSION1,window)
        high,_=v3.hybrid_future(pred,2,u2,0.,fit,v3.FUSION1,window)
        self.assertEqual(checks,.5)
        self.assertAlmostEqual(low-high,.0075)
        self.assertEqual(v3.inference_action(pred,2,u1,0.,v3.HYBRID_SELECTIVE,fit,window),
                         ("CASCADE",True,1))
        outside={**pred,"det":{**det,v3.TIER:.1},"glm_exec":{**pg,v3.TIER:.25}}
        self.assertEqual(v3.inference_action(outside,2,u1,0.,v3.HYBRID_SELECTIVE,fit,window),
                         ("CASCADE",False,0))
        for name,count in ((v3.FUSION1,1),(v3.FUSION,2),(v3.FUSION3,3)):
            p={**pred,"det":{name:.4},"glm_exec":{name:.7}}
            self.assertEqual(v3.inference_action(p,2,u1,0.,f"Cascade / {name}",fit)[2],count)

    def test_pareto_envelope_and_matched_cost_statistics(self):
        points=[(1.,.5),(2.,.57),(3.,.7),(4.,.69),(5.,.8)]
        actual=v3.curve_metrics(points,1,5,.65,2,.60)
        self.assertIn((2.,.57),actual["pareto"])
        self.assertNotIn((2.,.57),actual["mixture_frontier"])
        self.assertAlmostEqual(actual["cost_to_match_last"],2.5)
        self.assertAlmostEqual(actual["accuracy_gain_at_single_cost"],0.)
        self.assertAlmostEqual(actual["auacc"],2.7)

    def test_empirical_verify_cost_uses_training_ids_and_keeps_prefill_missing(self):
        inside,outside=row("dapo",1),row("dapo",2)
        records={inside["id"]:{r:fake_reply(r) for r in collector.ROLES},
                 outside["id"]:{r:{**fake_reply(r),"elapsed_s":100.} for r in collector.ROLES}}
        history=[{"task_id":task["id"],"worker":r,"arm":"pure","seconds":seconds,
                  "prompt_tokens":190,"completion_tokens":10}
                 for task,seconds in ((inside,2.),(outside,99.)) for r in collector.ROLES]
        result=v3.empirical_cost([inside],records,history)
        self.assertAlmostEqual(result["empirical_c"],.1)
        self.assertAlmostEqual(result["by_worker"]["0"]["token_ratio"],.505)
        self.assertIsNone(result["by_worker"]["0"]["median_verify_prefill_s"])

    def test_real_training_and_validation_lock_with_synthetic_five_seed_panel(self):
        rng=np.random.default_rng(836)
        items=[row(d,i,i%3,int(rng.random()<.55),int(rng.random()<.65))
               for d,size in v3.DOMAIN_TEST.items() for i in range(150+size)]
        tier={r["id"]:{"mean_logprob":float(rng.normal()),"verifier_available":1} for r in items}
        telemetry={name:tier for name in v3.cascade.TIERS[:3]}
        vectors={r["id"]:rng.normal(size=10) for r in items}
        verification={r["id"]:{role:fake_reply(role,float(rng.normal())) for role in collector.ROLES} for r in items}
        shared=v3.records(items,vectors,telemetry,verification)
        for seed in v3.SEEDS:
            s=v3.stratify(items,seed)
            self.assertEqual([len(s.train),len(s.val),len(s.test)],[400,200,385])
            self.assertEqual(len({r["id"] for r in s.train+s.val+s.test}),985)
        split=v3.stratify(items,v3.SEEDS[0])
        phases=[]
        def predict(rows,*args):
            phases.append("val" if rows is split.val else "test")
            return predict_core(rows,*args)
        def lock(*args):
            phases.append("lock")
            return lock_core(*args)
        predict_core,lock_core=v3.frozen_prediction,v3.lock_point
        with patch.object(v3.hybrid,"BASE_CV",(.1,)), \
                patch.object(v3,"LAMBDAS",(.005,)),patch.object(v3,"KAPPAS",(5,)), \
                patch.object(v3,"VERIFY_COSTS",(.2,)),patch.object(v3,"OLD_POINTS",((.15,5),)), \
                patch.object(v3,"THRESHOLDS",(0.,.02,math.inf)), \
                patch.object(v3,"frozen_prediction",side_effect=predict),patch.object(v3,"lock_point",side_effect=lock):
            result=v3.run_seed(split,shared,vectors,telemetry,verification,[])
        self.assertEqual(phases,["val","lock","lock","test"])
        self.assertEqual(result["training_n"],400)
        self.assertEqual(set(result["execution_detector"]["test"]),set(v3.OBSERVERS))
        self.assertEqual(set(result["capability_train_oof"][v3.FUSION]["brier"]),{"joint","conditional"})
        self.assertEqual(set(result["capability_train_oof"][v3.FUSION]["auroc"]),{"joint","conditional"})
        point=result["points"][0]
        self.assertEqual(point["results"]["overall"]["Base"]["n"],385)
        self.assertLess(point["results"]["Single-GLM-matched"]["Base"]["n"],385)
        self.assertEqual(point["paired"]["Graft v3 (Hybrid)"]["Last-GLM-low"]["n"],385)
        aggregated=v3.aggregate([result])
        self.assertEqual(len(aggregated["points"]),2)
        self.assertTrue(v3.canonical(result))
        self.assertTrue(v3.canonical(aggregated))


if __name__=="__main__":
    unittest.main()
