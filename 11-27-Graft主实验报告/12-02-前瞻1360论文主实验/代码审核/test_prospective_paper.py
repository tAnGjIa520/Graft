"""CPU-only tests for the prospective panel, collection contracts and frozen evaluation."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import build_prospective_panel as panel
import collect_prospective_base as local
import collect_prospective_commercial as commercial
import eval_prospective_paper as paper
from deepseek_flash_probe import BudgetStop
from test_graft_v3 import row, fake_reply


def tasks_fit():
    out = []
    for domain in panel.DOMAINS:
        for i in range(panel.COUNTS[domain]):
            prefix = f"{i%3+2}hop" if domain == "musique" else domain
            out.append({"id":f"{prefix}/{i}", "domain":domain, "difficulty":i%3,
                        "question":f"Synthetic item {domain} {i} " + "word "*((i%5)*150),
                        "source_split":"train"})
    return out


def fitted_rows(n=80):
    rng = np.random.default_rng(63)
    rows, x, tier, peers = [], {}, {}, {}
    for i in range(n):
        d = panel.DOMAINS[i%4]
        item = row(d,i,author=i%3,local=int(i%3==0 or i%5<2),glm=0)
        tid = item["id"]
        answers = item["arms"]["Base"]["answers"]
        for answer in answers:
            answer.update({"usage":{"prompt_tokens":300,"completion_tokens":100+i},
                           "elapsed_s":3.,"budget":4096,"finish":"stop"})
        item["specialists"] = {m:{kind:{"correct":int((i+j)%4!=1),"usage":{"completion_tokens":100+i%8}}
                                   for kind in ("last","single")}
                               for j,m in enumerate(commercial.MODELS)}
        item["s4_round"] = 1
        rows.append(item)
        x[tid] = rng.standard_normal(32)
        tier[tid] = {"mean_logprob":float(x[tid][1]),"multistep":1,"worker0":i%3==0,
                     "worker1":i%3==1,"worker2":i%3==2,"tier2_available":1}
        peers[tid] = {w:{**fake_reply(w,float(x[tid][w])), "context_status":"ok"} for w in range(3)}
    return rows,x,tier,peers


class PanelTests(unittest.TestCase):
    def test_exact_sizes_no_overlap_and_reproducible_seal(self):
        rows = tasks_fit()
        parts = panel.partition(rows)
        self.assertEqual(parts,panel.partition(list(reversed(rows))))
        report = panel.audit(parts,{"historical_985":[{"id":"h","question":"already-used"}]},rows)
        self.assertEqual([report["splits"][k]["n"] for k in (*panel.ADAPT,panel.BLIND)], [400,200,760])
        self.assertEqual([r["n"] for r in report["s4_rounds"].values()], [253,253,254])
        self.assertTrue(all(r["id"]==0 and r["question"]==0 for r in report["between_splits"].values()))

    def test_authentication_precedes_prospective_blind_disk_open(self):
        tasks = tasks_fit()
        parts = panel.partition(tasks)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"panel"
            panel.materialize(root,parts,panel.audit(parts,{},tasks))
            self.assertEqual(root.stat().st_mode & 0o777,0o700)
            manifest, seal = panel.read_manifest(root)
            self.assertEqual(manifest["splits"][panel.BLIND]["n"],760)
            blind = root/"sealed"/"prospective_blind.jsonl"
            original = Path.read_bytes
            reads = []

            def tracked(path):
                reads.append(path)
                return original(path)

            with patch.object(Path,"read_bytes",tracked):
                self.assertEqual(len(panel.read_split(root,"graft_train")),400)
                with self.assertRaisesRegex(ValueError,"policy-lock SHA"):
                    panel.read_split(root,panel.BLIND)
            self.assertNotIn(blind,reads)
            lock = root.parent/"locked.json"
            panel.write(lock,{"protocol":panel.LOCK_VERSION,"manifest_sha256":seal})
            lock_sha = panel.digest(lock.read_bytes())
            self.assertEqual(len(panel.read_split(root,panel.BLIND,lock_path=lock,lock_sha=lock_sha)),760)
            blind.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"Signature mismatch"):
                panel.read_split(root,panel.BLIND,lock_path=lock,lock_sha=lock_sha)

    def test_duplicate_normalized_question_rejected(self):
        rows = tasks_fit()
        rows[0]["question"] = rows[1]["question"].upper()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            panel.partition(rows)


class CollectionTests(unittest.TestCase):
    def test_real_step2_transport_unwraps_timing_cache_on_first_call_and_resume(self):
        from cache_replay import MODELS, SYSTEM
        from rollout import Workers
        from threading import BoundedSemaphore

        def fake_local_client(self,*args,**kwargs):
            self.models = dict(enumerate(MODELS[:3]))
            self.max_tokens = {domain:6144 if domain=="taco" else 4096 for domain in SYSTEM}
            self.gates = {role:BoundedSemaphore(1) for role in range(3)}
            self.http_clients = {role:SimpleNamespace(event_hooks={"response":[]}) for role in range(3)}

        worker_reply = ("<answer>2</answer>","stop",{"prompt_tokens":9,"completion_tokens":5},None,"server_final")
        with TemporaryDirectory() as tmp, patch.object(Workers,"__init__",fake_local_client), \
             patch.object(Workers,"_request_raw_buffered",return_value=worker_reply) as send:
            task = {"id":"dapo-temporary","domain":"dapo","question":"One plus one?"}
            root = Path(tmp)
            first = local.local_transport(root,"graft_train").call(task,0,0,"solve",[],3,"graft_train")
            cached = local.local_transport(root,"graft_train").call(task,0,0,"solve",[],3,"graft_train")
        self.assertEqual(first,cached)
        self.assertEqual(first["text"],worker_reply[0])
        self.assertEqual(first["usage"],worker_reply[2])
        self.assertGreaterEqual(first["elapsed_s"],0.)
        send.assert_called_once()

    def test_gpu_idle_requires_empty_and_low_memory(self):
        requested = []
        def query(args, *, memory="100", pids=""):
            requested.append(args)
            if "--query-gpu=uuid" in args:
                return "GPU-another\n" + local.PLANNER_GPU
            return memory if "--query-gpu=memory.used" in args else pids
        local.gpu_idle(query)
        self.assertEqual(requested[0],["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"])
        self.assertTrue(all(args[1]=="--id="+local.PLANNER_GPU for args in requested[1:]))
        with self.assertRaisesRegex(ValueError,"must be idle"):
            local.gpu_idle(lambda args:query(args,memory="355",pids="42"))
        with self.assertRaisesRegex(ValueError,"must be idle"):
            local.gpu_idle(lambda args:query(args,memory="129"))
        with self.assertRaisesRegex(ValueError,"must be idle"):
            local.gpu_idle(lambda args:query(args,pids="42"))
        with self.assertRaisesRegex(ValueError,"UUID is absent"):
            local.gpu_idle(lambda args:"GPU-another")

    def test_collect_host_exact_aliases_and_planner_child_visibility(self):
        for host in ("15311701-shpwx","rjob-a675255a49f6ff43-f61eb500bddbbf61-0"):
            with patch.object(local.platform,"node",return_value=host):
                local.assert_collect_host()
        for host in ("rjob-5b83cc8094bbc551-f61eb500bddbbf61-0","other-15311701-shpwx"):
            with patch.object(local.platform,"node",return_value=host), self.assertRaisesRegex(ValueError,"local worker host"):
                local.assert_collect_host()
        with patch.dict(local.os.environ,{"CUDA_VISIBLE_DEVICES":"3"}), patch.object(local,"gpu_idle") as idle:
            with self.assertRaisesRegex(ValueError,"reviewed physical GPU UUID"):
                local.run_planner_child(Path("/unused"),[])
            idle.assert_not_called()

    def test_model_configuration_and_scope(self):
        self.assertEqual([cfg.concurrency for cfg in commercial.MODELS.values()], [4,2,6,4])
        self.assertEqual([commercial.config("glm-5.4",s) for s in (*panel.ADAPT,panel.BLIND)], [540,270,2052])
        task = {"id":"t","domain":"taco","question":"Return one"}
        request = commercial.payload(task,"solve",[],commercial.MODELS[commercial.TRAP])
        self.assertEqual((request["model"],request["max_tokens"],request["reasoning_effort"]),("glm-5.3-flash",32,"low"))
        self.assertEqual(commercial.MODELS["deepseek-v4-pro"].max_tokens("taco"),6144)
        raw = [{"id":"t","domain":"taco","question":"Return one","arms":{"Base":{"state":"invalid_plan"}}}]
        self.assertEqual(commercial.targets([task],raw,"glm-5.4","graft_val","seal","gw"),[])
        self.assertEqual([t.arm for t in commercial.targets([task],raw,"glm-5.4",panel.BLIND,"seal","gw")],["single"])

    def test_budget_atomic_split_binding_and_unknown_cannot_retry(self):
        with TemporaryDirectory() as tmp, patch.object(commercial,"config",return_value=2):
            cache_path = Path(tmp)/"model.sqlite"
            a = commercial.budget_cache(cache_path,"glm-5.4","s","g","graft_train",["train-1","train-2"])
            reserved = a.reserve("train-1")
            with self.assertRaises(BudgetStop):
                a.reserve("train-1")
            a.complete(reserved,"transient",429,0.1)
            a.complete(a.reserve("train-1"),"completed",200,1,reply={"correct":1})
            self.assertEqual(a.get("train-1")["correct"],1)
            with self.assertRaises(BudgetStop):
                a.reserve("train-2")
            other = commercial.budget_cache(cache_path,"glm-5.4","s","g","graft_val",["val"])
            other.reserve("val")
            self.assertEqual(a.report()["http_attempts"],2)
            self.assertEqual(other.report()["http_attempts"],1)
            with self.assertRaisesRegex(ValueError,"changed across resume"):
                commercial.budget_cache(cache_path,"glm-5.4","s","g","graft_val",["different"])
            with self.assertRaisesRegex(ValueError,"different model or panel"):
                commercial.budget_cache(cache_path,"deepseek-v4-pro","s","g","graft_val",["val"])


class EvaluationTests(unittest.TestCase):
    def test_empirical_verify_skips_invalid_base_with_no_peer_records(self):
        train, _, _, peers = fitted_rows(6)
        invalid = row("taco",99)
        invalid["arms"]["Base"].update(state="invalid_plan",route=[],calls=[],answers=[],correct=0)
        eligible = paper.empirical_verify(train,peers)
        out = paper.empirical_verify([invalid,*train],{invalid["id"]:{},**peers})
        self.assertEqual(out,eligible)
        self.assertGreater(out["empirical_c"],0.)
        self.assertTrue(all(worker["verify_n"]==6 for worker in out["by_worker"].values()))

    def test_token_trap_uses_the_underlying_provider_tariff(self):
        weights = [f"{name}=0.05" for name in ("0","1","2",*commercial.STRONG)]
        self.assertEqual(paper.parse_tariffs(weights)[commercial.TRAP],.05)
        with self.assertRaisesRegex(ValueError,"Trap uses"):
            paper.parse_tariffs([*weights,f"{commercial.TRAP}=0.01"])

    def test_shared_cost_bound_and_missing_record_conservative(self):
        m = commercial.STRONG[0]
        price = paper.Price("p",.02,.1,paper.PRICE_GRADES,{}, {})
        last = paper.possible((m,),"last")
        base = paper.possible((),"base")
        self.assertEqual(paper.max_pair_gap(price,last,base),3.)
        switch = ("bypass",m,0)
        keep = paper.KEEP
        a = [{"correct":1,"cost":5.,"utility":.90,"action":switch},None]
        b = [{"correct":0,"cost":2.,"utility":-.04,"action":keep}]*2
        stats = paper.paired_evidence(a,b,price,last,base)
        self.assertEqual(stats["span"],1.06)
        self.assertEqual(stats["intended_n"],2)
        self.assertEqual(stats["utility_pairs"],1)
        self.assertEqual(stats["mcnemar"]["left_only"],1)
        token = paper.Price("t",.02,.1,paper.PRICE_GRADES,dict.fromkeys(("0","1","2",*commercial.MODELS),.01),{})
        self.assertAlmostEqual(paper.max_pair_gap(token,(switch,), (paper.KEEP,)),61.44)
        same_reply = (("cascade",m,2),)
        self.assertAlmostEqual(paper.max_pair_gap(token,same_reply,(switch,)),61.64)

    def test_joint_ts_reveals_only_selected_and_frozen_pass_stays_frozen(self):
        matcher = paper.MultiMatcher(([[1.,0.],[0.,1.],[-1.,0.]], [[0,1,-1],[1,0,1],[1,-1,0]]))
        scores, features = matcher.project([[1.,0.],[0.,1.]], .05)
        mask = np.array([[False,True,False],[True,False,False]])
        state = paper.deorch.Posterior(2)
        available = {(0,1):1,(1,0):0}
        seen = []

        def receive(i,a):
            seen.append((i,a))
            return available[i,a]

        self.assertEqual(paper.ts_actions(scores, features,mask,np.zeros_like(scores),state,
                                          np.random.default_rng(2),receive),[1,0])
        self.assertEqual(seen,[(0,1),(1,0)])
        prev = state.mean.copy()
        paper.ts_actions(scores,features,mask,np.zeros_like(scores),state,np.random.default_rng(2))
        np.testing.assert_array_equal(prev,state.mean)

    def test_stage_one_never_passes_a_prospective_split_to_loader(self):
        class TrainOnly(Exception):
            pass

        args = SimpleNamespace(panel=Path("/unused"),base_run=Path("/base"),commercial_run=Path("/paid"))
        opened = []
        def open_mock(p,b,c,split,seal):
            opened.append(split)
            if split not in panel.ADAPT:
                raise AssertionError("Attempted to open sealed data during lock")
            return ([],{},{},None,None)

        with patch.object(paper,"read_inputs",side_effect=open_mock), \
             patch.object(paper,"encode_rows",side_effect=TrainOnly):
            with self.assertRaises(TrainOnly):
                paper.lock_only(args,"seal")
        self.assertEqual(opened,list(panel.ADAPT))

    def test_s4_uses_last_promoted_strategy_as_baseline(self):
        groups = [1]*253+[2]*253+[3]*254
        rows = [{"id":str(i),"s4_round":r} for i,r in enumerate(groups)]
        cfg = {"theta":0.,"window":None}
        mode = paper.GRAFT[0]
        points = [{"graft_candidate":mode,"policies":{mode:cfg},
                   "price":paper.asdict(paper.Price("p",lam,0.,paper.PRICE_GRADES,{},{}))}
                  for lam in paper.S4_LAMBDAS]
        cases = {f"S4-R{i}":{"points":points} for i in (1,2,3)}
        first, second, third = commercial.STRONG[0],commercial.TRAP,commercial.STRONG[2]
        promoted = iter([True,False,True,False,True,False])
        baselines, deltas = [], []

        def plans(data,roster,*rest):
            return [("cascade",roster[-1],0)]*len(data.rows)

        def score(data,actions,p):
            return [{"correct":1,"cost":2.,"utility":.98,"action":a} for a in actions]

        def evidence(a,b,price,left,right,delta):
            baselines.append((price.lam,b[0]["action"][1]))
            deltas.append(delta)
            return {"certificate":{"passed":next(promoted)}}

        with patch.object(paper,"decisions",side_effect=plans), patch.object(paper,"realizations",side_effect=score), \
             patch.object(paper,"paired_evidence",side_effect=evidence):
            out = paper.sequence(SimpleNamespace(rows=rows),cases)
        self.assertEqual(baselines,[(.005,""),(.005,first),(.005,first),(.01,""),(.01,""),(.01,second)])
        self.assertEqual(deltas,[.025,.05/6,.05/12]*2)
        self.assertEqual([r["policy_after_gate"].split("/")[0] for r in out["0.005"]["rounds"]],["R1","R1","R3"])
        self.assertEqual([r["policy_after_gate"].split("/")[0] for r in out["0.01"]["rounds"]],["Base","R2","R2"])

    def test_blind_switch_starts_after_the_boundary_and_failure_keeps_base(self):
        price = paper.Price("p",.01,0.,paper.PRICE_GRADES,{}, {})
        expert = commercial.STRONG[0]
        last = paper.possible((expert,),"last")
        keep = paper.possible((),"base")
        base = [{"correct":0,"cost":1.,"utility":-.01,"action":paper.KEEP} for _ in range(760)]
        candidate = [{"correct":1,"cost":4.,"utility":.96,"action":("bypass",expert,0)} for _ in base]
        evidence, full, shadow = paper.promotion(candidate,base,price,last,keep)
        stop = evidence["certificate"]["stop_n"]
        self.assertTrue(0<stop<len(base))
        self.assertIs(full,candidate)
        self.assertEqual(shadow[:stop],base[:stop])
        self.assertEqual(shadow[stop:],candidate[stop:])
        out, full, shadow = paper.promotion(base,base,price,keep,keep)
        self.assertIsNone(out["certificate"]["stop_n"])
        self.assertIs(full,base)
        self.assertIs(shadow,base)

    def test_real_crossfit_and_native_legacy_pipeline_on_synthetic_features(self):
        rows,x,tier,peers = fitted_rows(400)
        for item in rows:
            item["specialists"][commercial.TRAP]["last"]["correct"] = 0
        with patch.object(paper.v3.hybrid,"BASE_CV",(.1,)), patch.object(paper.v3.hybrid,"BRANCH_CV",(.1,)):
            features = paper.v3.records(rows,x,{paper.v3.cascade.TIERS[1]:tier},peers)
            graft = paper.fit_graft(rows,features)
            legacy = paper.fit_legacy(rows,x,tier)
        # Evaluate across the serialized JSON boundary without opening any files.
        models = json.loads(panel.canonical({"legacy":legacy,"graft":graft}))
        data = paper.PolicyData(rows,tier,peers,x,models)
        price = paper.Price("p",.01,.1,paper.PRICE_GRADES,{}, {})
        self.assertEqual(set(graft["glm-5.4"]["audit"]),set(paper.v3.OBSERVERS))
        self.assertEqual(len(data.old),len(rows))
        self.assertIn(paper.graft_route(rows[0],data,commercial.STRONG,price,paper.GRAFT[0],0.),
                      paper.by_policy_space(commercial.STRONG,paper.GRAFT[0]))
        for name in (paper.STATIC,*paper.V2):
            self.assertIn(paper.old_route(rows[0],data,commercial.STRONG,price,name,0.),
                          paper.by_policy_space(commercial.STRONG,name))
        train = paper.matchup(rows,x,commercial.STRONG)
        validate = paper.subset(data,range(20))
        with patch.object(paper,"THETA",(0.,None)), patch.object(paper,"WINDOWS",((.35,.65),)):
            lock = paper.tune_costs(train,validate,commercial.STRONG,price)
        point, scores = paper.workpoint(validate,commercial.STRONG,lock,train,paper.matchup(validate.rows,x,commercial.STRONG))
        self.assertEqual(point["scopes"]["overall"]["results"]["Base"]["n"],20)
        self.assertIn(paper.DEORCH[-1],scores)
        self.assertIn(paper.GRAFT_CERTIFIED,scores)
        self.assertIn(paper.GRAFT_SHADOW,scores)

    def test_no_positive_validation_gain_locks_base_for_all_policy_thresholds(self):
        rows,x,_,_ = fitted_rows(12)
        data = SimpleNamespace(rows=rows)
        roster = commercial.STRONG
        train = paper.matchup(rows,x,roster)
        price = paper.Price("p",.01,0.,paper.PRICE_GRADES,{}, {})
        with patch.object(paper,"THETA",(0.,None)), patch.object(paper,"WINDOWS",((.35,.65),)), \
             patch.object(paper,"k_actions",return_value=[paper.KEEP]*len(rows)), \
             patch.object(paper,"decisions",return_value=[paper.KEEP]*len(rows)), \
             patch.object(paper,"matching_score",return_value=0.), \
             patch.object(paper,"deorch_inputs",return_value=([],np.ones((len(rows),4)),np.zeros((len(rows),4)))):
            point = paper.tune_costs(train,data,roster,price)
        self.assertTrue(all(cfg["theta"] is None for cfg in point["policies"].values()))
        self.assertEqual(len(point["ts_validation_allowed"]),len(rows))


if __name__=="__main__":
    unittest.main()
