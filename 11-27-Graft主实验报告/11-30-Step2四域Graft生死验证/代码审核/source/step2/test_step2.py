import concurrent.futures
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
import torch
import httpx

from driver import OP,FROZEN,V2,LIMITS,budget_audit
from executor import Engine,Transport,rl_reward
from experiment import adapt,blind,load_locked
from fugu_ultra_repro.conductor import parse_workflow,worker_messages
from fugu_ultra_repro.workflow import Step
from fugu_ultra_repro.graft.features import HashedFeatures
from fugu_ultra_repro.graft.head import BayesianHead
from heldout_baselines import DIRECT_TASK,direct_plan
from method import bandit,dataset,matched,control
from planner import content,role_logps
from protocol import DOMAINS,splits,validate
from responses import Responses,BudgetExceeded
from rollout import SYSTEM,WS_STOPS
from score import grade


class Fake:
    def __init__(self,store):self.store=store
    def call(self,t,k,w,sub,ctx,seed,stage,ceiling):
        payload=dict(model=('a','b','c','glm-5.3-flash')[w],messages=worker_messages(t['question'],sub,ctx),seed=seed)
        def reply():
            return '<answer>Y</answer>' if w==3 or int(t['id'][1:])%4==w else '<answer>N</answer>'
        return self.store.request(stage,t['id'],k,payload,w==3,reply,ceiling)
    def score(self,t,answer):return answer=='<answer>Y</answer>'


class Encoder:
    path='fixture'
    fingerprint='fixture'
    def __call__(self,texts):
        import hashlib
        return np.array([list(hashlib.sha256(t.encode()).digest()) for t in texts],dtype=float)


def fixture(offset,n):
    rows=[];plans=[]
    for i in range(offset,offset+n):
        t=dict(id=f'q{i}',domain=DOMAINS[i%4],question=f'Toy question {i}')
        text=direct_plan(i%3) if i%3==0 else f"model_id = [{i%3}, {(i+1)%3}]\nsubtasks = ['read {i}', 'answer']\naccess_list = [[],[0]]"
        rows.append(t);plans.append(dict(id=t['id'],text=text,valid=True,expanded=False,probs=[-.2]*len(parse_workflow(text,range(3)))))
    return rows,plans


class Step2Tests(unittest.TestCase):
    def test_real_splits_and_negative_controls(self):
        parts,_=splits(OP/'formal-qwen35-9b-16x8-s240-JwrjZtNS/train.jsonl.gz',FROZEN)
        self.assertEqual([len(v) for v in parts.values()],[960,600,400,200,385])
        for key in ('id','question'):
            bad=copy.deepcopy(parts)
            bad['graft_val'][0][key]=parts['graft_train'][0][key]
            with self.assertRaisesRegex(ValueError,'leakage'):validate(bad)

    def test_prompt_and_grade(self):
        tasks=[dict(id='q1',domain='taco',question='Double input',tests=[['2','4'],['3','6']]),
               dict(id='q2',domain='musique',question='where',answer='Paris',aliases=[]),
               dict(id='q3',domain='dapo',question='two',answer='2'),
               dict(id='q4',domain='logiqa',question='letter',answer='B')]
        answers=['print(int(input())*2)','<answer>Paris</answer>','<answer>2</answer>','<answer>B</answer>']
        for t,ans in zip(tasks,answers):
            w=Transport.__new__(Transport);w.max_tokens=dict.fromkeys(DOMAINS,4096);w.max_tokens['taco']=6144
            w.models={3:'glm-5.3-flash'};w.gates={3:__import__('threading').Semaphore(1)}
            with tempfile.TemporaryDirectory() as tmp:
                w.cache=Responses(tmp,1,{'fixture':1})
                sent=[]
                def handler(request):
                    sent.append(json.loads(request.content))
                    return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':ans}}]})
                with httpx.Client(base_url='https://mock.invalid',transport=httpx.MockTransport(handler)) as client:
                    w.http_clients={3:client}
                    reply=w.call(t,0,3,DIRECT_TASK,[],7,'fixture',None)
                    self.assertEqual(reply,w.call(t,0,3,DIRECT_TASK,[],9,'fixture',None))
                self.assertEqual(sent,[dict(model='glm-5.3-flash',temperature=.2,reasoning_effort='low',
                    messages=[dict(role='system',content=SYSTEM[t['domain']]),*worker_messages(t['question'],DIRECT_TASK,[])],
                    max_tokens=6144 if t['domain']=='taco' else 4096)])
                self.assertTrue(grade(t,reply))

    def test_devstral_empty_assistant_wire_and_key(self):
        import threading
        t=dict(id='x',domain='logiqa',question='Q',answer='B')
        context=[dict(subtask='upstream',answer='')]
        w=Transport.__new__(Transport);w.max_tokens={'logiqa':4096}
        w.models=dict(enumerate(('mistralai/Devstral-Small-2-24B-Instruct-2512','google/gemma-3-27b-it',
                                 'Qwen/Qwen3-32B','glm-5.3-flash')))
        w.gates={i:threading.Semaphore(1) for i in w.models}
        sent={}
        def capture(role,payload,*args,**kwargs):
            sent[role]=payload['messages']
            return ('','stop',None,None,'server_final')
        with tempfile.TemporaryDirectory() as tmp, patch.object(w,'_request_raw_buffered',side_effect=capture), patch.object(w,'_request_raw_stream',side_effect=capture):
            w.cache=Responses(tmp,1,{'test':1})
            for role in w.models:
                result=w.call(t,1,role,'answer',context,7,'test',None)
                self.assertEqual(result,'')
                self.assertFalse(grade(t,result))
                assistants=[m['content'] for m in sent[role] if m['role']=='assistant']
                self.assertEqual(assistants,[' ' if role==0 else ''])
            for file in Path(tmp).glob('*/*.json'):
                spec=json.loads(file.read_text())['request']
                role=next(i for i,m in w.models.items() if m==spec[3])
                self.assertEqual(spec[4],sent[role])
            self.assertEqual(context,[dict(subtask='upstream',answer='')])

    def test_negative_threshold_and_lazy_cache(self):
        from method import RouteTable,select,rewrite
        from fugu_ultra_repro.graft.utility import Utility
        row=dict(old=[0],steps=[Step('answer',0,())],base=dict(correct=1,calls=[0]))
        swapped=dict(correct=0,calls=[3])
        table=RouteTable(None,row,'validation')
        self.assertEqual(len(table),1)
        self.assertEqual(rewrite(None,row,1e6),[0])
        with patch('method.branch',return_value=swapped) as call, patch('method.rewrite',side_effect=lambda p,r,t:[0 if t==1e6 else 3]):
            best,curve=select(None,[row],[table],Utility(.15,5))
        self.assertTrue(all(v['mean']<0 for v in curve[:-1]))
        self.assertEqual(best['theta'],1e6)
        call.assert_called_once_with(None,row,[3],'validation')

    def test_production_dual_eos(self):
        from transformers import AutoConfig,AutoTokenizer
        from driver import BASE
        from train import planner_stop_token_ids
        from planner import generate
        tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
        cfg=AutoConfig.from_pretrained(BASE,local_files_only=True)
        stop=planner_stop_token_ids(cfg,tok)
        self.assertTrue({248044,248046}.issubset(stop))
        from transformers.tokenization_utils_base import BatchEncoding
        model=MagicMock();model.config=cfg
        model.generate.side_effect=RuntimeError('captured generate')
        with tempfile.TemporaryDirectory() as tmp, patch('transformers.AutoModelForCausalLM.from_pretrained') as load, patch.object(BatchEncoding,'to',lambda batch,*args:batch):
            load.return_value.to.return_value.eval.return_value=model
            with self.assertRaisesRegex(RuntimeError,'captured generate'):
                generate([dict(id='q0',question='toy')],BASE,False,Path(tmp),'test')
            self.assertEqual(model.generate.call_args.kwargs['eos_token_id'],stop)

    def test_refusal_accounting_cache_and_errors(self):
        from responses import REFUSAL_1301,canonical
        import threading,hashlib
        task=dict(id='q1',domain='logiqa',question='test',answer='B')
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);store=Responses(run/'responses',12,{'probe':10,'blind':2})
            worker=Transport.__new__(Transport)
            worker.cache=store;worker.models={3:'glm-5.3-flash'};worker.max_tokens={'logiqa':4096}
            worker.gates={3:threading.Semaphore(1)};worker.grade=grade
            status,code=400,'1301'
            def provider(req):
                return httpx.Response(status,json={'error':{'code':code,'message':'bad Bearer secret_token'}})
            with httpx.Client(base_url='https://fixture.invalid',transport=httpx.MockTransport(provider)) as client:
                worker.http_clients={3:client};engine=Engine(worker)
                result=engine.direct(task,7,'probe')
                self.assertEqual((result['answers'],result['valid'],result['correct'],result['calls']),([''],True,0,[3]))
                self.assertEqual(result,engine.direct(task,7,'blind'))
                self.assertEqual(store.count(),1)
                file=next(store.root.glob('*/*.json'))
                self.assertEqual(json.loads(file.read_text())['reply'],list(REFUSAL_1301))
                stats=store.audit()['content_filter_1301']
                self.assertEqual((stats['probe']['live'],stats['blind']['cache_hits'],stats['blind']['distinct_tasks']),(1,1,1))
                for status,code in [(400,'1210'),(403,'1301'),(400,1301)]:
                    with self.assertRaisesRegex(RuntimeError,f'status_code={status}.*{code}') as ctx:
                        engine.direct(dict(task,id=f'q-{status}-{code}'),7,'probe')
                    self.assertNotIn('secret_token',str(ctx.exception))
                # Recover a previously paid refusal only from its exact receipt and both ledger entries.
                spec=json.loads(file.read_text())['request'];key=hashlib.sha256(canonical(spec)).hexdigest()
                before=store.count()+1
                for _ in range(2):store.reserve('probe',key,None)
                (run/'probe-replay-79.json').write_text(json.dumps(dict(run=run.name,stage='probe',paid_before=before,
                    paid_after=before+1,status_code=400,provider_error_code='1301',successful_response_cached=False,
                    response_excerpt='{"error":{"code":"1301"}}',request_sha256=key)))
                file.unlink()
                worker.cache=Responses(store.root,12,store.limits)
                self.assertEqual(engine.direct(task,7,'probe'),result)
                self.assertEqual(store.count(),before+1)
                self.assertEqual(store.audit()['content_filter_1301']['probe']['from_replay_receipt'],1)

    def test_ordered_task_parallelism(self):
        import threading
        from contextlib import ExitStack
        from method import probes
        tasks,plans=fixture(0,8)
        def frozen_routes(rows,*args):
            base=[r['old'] for r in rows]
            return {'Base':base,'val-selected':[control(route,'last') for route in base]}
        def run(root,serial):
            root.mkdir()
            cache=Responses(root/'cache',5000,LIMITS)
            engine=Engine(Fake(cache))
            barrier=threading.Barrier(2)
            original=engine.branch
            def branch(task,*args,**kwargs):
                if not serial and args[3]=='base' and task['id'] in ('q0','q1'):barrier.wait(timeout=10)
                return original(task,*args,**kwargs)
            with ExitStack() as stack:
                if serial:
                    for name in ('method.ordered_map','experiment.ordered_map'):
                        stack.enter_context(patch(name,side_effect=lambda f,x:list(map(f,x))))
                stack.enter_context(patch.object(engine,'branch',side_effect=branch))
                stack.enter_context(patch('experiment.routes',side_effect=frozen_routes))
                data=dataset(tasks,plans,engine,'base')
                labels=probes(engine,data)
                (root/'locked.json').write_text('{}')
                results=blind(root,engine,data,data,({},{},{}),cache)
            return data,labels,results,cache.audit()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(run(root/'serial',True),run(root/'parallel',False))

    def test_cache_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=Responses(tmp,1,{'one':1,'two':1})
            p=dict(model='glm-5.3-flash',messages=[{'role':'user','content':'x'}],seed=12)
            def do(_):return store.request('one','x',0,p,True,lambda:'answer')
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                self.assertEqual(list(ex.map(do,range(12))),['answer']*12)
            self.assertEqual(store.request('two','x',0,p,True,lambda:1/0),'answer')
            with self.assertRaises(BudgetExceeded):store.request('two','x',0,dict(p,seed=1),True,lambda:1/0)
            self.assertEqual(store.count(),1)
            with self.assertRaises(ValueError):Responses(tmp,2,{'one':2})
            other=Responses(Path(tmp)/'second',3,{'probe':1,'later':2})
            with self.assertRaises(TimeoutError):
                other.request('probe','x',0,p,True,lambda:(_ for _ in ()).throw(TimeoutError()))
            with self.assertRaises(BudgetExceeded):
                other.request('probe','x',0,p,True,lambda:1/0)
            self.assertEqual(other.count(),1)
            eng=Engine(Fake(store));t=dict(id='q2',question='Q')
            steps=[Step('A',1,()),Step('B',0,(0,))]
            val=eng.branch(t,steps,[1,0],1,'one')
            with patch.object(eng.transport,'call',side_effect=AssertionError):
                self.assertIs(eng.branch(t,steps,[1,0],1,'one',val),val)

    def test_grouped_evidence_oof(self):
        rng=np.random.default_rng(27)
        f=HashedFeatures(range(3),16,'grouped')
        x=rng.normal(size=(120,f.bias_index+1));x[:,-1]=1
        y=.45*x[:,f.struct_slice.start]+rng.normal(0,.45,size=len(x))
        error=[[],[]]
        for ids in np.array_split(np.arange(len(y)),5):
            keep=np.ones(len(y),bool);keep[ids]=False
            for i,eb in enumerate((False,True)):
                head=BayesianHead.grouped(f,.001,empirical_bayes=eb).fit(x[keep],y[keep])
                error[i].extend((head.predict(x[ids])[0]-y[ids])**2)
                if eb:self.assertGreaterEqual(head.noise,.02)
        rms=np.sqrt(np.mean(error,axis=1))
        print('OOF RMSE fixed/grouped-EB',rms.tolist())
        self.assertLess(rms[1],rms[0])
        cut=x[:12];labels=y[:12]
        h=BayesianHead.grouped(f,.001,empirical_bayes=True).fit(cut,labels)
        cov=h.noise*np.eye(len(labels))+(cut/h.precision)@cut.T
        expected=-.5*(len(labels)*np.log(2*np.pi)+np.linalg.slogdet(cov)[1]+labels@np.linalg.solve(cov,labels))
        self.assertAlmostEqual(h.evidence_params['log_evidence'],expected,places=6)

    def test_expanded_and_logps(self):
        t=dict(id='q0',question='query')
        base=content(t,False)
        from p05 import render
        self.assertEqual(base,render(t,'balanced-v2'))
        four=content(t,True)
        self.assertIn('Model 0\nModel 1\nModel 2\nModel 3',four)
        import re,ast
        examples=re.findall(r'(?m)^model_id = (\[[0-3, ]+\])$',four)
        self.assertEqual(set(sum([ast.literal_eval(e) for e in examples],[])),set(range(4)))
        text='model_id = [0, 2]'
        self.assertEqual(role_logps(text,list(text),''.join,[-1]*len(text),[0,2]),[-1,-1])
        self.assertAlmostEqual(rl_reward(dict(valid=False,calls=[3],correct=0)),-.25)
        self.assertLess(rl_reward(dict(valid=True,calls=[3],correct=0)),0)

    def test_paid_backoff_is_bounded_and_accounted(self):
        import threading
        worker=Transport.__new__(Transport)
        worker.models={3:'glm-5.3-flash'};worker.gates={3:threading.BoundedSemaphore(4)}
        worker.max_tokens={'logiqa':4096};task=dict(id='q1',domain='logiqa',question='q')
        with tempfile.TemporaryDirectory() as tmp:
            for case,statuses,wanted_delays,expected in [
                ('recover',[429,429,200],[5,15],None),('bad',[400],[],RuntimeError),
                ('exhaust',[503]*5,[5,15,30,60],RuntimeError),('cap',[429],[5],BudgetExceeded)]:
                with self.subTest(case=case):
                    store=Responses(Path(tmp)/case,1 if case=='cap' else 5,{'blind':5})
                    worker.cache=store;sent=[]
                    def handler(request):
                        code=statuses[len(sent)];sent.append(json.loads(request.content))
                        body={'error':{'code':'1302' if code==429 else '1210'}} if code!=200 else {
                            'choices':[{'finish_reason':'stop','message':{'content':'answer'}}]}
                        return httpx.Response(code,json=body)
                    with httpx.Client(base_url='https://fixture.invalid',transport=httpx.MockTransport(handler)) as client, patch('executor.time.sleep') as sleep:
                        worker.http_clients={3:client}
                        def run():return worker.call(task,0,3,DIRECT_TASK,[],7,'blind',None)
                        if expected:
                            with self.assertRaises(expected):run()
                        else:
                            self.assertEqual(run(),'answer')
                            self.assertEqual(run(),'answer')
                        self.assertEqual([c.args[0] for c in sleep.call_args_list],wanted_delays)
                    self.assertEqual(len(sent),len(statuses))
                    self.assertTrue(all(v==sent[0] for v in sent))
                    self.assertEqual(store.count(),len(sent))
                    self.assertEqual(store.audit()['rate_limit_retries'],2 if case=='recover' else 0)
                    self.assertEqual(sum(store.audit()['retry_attempts_by_status'].values()),len(sent)-1)

    def test_explicit_missing_arm_blind_cli(self):
        import gzip,sys,driver
        from contextlib import ExitStack
        from heldout_table import sha
        from protocol import save
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);cache=Responses(root/'responses',5000,LIMITS);eng=Engine(Fake(cache))
            train=dataset(*fixture(0,32),eng,'base');val=dataset(*fixture(32,12),eng,'base')
            adapt(root,eng,train,val,Encoder(),cache,rloo_cap=2)
            tasks,plans=fixture(44,12)
            with gzip.open(root/'test.jsonl.gz','wt') as f:
                for row in tasks:f.write(json.dumps(row)+'\n')
            save(root/'preflight/split-audit.json',dict(test_sha=sha(root/'test.jsonl.gz')))
            (root/'continued').mkdir()
            (root/'continued/steps.jsonl').write_text(''.join(json.dumps(dict(step=i,policy_before='a',policy_after='b',
                master_before='a',master_after='b'))+'\n' for i in range(1,13)))
            with cache.connection() as con:
                con.executemany('insert into attempts values(?,?)',[('continued','fixture')]*601)
            transport=Fake(cache);transport.close=lambda:None
            for name,value in [('FROZEN',root),('Transport',lambda *_:transport),('FrozenEncoder',lambda *_:Encoder()),
                               ('INTERRUPTED_LOCK_SHA',sha(root/'locked.json')),('checkpoint',lambda *_:{'fingerprint':'base'})]:
                stack.enter_context(patch.object(driver,name,value))
            def invoke(stage,*args):
                with patch.object(sys,'argv',['driver',stage,'--run',str(root),'--max-api-calls','5000',*args]):driver.main()
            with self.assertRaisesRegex(RuntimeError,'missing validation or matched-training receipt'):invoke('blind')
            with patch.object(driver,'generate') as gen:
                invoke('blind-plans','--allow-missing-continued')
                gen.assert_called_once_with(tasks,driver.BASE,False,root/'plans/blind','base')
            with patch.object(driver,'load_plans',return_value=plans) as loader:
                invoke('blind','--allow-missing-continued')
                loader.assert_called_once_with(tasks,root/'plans/blind')
            report=json.loads((root/'blind-results.json').read_text())
            pf=json.loads((root/'blind-budget-preflight.json').read_text())
            self.assertTrue(pf['sufficient'])
            self.assertGreaterEqual(pf['upper'],cache.count('blind'))
            self.assertEqual(report['continued_arm'],'missing_interrupted_step13_http429')
            self.assertEqual(report['continued_training'],dict(steps_completed=12,paid_attempts=601))
            self.assertEqual(len(report['points']),8)
            for point,v in report['points'].items():
                names={'Base','Single-API','last-API','all-API','Domain-Bandit','Rate-Matched','struct-only','frozen-pca-16','val-selected'}
                if point in ('a0-k5','a0.15-k5'):names.update(('rloo','Rate-Matched-RLOO'))
                self.assertEqual(set(v['paired']),names)
                self.assertTrue(all(len(rows)==len(tasks) for rows in v['paired'].values()))
            self.assertEqual(report['sensitivity_relabel_paid_attempts'],0)
            with patch.object(driver,'INTERRUPTED_LOCK_SHA','bad'),self.assertRaisesRegex(ValueError,'digest'):
                invoke('blind-plans','--allow-missing-continued')

    def test_full_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=Responses(root/'cache',5000,LIMITS)
            eng=Engine(Fake(cache))
            train=dataset(*fixture(0,32),eng,'base');val=dataset(*fixture(32,12),eng,'base')
            data=dataset(*fixture(44,12),eng,'base')
            states=adapt(root,eng,train,val,Encoder(),cache,rloo_cap=2)
            locked=load_locked(root,Encoder())
            a=[r['old'] for r in data];target=[control(v,'last') for v in a];alt=matched(data,target)
            def strata(seqs):
                from collections import Counter
                return Counter((w,k==len(v)-1) for v,s in zip(a,seqs) for k,w in enumerate(v) if s[k]==3)
            self.assertEqual(strata(target),strata(alt))
            cont=copy.deepcopy(data)
            for r in cont:r['old']=[3]*len(r['old'])
            paid_before=cache.count()
            with patch.dict(cache.limits,blind=0):
                with self.assertRaisesRegex(RuntimeError,'blind preflight'):
                    blind(root,eng,data,cont,locked,cache)
            self.assertEqual(cache.count(),paid_before)
            self.assertFalse((root/'blind-start.json').exists())
            result=blind(root,eng,data,cont,locked,cache)
            preflight=json.loads((root/'blind-budget-preflight.json').read_text())
            self.assertLessEqual(cache.count()-paid_before,preflight['upper'])
            report=json.loads((root/'blind-results.json').read_text())
            self.assertEqual(report['sensitivity_relabel_paid_attempts'],0)
            primary=result['a0.15-k5']
            self.assertIn('Continued-DrGRPO',primary['scores'])
            self.assertIn('rloo',primary['certification'])
            self.assertEqual(len(result),8)
            self.assertEqual(set(primary['by_domain']),set(DOMAINS))
            self.assertTrue(primary['pareto'])
            receipt=json.loads((root/'locked.json').read_text())
            self.assertEqual(receipt['matched_calls'],cache.count('probe')+cache.count('rloo-main'))
