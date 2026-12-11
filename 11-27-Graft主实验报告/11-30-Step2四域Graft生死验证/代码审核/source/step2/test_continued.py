import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock,patch

import torch
from transformers import AutoModelForCausalLM
from test_lineb_v2 import toy_checkpoint
import train
from continued import prompts,RLWorkers
from executor import Engine
from heldout_baselines import direct_plan
from protocol import DOMAINS
from responses import BudgetExceeded,Responses
from test_step2 import Fake


class ContinuedTests(unittest.TestCase):
    def test_two_stopping_conditions_and_schedule(self):
        from continued import training_receipt,lr_at_budget
        def receipt(n,paid,change=True):
            records=[dict(step=i+1,policy_before='a',policy_after='b' if change else 'a',master_before='a',master_after='b') for i in range(n)]
            return training_receipt(records,dict(completed=True,optimizer_steps=n),paid,954)
        self.assertEqual(receipt(2,954)['stop_reason'],'matched_paid_budget')
        self.assertEqual(receipt(40,0)['stop_reason'],'step_horizon')
        for n,paid,change in [(39,100,True),(40,955,True),(40,0,False),(0,954,False)]:
            with self.assertRaises(ValueError):receipt(n,paid,change)
        self.assertGreater(lr_at_budget(1,1,40,0,1000),0)
        self.assertEqual(lr_at_budget(1,20,40,0,1000),lr_at_budget(1,1,40,500,1000))
        self.assertEqual(lr_at_budget(1,40,40,0,1000),0)
        self.assertEqual(lr_at_budget(1,1,40,1000,1000),0)

    def test_tiny_exact_reconstruction_and_partial_batch(self):
        from recovery import Recovery,records
        self.assertFalse(torch.cuda.is_available())
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);ck=root/'initial';toy_checkpoint(ck)
            tasks=[dict(id=f'q{i}',question=f'q{i//16} q{i%16}',domain=DOMAINS[i%4]) for i in range(32)]
            data=root/'tasks.jsonl';data.write_text(''.join(json.dumps(r)+'\n' for r in tasks))
            cfg=train.GRPOConfig
            def cpu_cfg(**kw):
                kw.update(use_cpu=True,bf16=False);return cfg(**kw)
            invoked=[]
            def factory(op,emit,**kw):
                w=MagicMock(models={},limits={},context_windows={},http_clients={},max_tokens={},loop_guard=False,diversity_reward=False)
                def execute(step,i,row,plan,stream):
                    invoked.append((step,i))
                    r=dict(step=step,candidate=i,domain=row['domain'],task_id=row['id'],valid=True,
                           correct=bool(i%2),reward=float(i%2),route=[0],workflow=plan)
                    emit('trajectories',r)
                    return r,time.monotonic()
                w.execute=execute
                return w
            def sample(client,w,events,tok,rows,prompts,step,seed,stream,emit,*args):
                ids=[[3+i%2,tok.eos_token_id] for i in range(128)]
                events.put(('sampled',(time.monotonic(),ids)))
                for i in reversed(range(128)):
                    emit('sampled-plans',dict(step=step,candidate=i,task_id=rows[i//8]['id'],token_ids=ids[i]))
                    r,t=w.execute(step,i,rows[i//8],tok.decode(ids[i],skip_special_tokens=True),stream)
                    events.put(('score',(i,ids[i],r,t)))
            for obj,name,value in [(train,'GRPOConfig',cpu_cfg),(train,'init_ipc_sync',lambda *_:False),
                    (train,'reload_sampler',lambda *_:None),(torch.cuda,'synchronize',lambda *_:None),
                    (train,'model_from',lambda p:AutoModelForCausalLM.from_pretrained(p,local_files_only=True)),
                    (train.httpx.Client,'get',lambda *_:MagicMock(**{'raise_for_status.return_value.json.return_value':{'data':[{'id':'toy'}]}}))]:
                stack.enter_context(patch.object(obj,name,value))
            def run(out,replay=None):
                argv=['train','--op-root',os.environ['CONDUCTOR_OP_ROOT'],'--train-data',str(data),
                      '--out',str(out),'--model',str(ck),'--steps','2','--optimizer','cpu','--learning-rate','.001',
                      '--kl-beta','.02','--advantage-mode','drgrpo','--sampler-socket','fake','--served-model-name','toy']
                with patch.object(sys,'argv',argv),patch.object(train,'sample_and_dispatch',sample):
                    train.main(prompt_builder=prompts,worker_factory=factory,replay=replay,budget_lr=lambda *args:.001)
            original=root/'first';run(original)
            for name in ('steps','trajectories'):
                saved=records(original,name)
                saved=[r for r in saved if r['step']==1 or (name=='trajectories' and r['candidate']!=82)]
                (original/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in saved))
            replay=Recovery(original);invoked.clear()
            recovered=root/'recovered';run(recovered,replay)
            self.assertEqual(invoked,[(2,82)])
            self.assertTrue(replay.matched)
            first,second=records(recovered,'steps')
            for name in ('policy_after','master_after','lr'):
                self.assertEqual(first[name],replay.first[name])
            self.assertNotEqual(second['policy_after'],first['policy_after'])
            self.assertEqual(len(records(recovered,'trajectories')),256)
            with self.assertRaisesRegex(RuntimeError,'policy_after'):
                replay.verify_update(first['policy_before'],first['master_before'],'bad',first['master_after'],first['lr'])

    def test_tiny_four_role_update_and_stop(self):
        self.assertFalse(torch.cuda.is_available())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ck=root/'initial';toy_checkpoint(ck)
            tasks=[dict(id=f'q{i}',question=f'q{i}',domain=DOMAINS[i%4]) for i in range(16)]
            data=root/'tasks.jsonl';data.write_text(''.join(json.dumps(r)+'\n' for r in tasks))
            cfg=train.GRPOConfig
            def cpu_cfg(**kw):
                kw.update(use_cpu=True,bf16=False);return cfg(**kw)
            store=Responses(root/'cache',16,{'continued':16})
            def factory(*args,**kw):
                w=RLWorkers.__new__(RLWorkers)
                w.models=dict(enumerate(('a','b','c','glm-5.3-flash')))
                w.max_tokens=dict.fromkeys(DOMAINS,4096);w.context_windows={};w.limits={}
                w.diversity_reward=False;w.loop_guard=False;w.http_clients={}
                w.engine=Engine(Fake(store));w.ceiling=16;w.emit=args[1]
                return w
            def sample(client,worker,events,tok,rows,prompts,*args):
                ids=[[3+(i%2),tok.eos_token_id] for i in range(128)]
                events.put(('sampled',(time.monotonic(),ids)))
                try:
                    for i,tokens in enumerate(ids):
                        outcome,ready=worker.execute(1,i,rows[i//8],direct_plan(3 if i%2 else 1),False)
                        events.put(('done',(i,tokens,outcome,ready)))
                except Exception as exc:events.put(('error',exc))
            argv=['train','--op-root',os.environ['CONDUCTOR_OP_ROOT'],'--train-data',str(data),
                  '--out',str(root/'out'),'--model',str(ck),'--steps','1','--timing','--verify-gradients',
                  '--optimizer','cpu','--learning-rate','.001','--kl-beta','.02','--advantage-mode','drgrpo',
                  '--sampler-socket','fake','--served-model-name','toy']
            with ExitStack() as stack:
                for obj,name,repl in [(sys,'argv',argv),(train,'GRPOConfig',cpu_cfg),(train,'sample_and_dispatch',sample),
                    (train,'init_ipc_sync',lambda *_:False),(train,'reload_sampler',lambda *_:None),
                    (torch.cuda,'synchronize',lambda *_:None),(train,'model_from',lambda p:AutoModelForCausalLM.from_pretrained(p,local_files_only=True)),
                    (train.httpx.Client,'get',lambda *_:MagicMock(**{'raise_for_status.return_value.json.return_value':{'data':[{'id':'toy'}]}}))]:
                    stack.enter_context(patch.object(obj,name,repl))
                train.main(prompt_builder=prompts,worker_factory=factory,budget_error=BudgetExceeded,
                           budget_done=lambda:store.count()==16,contract=dict(reward='paired cost utility'))
            step=json.loads((root/'out/steps.jsonl').read_text())
            self.assertNotEqual(step['policy_before'],step['policy_after'])
            self.assertGreater(step['ref_logps_seconds'],0.)
            self.assertEqual(store.count(),16)
            self.assertEqual(json.loads((root/'out/gradient-check.json').read_text())['max_advantage_abs_error'],0.)
            with self.assertRaises(BudgetExceeded):
                Fake(store).call(dict(id='q99',question='new'),0,3,'new',[],7,'continued',16)
