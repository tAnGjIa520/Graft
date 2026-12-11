"""Run the real parser/worker dispatch/grader with fake transports on CPU."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import heldout_baselines as run
from heldout_table import HISTORICAL,NEW,SINGLES,historical,ids_hash,make_table,panel,read_outcomes


class Heldout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ['HELDOUT_FROZEN']).resolve()
        cls.proto,cls.real_tasks,cls.real_prompts=panel(cls.root)
        sys.path.insert(0,str(cls.root/'source'))
        import rollout
        cls.rollout=rollout

    def test_frozen_pair_alignment(self):
        ref=historical(self.root,self.real_tasks,self.proto)
        self.assertEqual([sum(x['correct'] for x in ref[a]) for a in HISTORICAL],[169,169])
        table=make_table(self.real_tasks,ref)
        overall=next(r for r in table if r['domain']=='overall' and r['arm']=='pure')
        original=json.loads((self.root/'summary.json').read_text())['overall']
        self.assertEqual(overall['vs_diversity']['question_mcnemar_p'],original['mcnemar_two_sided_exact'])
        for actual,expected in zip(overall['vs_diversity']['ci95'],original['paired_bootstrap_95']):
            self.assertAlmostEqual(actual,expected,places=12)
        self.assertEqual(len(self.real_tasks),385)
        import csv
        with (self.root/'paired-results.csv').open() as f:rows=list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'ref.csv'
            def write(rs):
                with path.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rs)
            write(rows[::-1]);self.assertEqual(historical(self.root,self.real_tasks,self.proto,path),ref)
            write([rows[0],*rows[:-1]])
            with self.assertRaises(ValueError):historical(self.root,self.real_tasks,self.proto,path)

    def test_real_dispatch_all_domains_and_arms(self):
        tasks=[dict(id='l',domain='logiqa',question='choose A',answer='A'),
               dict(id='m',domain='musique',question='where?',answer='Rome',aliases=[]),
               dict(id='d',domain='dapo',question='sum?',answer='4'),
               dict(id='t',domain='taco',question='double stdin',tests=[['1','2'],['3','6']])]
        replies=dict(logiqa='<answer>A</answer>',musique='<answer>Rome</answer>',
                     dapo='<answer>4</answer>',taco='print(int(input())*2)')
        system={v:k for k,v in self.rollout.SYSTEM.items()}
        class Reply:
            def __init__(self,data):self.data=data
            def raise_for_status(self):return self
            def json(self):return self.data
        class WorkerHTTP:
            def __init__(obj,base_url,**kw):obj.role=int(base_url.rsplit(':',1)[1])-18101
            def get(obj,_):return Reply({'data':[{'id':self.proto['workers'][str(obj.role)],'max_model_len':32768}]})
            def post(obj,path,**kw):
                self.assertEqual(path,'/tokenize');return Reply({'count':30})
            def close(obj):pass
        sent=[]
        def dispatch(_w,role,payload,*args,**kw):
            domain=system[payload['messages'][0]['content']]
            sent.append((role,domain,payload['seed']))
            self.assertEqual(payload['temperature'],.2)
            if role==2:self.assertIs(payload['chat_template_kwargs']['enable_thinking'],False)
            return replies[domain],'stop',{'prompt_tokens':30,'completion_tokens':10},None,'mock'
        received=[]
        class Sampler:
            def post(obj,url,json):
                received.append(json)
                return Reply(dict(model='step-0',choices=[dict(token_ids=[12],finish_reason='stop')],
                                  usage=dict(completion_tokens=1,prompt_tokens=1)))
        from types import SimpleNamespace
        tok=SimpleNamespace(decode=lambda ids,skip_special_tokens:run.direct_plan(1))
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            output=Path(td);ck=output/'initial';prompts=[]
            for i,t in enumerate(tasks):
                pr=dict(index=i,id=t['id'],tokens=[i],prompt_sha256=ids_hash([i]),planner_seed=7+i,worker_seed=70000+10*i)
                prompts.append(pr)
                obj=run.generate_one(Sampler(),tok,ck,self.proto,pr)
                run.atomic(output/'step-0/plans'/f'{i:03d}.json',obj)
            self.assertEqual([r['seed'] for r in received],list(range(7,11)))
            self.assertTrue(all(r['n']==1 and r['max_tokens']==1024 and r['temperature']==1. for r in received))
            stack.enter_context(patch.object(self.rollout.httpx,'Client',WorkerHTTP))
            for fn in ('_request_raw_stream','_request_raw_buffered'):
                stack.enter_context(patch.object(self.rollout.Workers,fn,dispatch))
            run.run_workers(self.root,output,self.proto,tasks,prompts,ck,list(NEW),4)
            run.run_workers(self.root,output,self.proto,tasks,prompts,ck,list(NEW),4)
            self.assertEqual(len(sent),16)
            arms={a:read_outcomes(output,a,tasks,self.proto['test_sha256']) for a in NEW}
            for a in NEW:self.assertTrue(all(r['correct']==r['valid']==r['calls']==1 for r in arms[a]))
            table=make_table(tasks,dict(arms,pure=arms['step-0'],diversity=arms['single-gemma']))
            self.assertEqual(len(table),6*6)
            for row in table:
                self.assertEqual(row['vs_pure']['ci95'],[0.,0.]);self.assertEqual(row['vs_diversity']['question_mcnemar_p'],1.)
            path=output/'single-gemma/outcomes/000.json';r=json.loads(path.read_text());r['task_id']='wrong';run.atomic(path,r)
            with self.assertRaises(ValueError):read_outcomes(output,'single-gemma',tasks,self.proto['test_sha256'])


if __name__=='__main__':unittest.main()
