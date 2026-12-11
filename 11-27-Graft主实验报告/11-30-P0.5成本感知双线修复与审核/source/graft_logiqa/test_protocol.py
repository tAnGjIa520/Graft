import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from runtime import *
from evaluate import paired,holm
from adapt import fit, dump, load
from fugu_ultra_repro.graft.residual import Residual

class Protocol(unittest.TestCase):
    def test_empty_local_stop_and_dependent_cache(self):
        task=dict(id='dependent',question='Q',domain='logiqa',answer='A')
        steps=parse_workflow("model_id = [1,0]\nsubtasks = ['draft','solve']\naccess_list = [[],[0]]",range(3))
        sent=[]
        def create(**params):
            sent.append(params)
            msg=NS(message=NS(content=''),finish_reason='stop',stop_reason=params['stop'][0])
            return NS(choices=[msg],usage=NS(completion_tokens=12,model_dump=lambda: {'completion_tokens':12}))
        cli=NS(models=NS(list=lambda:NS(data=[NS(id=m) for m in [*WORKERS.values(),MODEL]])),chat=NS(completions=NS(create=create)))
        with TemporaryDirectory() as d,patch('runtime.OUT',Path(d)),patch('openai.OpenAI',return_value=cli):
            w=Workers('graft')
            old=w.branch(task,steps,[1,0],'original')
            self.assertEqual(correct(task,old),0)
            self.assertEqual([(v['answer'],v['finish_reason']) for v in old],[('','loop_guard')]*2)
            self.assertEqual(w.branch(task,steps,[1,0],'original'),old)
            self.assertEqual(len(sent),2)
            old[0]['request_signature']='stale'
            w.branch(task,steps,[1,0],'replayed',old)
            self.assertEqual(len(sent),4)

    def test_local_stop_policy_and_legacy_cache(self):
        task = dict(id='cache-check', question='Q', domain='logiqa', answer='A')
        steps = parse_workflow("model_id = [1]\nsubtasks = ['solve']\naccess_list = [[]]", range(3))
        sent = []
        def create(**params):
            sent.append(params)
            msg = NS(message=NS(content='new output'), finish_reason='stop', stop_reason=params['stop'][0])
            return NS(choices=[msg], usage=NS(completion_tokens=2, model_dump=lambda:{'completion_tokens':2}))
        cli = NS(models=NS(list=lambda:NS(data=[NS(id=m) for m in [*WORKERS.values(),MODEL]])),
                 chat=NS(completions=NS(create=create)))
        with TemporaryDirectory() as d, patch('runtime.OUT',Path(d)), patch('openai.OpenAI',return_value=cli):
            w = Workers('test')
            msgs = [dict(role='system',content=INSTRUCTION)] + worker_messages('Q','solve',[])
            old_params = dict(model=WORKERS[1],messages=msgs,temperature=.2,max_tokens=4096,**options(WORKERS[1]))
            digest = hashlib.sha256(json.dumps([task['id'],'base',0,old_params],sort_keys=True).encode()).hexdigest()
            legacy = dict(answer='old output',finish_reason='length',completion_tokens=4096)
            save(w.path/'responses'/digest[:2]/(digest+'.json'), legacy)
            fresh = w.branch(task,steps,[1],'base',[legacy])
            self.assertEqual(fresh[0]['answer'],'new output')
            self.assertEqual(fresh[0]['finish_reason'],'loop_guard')
            self.assertEqual(w.branch(task,steps,[1],'base'),fresh)
            self.assertEqual(w.branch(task,steps,[1],'other-branch',fresh),fresh)
            self.assertEqual(len(sent),1)
            with patch('runtime.LOCAL_STOPS',['a different stop']):
                changed = w.branch(task,steps,[1],'base',fresh)
                self.assertNotEqual(changed[0]['request_signature'],fresh[0]['request_signature'])
                self.assertEqual(w.branch(task,steps,[1],'base'),changed)
            self.assertEqual(len(sent),2)

    def test_budget_cache_effort(self):
        from openai import OpenAI
        level=[]
        def create(**kwargs):
            level.append(kwargs.get('reasoning_effort'))
            usage=NS(completion_tokens=1,model_dump=lambda:{'completion_tokens':1,'prompt_tokens':2})
            return NS(choices=[NS(message=NS(content='<answer>A</answer>'),finish_reason='stop')],usage=usage)
        cli=NS(models=NS(list=lambda:NS(data=[NS(id=m) for m in [*WORKERS.values(),MODEL]])),chat=NS(completions=NS(create=create)))
        with TemporaryDirectory() as d,patch('runtime.OUT',Path(d)),patch('openai.OpenAI',return_value=cli):
            w=Workers('graft');w.limit=3;t=dict(id='test',question='Q',domain='logiqa',answer='A')
            s=parse_workflow("model_id = [0,1]\nsubtasks = ['a','b']\naccess_list = [[],[0]]",range(3))
            a=w.branch(t,s,[0,1],'stay')
            self.assertEqual(w.branch(t,s,[0,1],'stay'),a)
            b=w.branch(t,s,[0,3],'swap',a)
            self.assertEqual(level,[None,None,'low'])
            self.assertEqual(correct(t,b),1)
            with self.assertRaises(Exhausted):w.branch(t,s,[3,1],'early',a)
            self.assertEqual(Workers('graft').count,3)
    def test_paired(self):
        r=paired([1,1,1,0],[0,0,1,1]);self.assertEqual((r['wins'],r['losses'],r['gain']),(2,1,.25))
        x={'a':{'p':.01},'b':{'p':.04}};holm(x);self.assertEqual([v['p_holm'] for v in x.values()],[.02,.04])
    def test_head_roundtrip(self):
        import torch
        x=[dict(x=[i,1],aa=0,gain=i%2) for i in range(8)]
        state=fit(x)
        with TemporaryDirectory() as d:
            p=Path(d)/'head.pt';dump(p,*state);sc,h,m=load(p)
            np.testing.assert_equal(h.m,state[1].m)
            a=Residual(2,(3,),.5,.1).rewrite(np.array([[1.,1.]]),[2],threshold=0.)[0]
            self.assertEqual(a,[2])
    def test_splits(self):
        seen=set()
        for split,n in [('train',1024),('validation',128),('blind',600)]:
            data=rows(OUT/(split+'.jsonl'));self.assertEqual(len(data),n)
            from prepare import norm
            k={norm(t['question'].splitlines()[0]) for t in data}
            self.assertEqual(len(k),n);self.assertFalse(k&seen);seen.update(k)
if __name__=='__main__':unittest.main()
