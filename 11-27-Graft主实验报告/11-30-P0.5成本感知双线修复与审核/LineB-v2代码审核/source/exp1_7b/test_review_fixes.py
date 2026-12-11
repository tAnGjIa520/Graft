import importlib.util
import json
import os
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
import torch

from rollout import TACO_MAX_TOKENS, Workers, detect_rep_loop, sample_and_dispatch, taco_blank_loop, trim_loop_tail
from train import StreamingMasterAdamW, planner_model_name, planner_stop_token_ids


class PlannerProtocol(unittest.TestCase):
    def test_sampling_request_uses_selected_policy(self):
        payloads=[]
        def capture(method, path, json):
            payloads.append(json)
            raise RuntimeError('request captured')
        client=SimpleNamespace(stream=capture)
        tok=SimpleNamespace(eos_token_id=248046)
        events=queue.Queue()
        for extra in (('Qwen/Qwen3.5-9B',[248044,248046]), ()):
            sample_and_dispatch(client,None,events,tok,[],[[1]],1,7,False,None,*extra)
            self.assertEqual(str(events.get_nowait()[1]),'request captured')
        self.assertEqual(payloads[0]['model'],'Qwen/Qwen3.5-9B')
        self.assertEqual(payloads[0]['stop_token_ids'],[248044,248046])
        self.assertNotIn('model',payloads[1])
        self.assertEqual(payloads[1]['stop_token_ids'],[tok.eos_token_id])

    def test_served_model_and_eos(self):
        for model_type,model_eos,chat_eos,expected,stop_ids in (
            ('qwen3_5_text',248044,248046,'Qwen/Qwen3.5-9B',[248044,248046]),
            ('qwen2',151645,151645,'Qwen/Qwen2.5-7B-Instruct',[151645]),
        ):
            text_config=SimpleNamespace(model_type=model_type,eos_token_id=model_eos)
            config=SimpleNamespace(get_text_config=lambda:text_config)
            self.assertEqual(planner_model_name(config),expected)
            self.assertEqual(planner_stop_token_ids(config,SimpleNamespace(eos_token_id=chat_eos)),stop_ids)


class WorkerProtocol(unittest.TestCase):
    def test_binary_reward_and_diversity_reward_on_the_same_plans(self):
        from fugu_ultra_repro.gateway_workers import WORKERS

        w = Workers.__new__(Workers)
        w.models = WORKERS
        w.emit = lambda name, item: None
        w.loop_guard = False
        w.gates = {role: threading.Semaphore(1) for role in WORKERS}
        w.max_tokens = {'dapo': 4096}
        reply = '<answer>7</answer>'
        w._request_raw_buffered = lambda *args: (reply, 'stop', {'prompt_tokens': 1, 'completion_tokens': 7}, None, 'server_final')
        w.score = lambda row, answer: row['answer'] == answer
        cases = [([0,0], reply, 1.0), ([0,1], reply, 1.05), ([0,1,2], reply, 1.10),
                 ([0,1,2], '<answer>8</answer>', 0.0)]
        for enabled in (False, True):
            w.diversity_reward = enabled
            for roles, gold, shaped in cases:
                with self.subTest(enabled=enabled, roles=roles, gold=gold):
                    row = {'domain': 'dapo', 'id': 'test', 'question': 'Compute the answer.', 'answer': gold}
                    deps = [[]] + [[i] for i in range(len(roles)-1)]
                    tasks = ['Solve the question.'] * len(roles)
                    plan = f"model_id = {roles}\nsubtasks = {tasks}\naccess_list = {deps}"
                    outcome, _ = w.execute(1, 0, row, plan, False)
                    self.assertTrue(outcome['valid'])
                    self.assertEqual(outcome['correct'], gold == reply)
                    self.assertEqual(outcome['distinct_workers'], len(set(roles)))
                    self.assertEqual(outcome['reward'], shaped if enabled else float(gold == reply))
                    self.assertAlmostEqual(outcome['diversity_bonus'], outcome['reward']-float(outcome['correct']))
            invalid, _ = w.execute(1, 0, row, 'invalid plan', False)
            self.assertFalse(invalid['valid'])
            self.assertEqual((invalid['correct'], invalid['reward'], invalid['diversity_bonus']), (False, 0, 0))

    def test_trim_only_exact_suffix(self):
        header = ('# handle the input rows and carry forward the result\nvalue = 1\n')*3 + 'print(value)\n'
        labels = [0,1,0,2,0,0,1,2,0,0,1,2,0,1,0,0,2,1,0,1,0,2,0,1]
        text = header + ''.join('# '+str(i)+'x'*100+'\n' for i in labels)
        kind = detect_rep_loop(text)
        self.assertTrue(kind.startswith('line_bag_'))
        self.assertEqual(trim_loop_tail(text,kind),text)
        spaced = text.replace('\n','\n\n')
        self.assertTrue(detect_rep_loop(spaced).startswith('line_bag_'))
        self.assertIsNone(detect_rep_loop(spaced+'\nshort option'))
        unit = 'a distinct sentence repeated in a reasoning loop. '
        self.assertEqual(trim_loop_tail(header+unit*9,detect_rep_loop(header+unit*9)),header+unit)
        self.assertEqual(trim_loop_tail(header,'period_25x8'),header)

    def test_taco_blank_guard_preserves_literals_and_waits_for_budget(self):
        blanks='\n    '*128
        code='```python\nprint(42)'
        self.assertTrue(taco_blank_loop(code+blanks))
        self.assertTrue(taco_blank_loop(code+blanks+'\n'))
        self.assertTrue(taco_blank_loop(code+'\n```'+blanks))
        self.assertFalse(taco_blank_loop(code+'\n```\nmore explanation'+blanks))
        self.assertFalse(taco_blank_loop('plain text'+blanks))
        self.assertFalse(taco_blank_loop(code+'\ndata = """literal'+blanks))
        self.assertFalse(taco_blank_loop(code+'\ndata = """literal\n```'+blanks))
        for first_count, literal in ((3900,False),(4096,True),(4096,False)):
            prefix = code+'\ns = """literal' if literal else code
            parts = [prefix]+['\n    '*5]*31
            events = [dict(choices=[dict(delta=dict(content=s),finish_reason=None)],
                           usage=dict(prompt_tokens=50,completion_tokens=first_count+i)) for i,s in enumerate(parts)]
            events.append(dict(choices=[dict(delta=dict(content='done'),finish_reason='stop')],
                               usage=dict(prompt_tokens=50,completion_tokens=first_count+32)))
            data = ''.join('data: '+json.dumps(event)+'\n\n' for event in events)
            with httpx.Client(base_url='http://worker',transport=httpx.MockTransport(lambda _:httpx.Response(200,text=data))) as client:
                w=Workers.__new__(Workers)
                w.http_clients={0:client}
                content,reason,usage,kind,source=w._request_raw_stream(0,{},False,10,taco_guard=True)
                guarded = first_count==4096 and not literal
                self.assertEqual(content,''.join(parts)+('' if guarded else 'done'))
                self.assertEqual((reason,kind,source),('loop_guard','taco_blank_loop','server_at_cancel') if guarded
                                 else ('stop',None,'server_final'))

    def test_stream_receipt_on_cancel(self):
        for continuous in (True,False):
            def serve(req):
                self.assertTrue(json.loads(req.content)['stream_options']['continuous_usage_stats'])
                chunks = []
                for i in range(32):
                    event = dict(choices=[dict(delta=dict(content='a twelve word repeated sequence. '), finish_reason=None)])
                    if continuous:
                        event['usage'] = dict(prompt_tokens=58,completion_tokens=2*(i+1))
                    chunks.append('data: '+json.dumps(event)+'\n\n')
                return httpx.Response(200,text=''.join(chunks))
            with httpx.Client(base_url='http://worker',transport=httpx.MockTransport(serve)) as client:
                w = Workers.__new__(Workers)
                w.http_clients = {1:client}
                _, reason, usage, hit, source = w._request_raw_stream(1,{},True,10)
                self.assertIsNotNone(hit)
                self.assertEqual(reason,'loop_guard')
                self.assertEqual(source,'server_at_cancel' if continuous else 'unavailable')
                self.assertEqual(usage,dict(prompt_tokens=58,completion_tokens=64) if continuous else {})

    def test_taco_preserves_source_and_history(self):
        source = 'sample="""start'+('\n    '*12)+'end"""\nprint(len(sample))\n'
        compile(source,'valid.py','exec')
        requests, logs, answers = [], [], []
        def serve(req):
            data = json.loads(req.content)
            requests.append((req.url.path,data))
            if req.url.path=='/tokenize':
                return httpx.Response(200,json={'count':30000})
            return httpx.Response(200,json=dict(choices=[dict(message=dict(content=source),finish_reason='stop')],
                                                usage=dict(prompt_tokens=30000,completion_tokens=44)))
        with httpx.Client(base_url='http://worker',transport=httpx.MockTransport(serve)) as client:
            w = Workers.__new__(Workers)
            w.loop_guard = True
            w.diversity_reward = True
            w.emit = lambda name,obj: logs.append((name,obj))
            w.models = {1:'google/gemma-3-27b-it'}
            w.gates = {1:threading.Semaphore(1)}
            w.http_clients = {1:client}
            w.context_windows = {1:32768}
            w.max_tokens = {'taco':TACO_MAX_TOKENS}
            def score(row,answer):
                answers.append(answer)
                return True
            w.score = score
            plan = "model_id = [1,1]\nsubtasks = ['solve','check']\naccess_list = [[],[0]]"
            w.execute(1,0,{'domain':'taco','id':'one','question':'Q'},plan,False)
            self.assertEqual(answers,[source])
            self.assertEqual(requests[2][1]['messages'][-2]['content'],source)
            self.assertEqual(requests[1][1]['max_tokens'],2768)
            self.assertNotIn('stop',requests[1][1])
            self.assertEqual([c['usage_source'] for name,c in logs if name=='calls'],['server_final']*2)
            w.context_windows[1]=30000
            exhausted,_=w.execute(1,1,{'domain':'taco','id':'two','question':'Q'},plan,False)
            self.assertFalse(exhausted['valid'])
            self.assertEqual(exhausted['reward'],0)
            self.assertIn('30000 prompt tokens',logs[-1][1]['error'])
            self.assertEqual([path for path,_ in requests[4:]],['/tokenize'])

    def test_stream_requires_final_usage_for_natural_finish(self):
        for final_count in (None, 9):
            events = [
                dict(choices=[dict(delta=dict(content='hello'),finish_reason=None)],
                     usage=dict(prompt_tokens=3,completion_tokens=2)),
                dict(choices=[dict(delta={},finish_reason='stop')]),
            ]
            if final_count is not None:
                events.append(dict(choices=[],usage=dict(prompt_tokens=3,completion_tokens=final_count)))
            body=''.join('data: '+json.dumps(event)+'\n\n' for event in events)+'data: [DONE]\n\n'
            with httpx.Client(base_url='http://worker',transport=httpx.MockTransport(lambda _:httpx.Response(200,text=body))) as client:
                w=Workers.__new__(Workers)
                w.http_clients={1:client}
                if final_count is None:
                    with self.assertRaisesRegex(RuntimeError,'Incomplete worker result'):
                        w._request_raw_stream(1,{},False,10)
                else:
                    _,_,usage,_,source=w._request_raw_stream(1,{},False,10)
                    self.assertEqual((usage['completion_tokens'],source),(final_count,'server_final'))


@unittest.skipUnless(torch.cuda.is_available(),'H200 or another CUDA device required')
class Optimizer(unittest.TestCase):
    def test_per_parameter_steps_and_bidirectional_resume(self):
        root = Path(os.environ['CONDUCTOR_OP_ROOT'])
        file = root.parents[2]/'conductor-scale-20261122-v1/code/src/fugu_ultra_repro/yinlian_full.py'
        spec = importlib.util.spec_from_file_location('legacy_full_optimizer',file)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        def make(cls):
            params = [torch.nn.Parameter(torch.ones(n,device='cuda',dtype=torch.bfloat16)) for n in (9,3,2)]
            extra = {'chunk_elems':4} if cls is StreamingMasterAdamW else {}
            opt = cls([dict(params=params,weight_decay=.01)],.01,(.9,.999),1e-8,**extra)
            return params,opt
        def update(pair, enabled):
            params,opt=pair
            for i,p in enumerate(params):
                p.grad=torch.full_like(p, .5+i) if i in enabled else None
            opt.step()
        def compare(pairs):
            a,b=(pair[1].state_dict() for pair in pairs)
            sa,sb=a['cpu_optimizer']['state'],b['cpu_optimizer']['state']
            self.assertEqual(sa.keys(),sb.keys())
            for idx in sa:
                self.assertEqual(sa[idx]['step'].item(),sb[idx]['step'].item())
                for field in ('exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(sa[idx][field],sb[idx][field],atol=1e-6,rtol=1e-6)
            for left,right in zip(a['master_weights'][0],b['master_weights'][0],strict=True):
                torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
            for left,right in zip(pairs[0][0],pairs[1][0],strict=True):
                torch.testing.assert_close(left,right,atol=0,rtol=0)
        pairs = [make(StreamingMasterAdamW),make(legacy.MasterAdamW)]
        for active in ({0},{0,1},set(),{1}):
            for pair in pairs:
                update(pair,active)
            compare(pairs)
        resumed = [make(StreamingMasterAdamW),make(legacy.MasterAdamW)]
        for pair, other in zip(resumed,reversed(pairs),strict=True):
            pair[1].load_state_dict(other[1].state_dict())
            update(pair,{0,1,2})
        compare(resumed)


if __name__=='__main__':
    unittest.main()
