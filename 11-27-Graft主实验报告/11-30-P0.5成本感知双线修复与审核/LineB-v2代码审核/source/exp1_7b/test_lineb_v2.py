"""CPU checks for the production SFT and Dr.GRPO entry points, with local fixture rollouts."""
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

import sft_warmstart as warm
import train


def toy_checkpoint(folder):
    torch.manual_seed(7)
    vocab = ['<pad>', '<eos>', '<unk>', 'plan', 'solve', 'direct', 'user', 'assistant'] + [f'q{i}' for i in range(16)]
    raw = Tokenizer(WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token='<unk>'))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    tok.chat_template = "{% for m in messages %}user {{ m.content }} {% endfor %}assistant"
    config = GPT2Config(vocab_size=len(vocab), n_positions=1024, n_embd=12, n_layer=1, n_head=2,
                        bos_token_id=1, eos_token_id=1, resid_pdrop=0, attn_pdrop=0, embd_pdrop=0)
    GPT2LMHeadModel(config).save_pretrained(folder)
    tok.save_pretrained(folder)
    return tok


class WarmstartTests(unittest.TestCase):
    def test_advantages(self):
        rewards = torch.tensor([[1.,1.,.97,.97],[1.,.97,0.,0.]])
        diff = train.advantages(rewards, 'drgrpo')
        torch.testing.assert_close(diff[0], torch.tensor([.015,.015,-.015,-.015]))
        self.assertTrue((diff[1,:2]>0).all())
        old = (rewards-rewards.mean(1,keepdim=True))/(rewards.std(1,keepdim=True)+1e-4)
        torch.testing.assert_close(old, train.advantages(rewards))
        self.assertGreater(float(old[0,0]), .8)

    def test_leakage(self):
        def task(i,d):return dict(id=str(i),domain=d,question='Q'+str(i))
        rows = [task(i,d) for i,d in enumerate(warm.DOMAINS*2)]
        pool = warm.select_pool(rows, [], prefix=4, per_domain=1)
        self.assertEqual(len(pool),4)
        for bad in ([rows[4]], [dict(rows[4],id='other')]):
            with self.assertRaises(ValueError):
                warm.select_pool(rows, bad, prefix=4, per_domain=1)
        with self.assertRaises(ValueError):
            warm.select_pool([dict(rows[0],id=rows[4]['id']),*rows[1:]], [], prefix=4, per_domain=1)

    def test_select(self):
        pool = [dict(id=str(i),domain='dapo',question='task') for i in range(10)]
        scores = {str(i):{0:i==2, 1:i>0, 2:False} for i in range(10)}
        history = {str(i):dict(workflow='multi',route=[0,2]) for i in (0,3,4)}
        with patch.object(warm,'render',return_value='P'):
            rows, stats = warm.choose(pool,scores,history)
            self.assertEqual((rows,stats),warm.choose(pool,scores,history))
        self.assertEqual(rows[0]['source'],'multistep_rescue')
        self.assertEqual(rows[1]['source'],'single_unique')
        self.assertEqual(rows[2]['source'],'single_ranked')
        self.assertEqual(rows[2]['workflow'],warm.direct_plan(1))
        self.assertEqual(stats['sources']['multistep_backfill'],2)
        self.assertEqual(stats['multi_share'],.3)

    def test_atomic_direct_cache(self):
        calls = []
        tasks = [dict(id='q',question='original',domain='taco')]
        fake = MagicMock(models=dict(enumerate(('a','b','c'))))
        def execute(step, i, task, plan, stream, worker_seed):
            w = next(w for w in warm.WORKERS if warm.direct_plan(w)==plan)
            calls.append(w)
            return dict(task_id=task['id'], valid=True, correct=w==2, route=[w]), 0
        fake.execute.side_effect = execute
        with tempfile.TemporaryDirectory() as temp, patch('rollout.Workers',return_value=fake):
            path = Path(temp)
            results = warm.single_outcomes(tasks,path,path,'train')
            self.assertEqual(results['q'],{0:False,1:False,2:True})
            (path/'single-outcomes/000-1.json').unlink()
            self.assertEqual(warm.single_outcomes(tasks,path,path,'train'),results)
            self.assertCountEqual(calls,[0,1,2,1])
            with self.assertRaisesRegex(ValueError,'stale'):
                warm.single_outcomes(tasks,path,path,'different')

    def test_combined_heldout_summary(self):
        import balanced_eval as ev
        from heldout_table import panel, read_outcomes
        frozen = Path(os.environ['HELDOUT_FROZEN'])
        singles = Path(os.environ['HELDOUT_SINGLES'])
        previous = Path(os.environ['HELDOUT_BALANCED'])
        proto,tasks,_ = panel(frozen)
        old = read_outcomes(previous,'balanced-s60',tasks,proto['test_sha256'])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            ck=root/'fixture-weights'
            ck.mkdir()
            (ck/'fixture.safetensors').write_bytes(b'fixture')
            def outcomes(path,key,*rest):
                if key in ('sft-warmstart','sft-drgrpo-s60'):
                    return old
                return read_outcomes(path,key,*rest)
            argv=['eval','--arm-name','sft-drgrpo-s60','--frozen',str(frozen),'--singles',str(singles),
                  '--balanced-results',str(previous),'--warmstart-results',str(root/'warm'),
                  '--output',str(root/'final'),'--checkpoint',str(ck),'--socket','fixture']
            with patch.object(sys,'argv',argv),patch.object(ev,'read_outcomes',outcomes),patch.object(ev,'generate') as gen,patch.object(ev,'run_workers') as execute:
                ev.main()
            self.assertEqual(gen.call_args.args[-2],'sft-drgrpo-s60')
            self.assertEqual(execute.call_args.args[-2],'sft-drgrpo-s60')
            result=json.loads((root/'final/comparison.json').read_text())
            self.assertEqual(len(result['table']),54)
            total=next(r for r in result['rows'] if r['domain']=='overall')
            self.assertEqual(total['vs_sft-warmstart']['delta'],0.)
            self.assertEqual(result['routes']['sft-drgrpo-s60']['overall']['valid'],369)

    def test_train_sft_and_drgrpo(self):
        self.assertFalse(torch.cuda.is_available(), 'run with CUDA_VISIBLE_DEVICES empty')
        op = Path(os.environ['CONDUCTOR_OP_ROOT'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            start = root/'toy'
            tok = toy_checkpoint(start)
            examples = [dict(id=str(i),prompt=f'q{i%16}',workflow='plan solve direct') for i in range(32)]
            dataset = root/'data.jsonl'
            dataset.write_text(''.join(json.dumps(r)+'\n' for r in examples))
            x,y = warm.encode_example(tok,examples[0])
            self.assertEqual(y.tolist(),[[-100]*3+tok('plan solve direct')['input_ids']+[tok.eos_token_id]])
            self.assertEqual(x.shape,y.shape)
            out=root/'warm'
            with patch.object(sys,'argv',['sft','train-sft','--dataset',str(dataset),'--model',str(start),
                    '--output',str(out),'--epochs','2','--device','cpu','--lr','.025']):
                warm.main()
            logs=json.loads((out/'sft-train-log.json').read_text())
            self.assertEqual(len(logs),8)
            self.assertTrue(all(torch.isfinite(torch.tensor([r['loss'],r['grad_norm']])).all() for r in logs))
            self.assertLess(logs[-1]['loss'],logs[0]['loss'])
            ck=out/'sft-checkpoint'
            AutoModelForCausalLM.from_pretrained(ck,local_files_only=True)
            print('CPU SFT losses',logs[0]['loss'],logs[-1]['loss'])
            rl=root/'rl'
            tasks=[dict(id=f'q{i}',domain=warm.DOMAINS[i%4],question=f'q{i}') for i in range(16)]
            data=root/'rl.jsonl'
            data.write_text(''.join(json.dumps(r)+'\n' for r in tasks))
            def sample(client,workers,events,tok,rows,prompts,*args):
                tokens=[[3+(i%2),tok.eos_token_id] for i in range(train.BATCH)]
                events.put(('sampled',(time.monotonic(),tokens)))
                for i,ids in enumerate(tokens):
                    r=dict(candidate=i,task_id=rows[i//train.G]['id'], reward=float(i%2),valid=True,correct=bool(i%2),route=[i%3])
                    events.put(('done',(i,ids,r,time.monotonic())))
            argv=['train.py','--op-root',str(op),'--train-data',str(data),'--out',str(rl),'--model',str(ck),
                  '--sampler-socket','fixture','--served-model-name','toy','--timing','--verify-gradients',
                  '--prompt-mode','balanced-v2','--optimizer','cpu','--advantage-mode','drgrpo',
                  '--learning-rate','.001','--kl-beta','.02','--step-cost-lambda','.015']
            worker=MagicMock(models={0:'a',1:'b',2:'c'},limits={},max_tokens={},context_windows={},
                             loop_guard=False,diversity_reward=False)
            cfg=train.GRPOConfig
            def cpu_cfg(**kw):
                kw.update(use_cpu=True,bf16=False)
                return cfg(**kw)
            with ExitStack() as st:
                for obj,name,replacement in [(sys,'argv',argv),(train,'GRPOConfig',cpu_cfg),
                    (train,'Workers',lambda *a,**kw:worker),(train,'sample_and_dispatch',sample),
                    (train,'init_ipc_sync',lambda *_:False),(train,'reload_sampler',lambda *_:None),
                    (torch.cuda,'synchronize',lambda *_:None),
                    (train,'model_from',lambda path:AutoModelForCausalLM.from_pretrained(path,local_files_only=True)),
                    (train.httpx.Client,'get',lambda *_:MagicMock(**{'raise_for_status.return_value.json.return_value':{'data':[{'id':'toy'}]}}))]:
                    st.enter_context(patch.object(obj,name,replacement))
                train.main()
            step=json.loads((rl/'steps.jsonl').read_text())
            self.assertTrue(json.loads((rl/'status.json').read_text())['completed'])
            self.assertNotEqual(step['policy_before'],step['policy_after'])
            self.assertNotEqual(step['master_before'],step['master_after'])
            self.assertGreater(step['ref_logps_seconds'],0.)
            for f in ('steps.jsonl','config.json','gradient-check.json'):
                record=json.loads((rl/f).read_text())
                self.assertEqual(record['advantage_mode'],'drgrpo')
                self.assertEqual(record['learning_rate'],.001)
            self.assertEqual(json.loads((rl/'gradient-check.json').read_text())['max_advantage_abs_error'],0.)
            print('CPU Dr.GRPO update',step['preclip_grad_norm'],step['kl_mean'])
