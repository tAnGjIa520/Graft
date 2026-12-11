import copy
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
from trl import GRPOConfig,GRPOTrainer
from p05 import collapse,demo_routes,render,reward
from train import backward,run_micro,reference_logps
from unittest.mock import patch


class Trial(unittest.TestCase):
    def test_cost_bounds_and_monitor(self):
        self.assertEqual(reward(True,True,1,.03),1)
        self.assertEqual(reward(True,True,5,0),1)
        self.assertAlmostEqual(reward(True,True,3,.03),.94)
        self.assertEqual(reward(True,True,5,2),.1)
        for v in (True,False):self.assertEqual(reward(v,False,0,.03),0)
        self.assertEqual(reward(False,True,0,.03),0)
        out=collapse([dict(route=[0,1],valid=True),dict(route=[0],valid=True),dict(route=[],valid=False)],.17)
        self.assertEqual(out['worker_call_share'],{'0':2/3,'1':1/3,'2':0.})
        self.assertEqual((out['mean_valid_steps'],out['single_step_rate'],out['unique_valid_sequences'],out['top1_sequence_share'],out['kl_mean']),(1.5,.5,2,.5,.17))

    def test_binary_and_legacy_switches(self):
        from train import options
        from unittest.mock import patch
        import sys
        argv=['train','--op-root','/tmp','--train-data','a','--out','b','--sampler-socket','s','--step-cost-lambda','0']
        for args in (argv,argv[:-2],argv[:-1]+['.03']):
            with patch.object(sys,'argv',args):self.assertFalse(options().diversity_reward)
        with patch.object(sys,'argv',argv+['--diversity-reward']):self.assertTrue(options().diversity_reward)

    def test_examples(self):
        seen=set()
        for i in range(385):
            routes=demo_routes(str(i));seen.add(routes[0][0]);self.assertEqual(routes,demo_routes(str(i)))
            self.assertEqual([len(a) for a in routes],[1,2,3])
            self.assertEqual(Counter(w for a in routes for w in a),{0:2,1:2,2:2})
        self.assertEqual(seen,{0,1,2})

    def test_collect_reference_once_before_backward(self):
        import time
        from types import SimpleNamespace as NS
        import train
        rows=[dict(id=str(i),planner_prompt=str(i)) for i in range(train.N)]
        tokens=[[1,2] for _ in range(train.BATCH)]
        trainer=NS(accelerator=NS(device=torch.device('cpu')),planner_eos_ids=[2],
                   _tokenize_prompts=lambda _:([[i+1] for i in range(train.N)],None,{}))
        def emit(client,workers,events,*unused):
            # A full set of rewards can be queued before the sampled event.
            for i in range(train.BATCH):
                outcome=dict(candidate=i,task_id=str(i//train.G),reward=i%2)
                events.put(('done',(i,tokens[i],outcome,time.monotonic())))
            events.put(('sampled',(time.monotonic(),tokens)))
        for beta in (0.,.02):
            trainer.beta=beta
            visits=[];cached=[torch.zeros(2) for _ in tokens]
            def preload(t,p,ts,batches):
                self.assertEqual(sorted(i for batch in batches for i in batch),list(range(train.BATCH)))
                self.assertFalse(visits)
                visits.append('reference')
                return cached
            def micro(*args):
                self.assertIs(args[-1],cached if beta else None)
                visits.append('backward')
                return True
            with patch.object(train,'sample_and_dispatch',emit),patch.object(train,'reference_logps',preload),patch.object(train,'run_micro',micro):
                b=train.collect_step(trainer,None,None,None,None,rows,1,False,NS(emit=lambda *a:None),time.monotonic(),'trial')
            self.assertEqual(visits.count('reference'),int(bool(beta)))
            self.assertEqual(visits.count('backward'),train.BATCH//train.MICRO)
            self.assertGreaterEqual(b['ref_logps_seconds'],0.)

    def test_cpu_trl_zero_advantage_and_reference_gradient(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'<pad>':0,'a':1,'<eos>':2,'b':3},unk_token='a')),pad_token='<pad>',eos_token='<eos>')
            policy=GPT2LMHeadModel(GPT2Config(vocab_size=4,n_embd=16,n_layer=1,n_head=2,n_positions=24,
                resid_pdrop=0,attn_pdrop=0,embd_pdrop=0,bos_token_id=1,eos_token_id=2))
            policy.save_pretrained(tmp);tok.save_pretrained(tmp)
            cfg=GRPOConfig(output_dir=tmp,use_cpu=True,bf16=False,fp16=False,beta=0.,loss_type='grpo',report_to='none',per_device_train_batch_size=2,num_generations=2)
            t=GRPOTrainer(model=tmp,args=cfg,reward_funcs=lambda **kw:[0.,0.],train_dataset=Dataset.from_list([{'prompt':'a'},{'prompt':'b'}]),processing_class=tok)
            model=t.model;model.train();t.planner_eos_ids=[2];t.current_gradient_accumulation_steps=1
            t.cpu_reference=copy.deepcopy(model).eval().requires_grad_(False)
            with torch.no_grad():model.transformer.wte.weight[1,0]+=.6
            prompts=[[1,3]];tokens=[[1,2],[3],[2]];ix=[0,1]
            with patch.object(t,'_get_per_token_logps_and_entropies',wraps=t._get_per_token_logps_and_entropies) as call:
                cached=reference_logps(t,prompts,tokens,[ix,[2]])
                self.assertEqual(call.call_count,2)
                # The truncated row attends to its real final token and masks only padding.
                self.assertEqual(call.call_args_list[0].args[2][1].tolist(),[1,1,1,0])
            for i,row in enumerate(cached):
                self.assertEqual((row.numel(),row.dtype,row.device.type),(len(tokens[i]),torch.float32,'cpu'))
            self.assertTrue(all(p.device.type=='cpu' for p in t.cpu_reference.parameters()))
            with patch.object(t,'_get_per_token_logps_and_entropies',side_effect=ValueError('injected')), patch.object(t.cpu_reference,'to',wraps=t.cpu_reference.to) as move:
                with self.assertRaisesRegex(ValueError,'injected'):reference_logps(t,prompts,tokens,[ix])
                self.assertEqual(move.call_args.args,('cpu',))
            for beta in (0.,.02):
                t.beta=beta;model.zero_grad(set_to_none=True)
                work=run_micro(t,model,prompts,tokens,[0.,0.],ix,None)
                self.assertEqual(work,bool(beta))
                if beta:
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None),0.)
                model.zero_grad(set_to_none=True)
                backward(t,model,prompts,tokens,torch.tensor([1.,-1.]),ix)
                grads=[p.grad.clone() for p in model.parameters() if p.grad is not None]
                model.zero_grad(set_to_none=True)
                backward(t,model,prompts,tokens,torch.tensor([1.,-1.]),ix,completion_width=4,ref_logps=cached)
                for actual,expected in zip((p.grad for p in model.parameters() if p.grad is not None),grads):
                    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
                model.zero_grad(set_to_none=True)
                backward(t,model,prompts,tokens,torch.tensor([1.,-1.]),ix,ref_logps=cached)
                for actual,expected in zip((p.grad for p in model.parameters() if p.grad is not None),grads):
                    torch.testing.assert_close(actual,expected,atol=0,rtol=0)

