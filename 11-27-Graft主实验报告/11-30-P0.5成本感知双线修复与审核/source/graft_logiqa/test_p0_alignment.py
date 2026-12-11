import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from runtime import CacheMiss, Workers
from adapt import dump,fit,load
from evaluate import gate_measure,select_gate
from plans import decode_options,validate_cached
from strong_controls import control_plan
from fugu_ultra_repro.graft.features import FrozenEncoder,FrozenPCAFeatures,restore_features
from fugu_ultra_repro.graft.rl import apply_batch,task_loss
from fugu_ultra_repro.graft.residual import Residual
from fugu_ultra_repro.workflow import Step


class Alignment(unittest.TestCase):
    def test_threshold_constraint_vs_accuracy(self):
        # All 100 validation tasks swapped. Optimizing raw accuracy alone can
        # choose a gate with more variance than a slightly smaller net gain.
        base=[0]*50+[1]*50
        def measure(w,l):
            scores=[1]*w+[0]*(50-w)+[0]*l+[1]*(50-l)
            changed=[True]*w+[False]*(50-w)+[True]*l+[False]*(50-l)
            return gate_measure(scores,base,changed,100,.05,'certifiable','exact')
        curve={0.:measure(28,20),.5:measure(7,0)}
        self.assertFalse(curve[0.]['feasible']);self.assertTrue(curve[.5]['feasible'])
        self.assertEqual(select_gate(curve,'certifiable'),.5)
        self.assertEqual(select_gate(curve,'accuracy'),0.)
        self.assertEqual(select_gate({0.:curve[0.]},'certifiable'),1e30)
        for method in ('legacy','betting'):
            self.assertTrue(gate_measure([1]*50,[0]*50,[True]*50,600,.05,'certifiable',method)['feasible'])

    def test_frozen_transformer_pca_training_only_and_checkpoint(self):
        from transformers import BertConfig,BertModel,BertTokenizerFast
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\n')
            BertTokenizerFast(vocab_file=str(folder/'vocab.txt')).save_pretrained(folder)
            torch.manual_seed(19)
            BertModel(BertConfig(vocab_size=9,hidden_size=8,num_hidden_layers=1,
                      num_attention_heads=2,intermediate_size=12)).save_pretrained(folder)
            encoder=FrozenEncoder(folder)
            self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
            features=FrozenPCAFeatures(encoder,range(3),2)
            with self.assertRaises(ValueError):features.fit_train(['a','b','c'],split='blind')
            features.fit_train(['a','b','c','a b'],split='train')
            expected=features.encode('d').copy();components=features.components.copy()
            with self.assertRaises(ValueError):features.fit_train(['a','b','d'],split='train')
            state=features.state();other=restore_features(state,encoder=encoder)
            np.testing.assert_array_equal(expected,other.encode('d'))
            np.testing.assert_array_equal(components,features.components)
            xs=[features(q,[Step('a',0,())],0,-.2) for q in ('a','b','c','d')]
            fitted=fit([dict(x=x,aa=0,gain=i%2) for i,x in enumerate(xs)],features)
            dest=folder/'adapter.pt';dump(dest,*fitted)
            sc,_,_=load(dest,encoder=encoder)
            np.testing.assert_array_equal(sc.features.encode('d'),expected)
            with self.assertRaises(ValueError):restore_features(dict(state,encoder_sha256='different'),encoder=encoder)

    def test_decode_cache_boundary(self):
        self.assertEqual(decode_options('greedy'),{'do_sample':False})
        self.assertTrue(decode_options('sample')['do_sample'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.json';path.write_text('{"text":"historic"}')
            validate_cached(path,'sample','ck',[0,1,2])
            with self.assertRaises(ValueError):validate_cached(path,'greedy','ck',[0,1,2])
            path.write_text(json.dumps(dict(decode='greedy',checkpoint='ck',worker_ids=[0,1,2])))
            validate_cached(path,'greedy','ck',[0,1,2])
            with self.assertRaises(ValueError):validate_cached(path,'greedy','other',[0,1,2])

    def test_unbiased_gradient_including_stay(self):
        import math
        probability=.3
        gradients=[]
        for actions in itertools.product((0,1),repeat=2):
            logit=torch.tensor(math.log(probability/(1-probability)),dtype=torch.float64,requires_grad=True)
            it=iter(actions)
            class Policy:
                def rewrite(self,*args,**kwargs):
                    x=next(it);d=torch.distributions.Bernoulli(logits=logit)
                    return [x],d.log_prob(torch.tensor(float(x),dtype=logit.dtype)),logit*0
            sent=[]
            def run(i,a):sent.append(i);return float(a[0])
            loss,_=task_loss(Policy(),None,[],[0],0.,run,G=2,beta_kl=0,indexed=True)
            loss.backward()
            self.assertEqual(sorted(sent),[i for i,v in enumerate(actions) if v])
            weight=np.prod([probability if x else 1-probability for x in actions])
            gradients.append(weight*logit.grad.item())
        self.assertAlmostEqual(sum(gradients),-probability*(1-probability),places=10)
        p=torch.tensor(2.,requires_grad=True);opt=torch.optim.SGD([p],lr=.1)
        apply_batch(opt,[p*p,3*p]);self.assertAlmostEqual(p.item(),1.65,places=6)

    def test_kl_gradient_includes_sampled_prefix(self):
        import copy
        torch.manual_seed(17)
        p=Residual(1,(3,),.1,1.);ref=copy.deepcopy(p).requires_grad_(False)
        with torch.no_grad():
            p.linear.bias.fill_(.2)
            p.mlp[-1].weight.fill_(.4)
        xs=[[.2],[-.3]]
        first=torch.distributions.Categorical(logits=p.logits(xs[0]))
        first_ref=torch.distributions.Categorical(logits=ref.logits(xs[0]))
        exact=torch.distributions.kl_divergence(first,first_ref)
        for a in (0,1):
            d=torch.distributions.Categorical(logits=p.logits(xs[1],a))
            r=torch.distributions.Categorical(logits=ref.logits(xs[1],a))
            exact=exact+first.probs[a]*torch.distributions.kl_divergence(d,r)
        expected=torch.autograd.grad(exact,p.linear.bias)[0]
        mixture=0.
        for actions in itertools.product((0,1),repeat=2):
            with patch.object(torch.distributions.Categorical,'sample',side_effect=list(map(torch.tensor,actions))):
                _,logp,kl=p.rewrite(xs,[0,1],reference=ref)
                mixture=mixture+logp.detach().exp()*kl
        torch.testing.assert_close(torch.autograd.grad(mixture,p.linear.bias)[0],expected)

    def test_glm_control_structure_and_read_only_cache(self):
        old=[Step('draft',1,()),Step('final',0,(0,))]
        self.assertEqual(control_plan('all-glm',old),(old,[3,3],'rewrite-33'))
        steps,a,key=control_plan('single-glm',[])
        self.assertEqual((a,steps[0].access),([3],()))
        with tempfile.TemporaryDirectory() as td,patch('openai.OpenAI',side_effect=AssertionError('network')):
            p=Path(td)/'absent'
            w=Workers('eval-blind',output=p,roles=(3,),protocol='legacy-v1',cache_only=True)
            with self.assertRaises(CacheMiss) as cm:
                w.branch(dict(id='t',question='q'),steps,a,key)
            self.assertEqual(cm.exception.step,0)
            self.assertFalse(p.exists())

    def test_legacy_control_reuses_only_exact_prompt_and_branch(self):
        from runtime import MODEL, INSTRUCTION, hashlib, save, worker_messages
        task=dict(id='legacy',question='Q')
        steps=[Step('draft',0,()),Step('answer',2,(0,))];a=[3,3];key='rewrite-33'
        with tempfile.TemporaryDirectory() as td,patch('openai.OpenAI',side_effect=AssertionError('network')):
            old=Path(td)/'old';new=Path(td)/'new'
            params=dict(model=MODEL,temperature=.2,max_tokens=4096,reasoning_effort='low',
                        messages=[dict(role='system',content=INSTRUCTION)]+worker_messages('Q','draft',[]))
            digest=hashlib.sha256(json.dumps([task['id'],key,0,params],sort_keys=True).encode()).hexdigest()
            save(old/'responses'/digest[:2]/(digest+'.json'),dict(answer='draft',finish_reason='stop'))
            w=Workers('eval-blind',output=new,roles=(3,),protocol='legacy-v1',read_roots=(old,),cache_only=True)
            with self.assertRaises(CacheMiss) as cm:w.branch(task,steps,a,key)
            self.assertEqual(cm.exception.step,1)
            with self.assertRaises(CacheMiss) as cm:w.branch(task,steps,a,'different')
            self.assertEqual(cm.exception.step,0)
            self.assertFalse(new.exists())


if __name__=='__main__':unittest.main()
