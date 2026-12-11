"""Exercise residual training, gate locking and blind scoring with simulated workers."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from contextlib import ExitStack
import adapt
import evaluate
import runtime
from runtime import rows,save

class EndToEnd(unittest.TestCase):
    def test_stages(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            out=Path(temp)
            levels=(48,96,140,192)
            for module in (runtime,adapt,evaluate):
                stack.enter_context(patch.object(module,'OUT',out))
                stack.enter_context(patch.object(module,'LEVELS',levels))
            def make_client(**unused):
                def create(model,messages,**kw):
                    a='A' if model==runtime.MODEL else 'B'
                    result=NS(message=NS(content=f'<answer>{a}</answer>'),finish_reason='stop')
                    return NS(choices=[result],usage=NS(completion_tokens=2,model_dump=lambda:{'completion_tokens':2,'prompt_tokens':1}))
                models=[*runtime.WORKERS.values(),runtime.MODEL]
                return NS(chat=NS(completions=NS(create=create)),models=NS(list=lambda:NS(data=[NS(id=m) for m in models])))
            stack.enter_context(patch('openai.OpenAI',side_effect=make_client))
            def plan(swap=False):
                return dict(text=f"model_id = [0,{3 if swap else 1}]\nsubtasks = ['solve','answer']\naccess_list = [[],[0]]",probs=[-.2,-.1],valid=True)
            for split,n in [('train',100),('validation',5),('blind',8)]:
                tasks=[dict(id=f'{split}-{i}',question=f'Q{i}',domain='logiqa',answer='A') for i in range(n)]
                (out/(split+'.jsonl')).write_text(''.join(json.dumps(t)+'\n' for t in tasks))
                for t in tasks:
                    save(out/'plans/base'/split/(t['id']+'.json'),plan())
                    if split=='blind':
                        for level in (0,*levels):save(out/'plans'/f'grpo-{level}'/split/(t['id']+'.json'),plan(level>96))
            adapt.main()
            self.assertEqual(json.loads((out/'graft/completed.json').read_text())['calls'],192)
            evaluate.main('validation')
            evaluate.main('blind')
            result=json.loads((out/'evaluation/results.json').read_text())
            self.assertEqual(result['first_target']['grpo'],140)
            self.assertIn('lb',result['certification'])
if __name__=='__main__':unittest.main()
