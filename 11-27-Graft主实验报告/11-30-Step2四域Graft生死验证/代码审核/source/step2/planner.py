import hashlib
import re
from pathlib import Path

import torch
from fugu_ultra_repro.conductor import parse_workflow
from fugu_ultra_repro.workflow import InvalidWorkflow
from p05 import render
from protocol import save


def content(task,expanded):
    base=render(task,'balanced-v2')
    if not expanded:return base
    anchor='Model 0\nModel 1\nModel 2'
    # Only edit the system's worker list and demos, never the question.
    marker='__STEP2_FOUR_ROLE_QUESTION_SLOT__'
    template=render(dict(task,question=marker),'balanced-v2')
    head,tail=template.split(marker)
    shift=int(hashlib.sha256(task['id'].encode()).hexdigest()[:16],16)%4
    templates=iter(((0,), (1,2), (3,0,1)))
    def rewrite(match):
        values=[(w+shift)%4 for w in next(templates)]
        return 'model_id = '+str(values)
    head,n=re.subn(r'(?m)^model_id = \[[0-2, ]+\]$',rewrite,head,count=3)
    if n!=3 or tail.count(anchor)!=1:raise ValueError('balanced template changed')
    return head+task['question']+tail.replace(anchor,anchor+'\nModel 3',1)


def role_logps(text,suffix,decode,logprobs,roles):
    match=re.search(r'(?m)^\s*model[ _]id\s*=\s*\[([^\]]*)\]',text)
    if match is None:raise ValueError('missing role sequence')
    digits=list(re.finditer(r'\d+',match[1]))
    if [int(d[0]) for d in digits]!=roles:raise ValueError('role token alignment failed')
    ends=[0]
    for k in range(len(suffix)):
        ends.append(len(decode(suffix[:k+1])))
        if ends[-1]>=match.end(1):break
    result=[]
    for d in digits:
        a,b=match.start(1)+d.start(),match.start(1)+d.end()
        idx=[k for k in range(len(ends)-1) if ends[k]<b and ends[k+1]>a]
        if not idx:raise ValueError('missing log probability')
        result.append(float(sum(logprobs[k] for k in idx)))
    return result


def seed_for(task):
    return 7+int(hashlib.sha256(task['id'].encode()).hexdigest()[:7],16)


def generate(tasks,ck,expanded,directory,checkpoint_hash):
    import json
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from train import planner_stop_token_ids
    directory.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(ck,local_files_only=True)
    model=None
    for task in tasks:
        path=directory/(hashlib.sha256(task['id'].encode()).hexdigest()+'.json')
        prompt=tok.apply_chat_template([{'role':'user','content':content(task,expanded)}],tokenize=False,
                 add_generation_prompt=True,enable_thinking=False)
        seed=seed_for(task)
        contract=dict(id=task['id'],checkpoint=checkpoint_hash,expanded=expanded,seed=seed,
                      prompt_sha=hashlib.sha256(prompt.encode()).hexdigest())
        if path.exists():
            row=json.loads(path.read_text())
            if any(row[k]!=v for k,v in contract.items()):raise ValueError('stale plan')
            continue
        if model is None:
            model=AutoModelForCausalLM.from_pretrained(ck,local_files_only=True,dtype=torch.bfloat16,
                   attn_implementation='sdpa').to('cuda').eval()
        inp=tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        if inp.input_ids.shape[1]+1024>8192:raise ValueError(f"planner context overflow at {task['id']}")
        torch.manual_seed(seed)
        with torch.inference_mode():
            gen=model.generate(**inp,max_new_tokens=1024,do_sample=True,temperature=1.,top_k=0,top_p=1.,
                    return_dict_in_generate=True,output_logits=True,pad_token_id=tok.eos_token_id,
                    eos_token_id=planner_stop_token_ids(model.config,tok))
            ids=gen.sequences[0,inp.input_ids.shape[1]:].tolist()
            decode=lambda v:tok.decode(v,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            text=decode(ids)
            try:steps=parse_workflow(text,range(4 if expanded else 3))
            except InvalidWorkflow:steps=[]
            logps=[x[0].float().log_softmax(-1)[i].item() for x,i in zip(gen.logits,ids)] if steps else []
            probs=role_logps(text,ids,decode,logps,[s.worker for s in steps]) if steps else []
        save(path,dict(contract,text=text,probs=probs,valid=bool(steps)))
    return load_plans(tasks,directory)


def load_plans(tasks,directory):
    import json
    return [json.loads((directory/(hashlib.sha256(t['id'].encode()).hexdigest()+'.json')).read_text()) for t in tasks]
