import argparse
import re
from runtime import *

def decode_options(mode):
    if mode=='greedy':return dict(do_sample=False)
    if mode=='sample':return dict(do_sample=True,temperature=1.,top_p=1.,top_k=0)
    raise ValueError('unknown decode mode')

def validate_cached(path, mode, checkpoint, ids):
    row=json.loads(path.read_text())
    if row.get('decode','sample')!=mode:
        raise ValueError(f'{path} uses a different decode mode; use a separate run directory')
    if 'checkpoint' in row and (row['checkpoint']!=str(checkpoint) or row['worker_ids']!=list(ids)):
        raise ValueError(f'incompatible cached planner configuration: {path}')

def generate(directory,split,checkpoint,ids,decode='greedy'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tasks=rows(OUT/(split+'.jsonl'))
    folder=directory/split
    metadata=dict(decode=decode,checkpoint=str(checkpoint),worker_ids=list(ids))
    marker=directory/'generation-config.json'
    if marker.is_file() and json.loads(marker.read_text())!=metadata:
        raise ValueError('planner configuration changed; use a separate run directory')
    if not marker.exists():
        for cached in directory.glob('*/*.json'):
            validate_cached(cached,decode,checkpoint,ids)
        save(marker,metadata)
    missing=[]
    for i,t in enumerate(tasks):
        path=folder/(t['id']+'.json')
        if path.exists():validate_cached(path,decode,checkpoint,ids)
        else:missing.append((i,t))
    if not missing:return
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').to('cuda').eval()
    for i,t in missing:
        path=folder/(t['id']+'.json')
        if path.exists():continue
        p=prompt(tok,t['question'],ids)
        inp=tok(p,return_tensors='pt').input_ids.to('cuda')
        torch.manual_seed(7000+i)
        with torch.inference_mode():
            seq=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=1024,
                               **decode_options(decode),pad_token_id=tok.eos_token_id)
            suffix=seq[0,inp.shape[1]:].tolist()
            if suffix and suffix[-1]==tok.eos_token_id:suffix.pop()
            text=tok.decode(suffix,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            result=dict(text=text,valid=False,probs=[],seed=7000+i,**metadata)
            try:steps=parse_workflow(text,ids)
            except InvalidWorkflow:steps=[]
            if steps:
                m=re.search(r'^\s*model[ _]id\s*=\s*\[([^\]]*)\]',text,re.M)
                matches=list(re.finditer(r'\d+',m[1]))
                assert len(matches)==len(steps)
                # Token boundaries from the generated sequence (BPE re-encoding may differ).
                end=m.end(1)
                offsets=[0]
                for j in range(len(suffix)):
                    offsets.append(len(tok.decode(suffix[:j+1],skip_special_tokens=True,clean_up_tokenization_spaces=False)))
                    if offsets[-1]>=end:break
                n=len(offsets)-1
                logits=model(seq[:,:inp.shape[1]+n-1],logits_to_keep=n).logits[0].float().log_softmax(-1)
                probs=[]
                for x in matches:
                    a,b=m.start(1)+x.start(),m.start(1)+x.end()
                    js=[j for j in range(n) if offsets[j]<b and offsets[j+1]>a]
                    assert js
                    probs.append(sum(logits[j,suffix[j]].item() for j in js))
                result.update(valid=True,probs=probs)
        save(path,result)
        if i%32==0:print(split,i+1,flush=True)
    del model
    torch.cuda.empty_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','validation','blind'])
    parser.add_argument('--decode',choices=('greedy','sample'),default=os.environ.get('GRAFT_DECODE','greedy'))
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--budget',type=int)
    group.add_argument('--all-budgets',action='store_true',help='Generate base and GRPO plans under one GPU reservation')
    args=parser.parse_args()
    for budget in ((None,0,*LEVELS) if args.all_budgets else (args.budget,)):
        ck=BASE/'inference-checkpoints/step-000050' if budget in (None,0) else OUT/'grpo'/f'model-{budget}'
        generate(OUT/'plans'/('base' if budget is None else f'grpo-{budget}'),args.split,ck,range(3 if budget is None else 4),args.decode)
