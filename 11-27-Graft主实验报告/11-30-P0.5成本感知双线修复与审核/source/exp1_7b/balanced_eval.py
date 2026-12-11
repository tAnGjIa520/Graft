"""Strict paired evaluation of the new s60 checkpoint; --dry-run is CPU-only."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys

from heldout_baselines import atomic, generate, run_workers, verify_sources
from heldout_table import historical, ids_hash, make_table, paired_stats, panel, read_outcomes, sha, SINGLES
from p05 import render
from transformers import AutoTokenizer

ARM='balanced-s60'

def main():
    ap=argparse.ArgumentParser()
    for name in ('frozen','singles','output','checkpoint'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--socket');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    root=a.frozen.resolve();output=a.output.resolve();ck=a.checkpoint.resolve()
    if any(output==x or x in output.parents for x in (root,a.singles.resolve(),ck)):raise ValueError('isolated output required')
    p,tasks,prompts=panel(root);verify_sources(root);refs=historical(root,tasks,p)
    for arm in SINGLES:refs[arm]=read_outcomes(a.singles,arm,tasks,p['test_sha256'])
    tok=AutoTokenizer.from_pretrained(p['checkpoints']['pure'],local_files_only=True)
    sys.path.insert(0,str(root.parent/'code/src'))
    for row,task in zip(prompts,tasks):
        prompt=tok.apply_chat_template([{'role':'user','content':render(task,'balanced-v2')}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=tok(prompt,add_special_tokens=False)['input_ids']
        if len(tokens)+p['planner_max_new_tokens']>8192:raise ValueError('overflow for '+task['id'])
        row.update(tokens=tokens,prompt_sha256=ids_hash(tokens))
    digest=hashlib.sha256(''.join(r['prompt_sha256'] for r in prompts).encode()).hexdigest()
    if a.dry_run:
        print('aligned',len(tasks),'balanced prompts, seeds, five references',digest);return
    if not a.socket:ap.error('missing served checkpoint socket')
    weights=sorted(ck.glob('*.safetensors'))
    if not weights:raise ValueError('missing policy weights')
    fingerprint=hashlib.sha256(''.join(f.name+sha(f) for f in weights).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate(output,p,prompts,ck,a.socket,ARM,fingerprint)
        run_workers(root,output,p,tasks,prompts,ck,[ARM],96,ARM,fingerprint)
        fresh=read_outcomes(output,ARM,tasks,p['test_sha256'])
        result=[r for r in make_table(tasks,{**refs,ARM:fresh}) if r['arm']==ARM]
        for row in result:
            for arm in SINGLES:
                grouped=[[fresh[i]['correct']-refs[arm][i]['correct'] for i,t in enumerate(tasks) if t['domain']==d] for d in p['counts'] if row['domain'] in ('overall','macro',d)]
                row['vs_'+arm]=paired_stats(grouped,row['domain']=='macro')
        atomic(output/'comparison.json',dict(rows=result,protocol=p['test_sha256'],prompts=digest,weight_hash=fingerprint))

if __name__=='__main__':main()

