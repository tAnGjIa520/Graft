"""Strict paired evaluation of the new s60 checkpoint; --dry-run is CPU-only."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys

from heldout_baselines import atomic, generate, run_workers, verify_sources
from heldout_table import historical, ids_hash, make_table, paired_stats, panel, read_outcomes, sha, SINGLES
from p05 import collapse, render
from transformers import AutoTokenizer

ARMS = ('balanced-s60', 'sft-warmstart', 'sft-drgrpo-s60')

def main():
    ap=argparse.ArgumentParser()
    for name in ('frozen','singles','output','checkpoint'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--arm-name', choices=ARMS, default='balanced-s60')
    ap.add_argument('--balanced-results', type=Path)
    ap.add_argument('--warmstart-results', type=Path)
    ap.add_argument('--socket');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    root=a.frozen.resolve();output=a.output.resolve();ck=a.checkpoint.resolve()
    if any(output==x or x in output.parents for x in (root,a.singles.resolve(),ck)):raise ValueError('isolated output required')
    p,tasks,prompts=panel(root);verify_sources(root);refs=historical(root,tasks,p)
    arm_name = a.arm_name
    other_roots = {}
    if arm_name != 'balanced-s60':
        if a.balanced_results is None:
            ap.error('new policies require --balanced-results')
        other_roots['balanced-s60'] = a.balanced_results
    if arm_name == 'sft-drgrpo-s60':
        if a.warmstart_results is None:
            ap.error('final policy requires --warmstart-results')
        if a.dry_run and not a.warmstart_results.exists():
            print('dry-run: warmstart outcomes pending at', a.warmstart_results)
        else:
            other_roots['sft-warmstart'] = a.warmstart_results
    for key, refdir in other_roots.items():
        if output.is_relative_to(refdir.resolve()):
            raise ValueError('historical output is read-only')
        refs[key] = read_outcomes(refdir, key, tasks, p['test_sha256'])
    for arm in (('step-0', *SINGLES) if arm_name != 'balanced-s60' else SINGLES):refs[arm]=read_outcomes(a.singles,arm,tasks,p['test_sha256'])
    tok=AutoTokenizer.from_pretrained(p['checkpoints']['pure'],local_files_only=True)
    sys.path.insert(0,str(root.parent/'code/src'))
    for row,task in zip(prompts,tasks):
        prompt=tok.apply_chat_template([{'role':'user','content':render(task,'balanced-v2')}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=tok(prompt,add_special_tokens=False)['input_ids']
        if len(tokens)+p['planner_max_new_tokens']>8192:raise ValueError('overflow for '+task['id'])
        row.update(tokens=tokens,prompt_sha256=ids_hash(tokens))
    digest=hashlib.sha256(''.join(r['prompt_sha256'] for r in prompts).encode()).hexdigest()
    if a.dry_run:
        print('aligned',arm_name,len(tasks),'prompts, seeds, references',list(refs),digest);return
    if not a.socket:ap.error('missing served checkpoint socket')
    weights=sorted(ck.glob('*.safetensors'))
    if not weights:raise ValueError('missing policy weights')
    fingerprint=hashlib.sha256(''.join(f.name+sha(f) for f in weights).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate(output,p,prompts,ck,a.socket,arm_name,fingerprint)
        run_workers(root,output,p,tasks,prompts,ck,[arm_name],96,arm_name,fingerprint)
        fresh=read_outcomes(output,arm_name,tasks,p['test_sha256'])
        arms = {**refs, arm_name:fresh}
        table = make_table(tasks, arms)
        result = [r for r in table if r['arm'] == arm_name]
        for row in result:
            for key in refs:
                if key in ('pure', 'diversity'):
                    continue
                grouped = [[fresh[i]['correct']-refs[key][i]['correct']
                            for i,t in enumerate(tasks) if t['domain']==domain]
                           for domain in p['counts'] if row['domain'] in ('overall','macro',domain)]
                row['vs_'+key] = paired_stats(grouped, row['domain']=='macro')
        routes = {}
        for name, outcomes in arms.items():
            routes[name] = {}
            for domain in ('overall', *p['counts']):
                group = [r for r,t in zip(outcomes,tasks) if domain in ('overall', t['domain'])]
                metrics = collapse(group, 0.)
                metrics.pop('kl_mean')
                routes[name][domain] = dict(metrics, n=len(group), valid=sum(r['valid'] for r in group))
        atomic(output/'comparison.json',dict(rows=result, table=table, routes=routes,
               protocol=p['test_sha256'], prompts=digest, weight_hash=fingerprint))

if __name__=='__main__':main()
