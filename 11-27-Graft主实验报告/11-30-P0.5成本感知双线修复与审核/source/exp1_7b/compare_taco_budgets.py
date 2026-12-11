"""Replay the same TACO plans at two output limits with paired worker seeds and the training grader."""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import time
from pathlib import Path

from rollout import TACO_MAX_TOKENS, WORKER_MAX_TOKENS, Workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--op-root', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with (gzip.open if args.train_data.suffix == '.gz' else open)(args.train_data, 'rt') as f:
        rows = {r['id']:r for r in map(json.loads,f) if r['domain']=='taco'}
    with args.trajectories.open() as f:
        plans = sorted((r for r in map(json.loads,f) if r['domain']=='taco'), key=lambda r:r['candidate'])
    ids = [p['candidate'] for p in plans]
    if not plans or len(ids)!=len(set(ids)):
        raise ValueError('Expected distinct candidate IDs from one rollout batch')
    args.out.mkdir(exist_ok=False)
    result = {'source':str(args.trajectories), 'source_sha256':hashlib.sha256(args.trajectories.read_bytes()).hexdigest(),
              'questions':len({p['task_id'] for p in plans}), 'candidates':len(plans),
              'seed':'70000 + 10 * candidate + substep', 'taco_loop_guard':False, 'arms':[]}
    for budget in (WORKER_MAX_TOKENS,TACO_MAX_TOKENS):
        calls = []
        def emit(name, row):
            if name == 'calls':
                calls.append(row)
        workers = Workers(args.op_root, emit, loop_guard=False, taco_max_tokens=budget)
        def execute(plan):
            idx = plan['candidate']
            outcome, _ = workers.execute(1, idx, rows[plan['task_id']], plan['workflow'], False,
                                         worker_seed=70000+10*idx)
            return outcome
        try:
            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
                outcomes = list(pool.map(execute, plans))
            seconds = time.monotonic()-start
        finally:
            workers.close()
        if any(c['usage_source']!='server_final' or c['prompt_tokens'] is None or c['completion_tokens'] is None for c in calls):
            raise RuntimeError('Missing final usage in TACO comparison')
        arm = dict(max_new_tokens=budget, seconds=seconds, calls=len(calls), valid=sum(o['valid'] for o in outcomes),
                   correct=sum(o['correct'] for o in outcomes), correct_ids=[o['candidate'] for o in outcomes if o['correct']],
                   finish_reasons=dict(collections.Counter(c['finish_reason'] for c in calls)),
                   total_output_tokens=sum(c['completion_tokens'] for c in calls),
                   smaller_context_limited_calls=sum(c['requested_max_tokens']>c['max_tokens'] for c in calls))
        (args.out/f'calls-{budget}.json').write_text(json.dumps(sorted(calls,key=lambda c:(c['candidate'],c['substep'])))+'\n')
        result['arms'].append(arm)
        print(json.dumps(arm),flush=True)
    before,after=(set(arm['correct_ids']) for arm in result['arms'])
    result['wrong_to_right']=sorted(after-before)
    result['right_to_wrong']=sorted(before-after)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
