"""Prepare audited SFT targets or fit the resulting assistant completions."""
import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from heldout_baselines import atomic, direct_plan
from heldout_table import PROTOCOL_SHA, sha
from p05 import render

DOMAINS = ('taco', 'musique', 'dapo', 'logiqa')
WORKERS = range(3)


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as source:
        return [json.loads(line) for line in source]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def select_pool(train, heldout, prefix=960, per_domain=150):
    buckets = {domain: [] for domain in DOMAINS}
    for task in train[prefix:]:
        bucket = buckets[task['domain']]
        if len(bucket) < per_domain:
            bucket.append(task)
    pool = [task for bucket in buckets.values() for task in bucket]
    if len(pool) != len(DOMAINS) * per_domain:
        raise ValueError('incomplete per-domain SFT quota')
    blocked = train[:prefix] + heldout
    ids = {t['id'] for t in pool}
    if len(ids) != len(pool) or ids.intersection(t['id'] for t in blocked):
        raise ValueError('SFT ID overlap with heldout, RL prefix, or duplicate pool ID')
    questions = {' '.join(t['question'].split()) for t in blocked}
    if any(' '.join(t['question'].split()) in questions for t in pool):
        raise ValueError('SFT question text overlaps heldout or RL prefix')
    return pool


def past_plans(pool, paths):
    from fugu_ultra_repro.conductor import InvalidWorkflow, parse_workflow
    tasks = {t['id']: t['domain'] for t in pool}
    best, inventory = {}, []
    for path in paths:
        matching, qualified, ids, lengths = set(), set(), set(), Counter()
        rows = 0
        if path.is_file():
            with path.open() as source:
                for line in source:
                    r = json.loads(line)
                    rows += 1
                    tid = r['task_id']
                    ids.add(tid)
                    if tid not in tasks:
                        continue
                    if tasks[tid] != r['domain']:
                        raise ValueError(f'historical domain mismatch for {tid}')
                    matching.add(tid)
                    calls = [c['worker'] for c in r['calls']]
                    if r['valid'] is not True or r['correct'] is not True or not 2 <= len(calls) <= 5:
                        continue
                    try:
                        route = [step.worker for step in parse_workflow(r['workflow'], WORKERS)]
                    except InvalidWorkflow:
                        continue
                    if route != calls:
                        continue
                    qualified.add(tid)
                    lengths[len(route)] += 1
                    item = dict(workflow=r['workflow'], route=route, history=str(path),
                                step=r['step'], candidate=r['candidate'])
                    key = (len(route), digest(item['workflow']), str(path), r['step'], r['candidate'])
                    if tid not in best or key < best[tid][0]:
                        best[tid] = key, item
        inventory.append(dict(path=str(path), available=path.is_file(), rows=rows, unique_ids=len(ids),
                              matched_pool_ids=len(matching), eligible_ids=len(qualified), eligible_step_counts=lengths))
    selected = {tid: item for tid, (_, item) in best.items()}
    return selected, dict(sources=inventory, pool=len(tasks), eligible_ids=len(best),
                          eligible_by_domain=Counter(tasks[tid] for tid in best),
                          shortest_length_by_id=Counter(len(v['route']) for v in selected.values()))


def single_outcomes(pool, root, out, train_sha):
    from rollout import Workers
    workers = Workers(root, lambda *_: None, loop_guard=True, taco_max_tokens=6144, diversity_reward=False)
    try:
        def one(job):
            i, role = job
            task = pool[i]
            plan = direct_plan(role)
            marker = dict(id=task['id'], task_sha256=digest(task), train_sha256=train_sha,
                          worker=role, model=workers.models[role], seed=90000+10*i, workflow=plan)
            path = out/'single-outcomes'/f'{i:03d}-{role}.json'
            if path.exists():
                row = json.loads(path.read_text())
                if any(row[k] != v for k, v in marker.items()) or type(row['correct']) is not bool:
                    raise ValueError(f'stale single result {path}')
            else:
                result, _ = workers.execute(0, i, task, plan, False, worker_seed=marker['seed'])
                if result['task_id'] != task['id'] or not result['valid'] or result['route'] != [role]:
                    raise RuntimeError(f'direct plan failed for {task["id"]} worker {role}')
                row = dict(marker, correct=result['correct'])
                atomic(path, row)
            return task['id'], role, row['correct']
        scores = defaultdict(dict)
        with ThreadPoolExecutor(max_workers=96) as pool_exec:
            for tid, role, correct in pool_exec.map(one, ((i,w) for i in range(len(pool)) for w in WORKERS)):
                scores[tid][role] = correct
        return scores
    finally:
        workers.close()


def choose(pool, scores, history):
    totals = {domain: Counter() for domain in DOMAINS}
    for t in pool:
        votes = scores[t['id']]
        if set(votes) != set(WORKERS) or any(type(v) is not bool for v in votes.values()):
            raise ValueError('all three binary direct outcomes are required')
        totals[t['domain']].update({w:int(v) for w,v in votes.items()})
    selected, backup = {}, []
    for t in pool:
        tid, domain = t['id'], t['domain']
        wins = [w for w in WORKERS if scores[tid][w]]
        multi = history.get(tid)
        if wins:
            w = min(wins, key=lambda w: (-totals[domain][w], digest([tid,w])))
            selected[tid] = dict(workflow=direct_plan(w), route=[w],
                                 source='single_unique' if len(wins)==1 else 'single_ranked')
            if multi and len(multi['route']) <= 3 and (len(wins)==1 or domain in ('dapo','musique')):
                backup.append((len(wins), len(multi['route']), digest(tid), tid))
        elif multi:
            selected[tid] = dict(multi, source='multistep_rescue')
    n = len(selected)
    if not n:
        raise ValueError('no correct supervised targets')
    multi_count = sum(len(v['route'])>1 for v in selected.values())
    if multi_count/n < .20:
        for *_, tid in sorted(backup)[:max(0, math.ceil(.30*n)-multi_count)]:
            selected[tid] = dict(history[tid], source='multistep_backfill')
    rows = [dict(id=t['id'], domain=t['domain'], prompt=render(t,'balanced-v2'), **selected[t['id']])
            for t in pool if t['id'] in selected]
    domains = Counter(t['domain'] for t in pool)
    calls = Counter(w for r in rows for w in r['route'])
    return rows, dict(pool=len(pool), selected=len(rows), dropped=len(pool)-len(rows),
        direct_accuracy={d:{w:totals[d][w]/domains[d] for w in WORKERS} for d in domains},
        sources=Counter(r['source'] for r in rows), by_domain=Counter(r['domain'] for r in rows),
        sources_by_domain={d:Counter(r['source'] for r in rows if r['domain']==d) for d in domains},
        length_counts=Counter(len(r['route']) for r in rows),
        multi_share=sum(len(r['route'])>1 for r in rows)/len(rows),
        worker_call_share={w:calls[w]/sum(calls.values()) for w in WORKERS})


def prepare(a):
    protocol = a.frozen/'protocol.json'
    if sha(protocol) != PROTOCOL_SHA:
        raise ValueError('unrecognized frozen protocol')
    p = json.loads(protocol.read_text())
    test = a.frozen/'test.jsonl.gz'
    if sha(test) != p['test_sha256'] or sha(a.train_data) != p['train_sha256']:
        raise ValueError('training or heldout hash mismatch')
    pool = select_pool(read_rows(a.train_data), read_rows(test))
    sys.path.insert(0, str(a.op_root/'code/src'))
    history, inventory = past_plans(pool, a.history)
    inventory.update(train_sha256=p['train_sha256'], heldout_sha256=p['test_sha256'],
                     pool_ids_sha256=digest([r['id'] for r in pool]), per_domain=Counter(r['domain'] for r in pool),
                     rl_overlap_ids=0, heldout_overlap_ids=0)
    atomic(a.output/'history-inventory.json', inventory)
    if a.command == 'inventory':
        return
    scores = single_outcomes(pool, a.op_root, a.output, p['train_sha256'])
    records, summary = choose(pool, scores, history)
    tmp = a.output/('dataset-'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w') as handle:
        for r in records:
            print(json.dumps(r, ensure_ascii=False), file=handle)
    path = a.output/'sft-dataset.jsonl'
    os.replace(tmp,path)
    atomic(a.output/'sft-summary.json', dict(summary, **{'dataset_sha256':sha(path),'inventory':inventory}))

def encode_example(tokenizer, row):
    import torch
    prefix = tokenizer.apply_chat_template([{'role':'user', 'content':row['prompt']}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    plan_ids = tokenizer(row['workflow'], add_special_tokens=False)['input_ids']
    if not prompt_ids or not plan_ids or tokenizer.eos_token_id is None:
        raise ValueError('empty SFT prompt, completion or EOS')
    target = plan_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(target) > 8192:
        raise ValueError(f"SFT context overflow at {row['id']}")
    return (torch.tensor([prompt_ids + target]), torch.tensor([[-100]*len(prompt_ids) + target]))


def train_sft(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed
    from train import StreamingMasterAdamW
    set_seed(7)
    if a.epochs < 1 or a.accum < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        raise ValueError('invalid SFT hyperparameters')
    checkpoint = a.output/'sft-checkpoint'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    rows = read_rows(a.dataset)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('SFT data must contain unique supervised examples')
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    data = [encode_example(tok, r) for r in rows]
    cuda = a.device == 'cuda'
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True,
        dtype=torch.bfloat16 if cuda else torch.float32, attn_implementation='sdpa').to(a.device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    params = list(model.parameters())
    opt = (StreamingMasterAdamW([dict(params=params, weight_decay=0.)], a.lr, (.9,.999), 1e-8)
           if cuda else torch.optim.AdamW(params, lr=a.lr, weight_decay=0.))
    updates = math.ceil(len(data)/a.accum)*a.epochs
    scheduler = get_cosine_schedule_with_warmup(opt, math.ceil(.1*updates), updates)
    log = []
    for epoch in range(a.epochs):
        order = list(range(len(data)))
        random.Random(7+epoch).shuffle(order)
        for start in range(0,len(order),a.accum):
            tic = time.monotonic()
            batch = order[start:start+a.accum]
            n_tokens = sum(int((data[i][1] != -100).sum()) for i in batch)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.
            for i in batch:
                x,y = (t.to(a.device) for t in data[i])
                count = int((data[i][1] != -100).sum())
                loss = model(input_ids=x, labels=y, use_cache=False).loss
                scaled = loss*(count/n_tokens)
                scaled.backward()
                loss_sum += scaled.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if not math.isfinite(loss_sum):
                raise FloatingPointError('non-finite SFT loss')
            rate = opt.param_groups[0]['lr']
            opt.step()
            scheduler.step()
            if cuda:
                torch.cuda.synchronize()
            log.append(dict(step=len(log)+1, epoch=epoch+1, examples=len(batch), tokens=n_tokens,
                            loss=loss_sum, grad_norm=float(norm), lr=rate, seconds=time.monotonic()-tic))
            atomic(a.output/'sft-train-log.json', log)
    tmp = a.output/('checkpoint-'+uuid.uuid4().hex+'.tmp')
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    tmp.rename(checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('inventory', 'build-data'):
        cmd = subs.add_parser(name)
        for arg in ('op-root', 'train-data', 'frozen', 'output'):
            cmd.add_argument('--'+arg, type=Path, required=True)
        cmd.add_argument('--history', type=Path, nargs='+', required=True)
    cmd = subs.add_parser('train-sft')
    for arg in ('model','dataset','output'):
        cmd.add_argument('--'+arg, type=Path, required=True)
    cmd.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    cmd.add_argument('--epochs', type=int, default=2)
    cmd.add_argument('--accum', type=int, default=8)
    cmd.add_argument('--lr', type=float, default=5e-6)
    a = parser.parse_args()
    if a.command in ('inventory','build-data'):
        roots = [a.frozen, a.train_data.parent] + [p.parent.parent for p in a.history]
    else:
        roots = [a.model]
    if any(a.output.resolve().is_relative_to(p.resolve()) for p in roots):
        raise ValueError('use a separate output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'.sft.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.command == 'train-sft':
            train_sft(a)
        else:
            prepare(a)


if __name__ == '__main__':
    main()
