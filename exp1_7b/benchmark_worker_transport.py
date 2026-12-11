"""Replay frozen real worker requests in balanced streaming/buffered order."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

from openai import OpenAI

from rollout import SYSTEM

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixed-up-to', type=int, default=0, help='Match historical completion length up to this cap in both arms.')
    args = parser.parse_args()
    sys.path.insert(0, str(args.previous.parent / 'code/src'))
    from fugu_ultra_repro.conductor import worker_messages
    from fugu_ultra_repro.gateway_workers import WORKERS, collect_stream, options
    with gzip.open(args.previous / 'train.jsonl.gz', 'rt') as f:
        tasks = {r['id']: r for r in map(json.loads, f)}
    frozen = []
    with (args.previous / 'update/trajectories-01.jsonl').open() as f:
        for row in sorted(map(json.loads, f), key=lambda r: r['candidate']):
            task = tasks[row['task_id']]
            trace = row.get('trace', [])
            for item in trace:
                messages = [{'role': 'system', 'content': SYSTEM[task['domain']]}]
                messages += worker_messages(task['question'], item['subtask'], [trace[j] for j in item['access']])
                idx = row['candidate'] * 10 + item['step']
                length = row['calls'][item['step']]['completion_tokens']
                frozen.append((idx, item['worker'], messages, length))
    random.Random(7).shuffle(frozen)
    batches = [frozen[:48], frozen[48:96]]
    key = Path('/mnt/shared-storage-user/solution/tangjia/services/h-vllm-0930/api_key').read_text().strip()
    clients = {r: OpenAI(api_key=key, base_url=f'http://127.0.0.1:{18101+r}/v1', max_retries=0, timeout=360) for r in WORKERS}
    gates = {r: threading.BoundedSemaphore(n) for r, n in enumerate([32, 64, 32])}
    def query(task, stream):
        idx, role, messages, previous_length = task
        with gates[role]:
            start = time.monotonic()
            kwargs = {'stream_options': {'include_usage': True}} if stream else {}
            model_options = options(WORKERS[role])
            budget = min(max(1, previous_length), args.fixed_up_to) if args.fixed_up_to else 4096
            if args.fixed_up_to:
                extra = dict(model_options.get('extra_body', {}), min_tokens=budget, ignore_eos=True)
                model_options = dict(model_options, extra_body=extra)
            response = clients[role].chat.completions.create(model=WORKERS[role], messages=messages,
                max_tokens=budget, temperature=0.2, seed=100000 + idx, stream=stream, **kwargs, **model_options)
            if stream:
                response = collect_stream(response, start)
            if args.fixed_up_to and response.usage.completion_tokens != budget:
                raise ValueError(f'Expected {budget} generated tokens, received {response.usage.completion_tokens}')
            choice = response.choices[0]
            return dict(id=idx, role=role, seconds=time.monotonic()-start, tokens=response.usage.completion_tokens,
                        finish=choice.finish_reason, sha256=hashlib.sha256((choice.message.content or '').encode()).hexdigest())
    with args.out.open('x', buffering=1) as out, concurrent.futures.ThreadPoolExecutor(48) as pool:
        for index, batch in enumerate(batches):
            for stream in ((True, False) if index == 0 else (False, True)):
                start = time.monotonic()
                futures = [pool.submit(query, task, stream) for task in batch]
                answers = [f.result() for f in concurrent.futures.as_completed(futures)]
                record = dict(block=index, stream=stream, seconds=time.monotonic()-start, calls=answers)
                print(json.dumps(record), file=out)
                print(index, stream, round(record['seconds'], 2), sum(r['tokens'] for r in answers), flush=True)

if __name__ == '__main__':
    main()
