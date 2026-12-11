"""Compare file reload and CUDA IPC on the same checkpoint and frozen planner prompts."""
import argparse
import gzip
import json
import math
import time
from pathlib import Path

import httpx
import torch
from transformers import AutoConfig, AutoTokenizer

from train import DEFAULT_OP_ROOT, TEXT_MODEL, init_ipc_sync, model_from, planner_model_name, reload_sampler, render_planner_prompts, sync_sampler_ipc


def probe(client, prompts, served_model):
    reset = client.post('/reset_prefix_cache').raise_for_status().json()
    if not reset.get('success'):
        raise RuntimeError('Planner cache reset failed')
    samples = []
    for prompt in prompts:
        payload = dict(model=served_model, prompt=prompt, temperature=0,
                       seed=7, max_tokens=1, logprobs=20, return_tokens_as_token_ids=True)
        choice = client.post('/v1/completions', json=payload).raise_for_status().json()['choices'][0]
        logprobs = choice['logprobs']
        values = logprobs['top_logprobs'][0]
        if len(values) < 20 or not all(math.isfinite(value) for value in values.values()):
            raise ValueError('Incomplete top-20 log probabilities')
        samples.append((logprobs['tokens'][0], values))
    return samples


def compare(left, right):
    same_token = same_support = 0
    max_delta = 0.
    for (token_a, a), (token_b, b) in zip(left, right, strict=True):
        same_token += token_a == token_b
        same_support += a.keys() == b.keys()
        max_delta = max([max_delta] + [abs(a[key]-b[key]) for key in a.keys() & b.keys()])
    return dict(same_next_token=same_token, same_top20=same_support, max_shared_logprob_delta=max_delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sampler-socket', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, help='Base control, inferred from the run config when available.')
    parser.add_argument('--op-root', type=Path, default=DEFAULT_OP_ROOT)
    parser.add_argument('--served-model-name')
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config_file = args.checkpoint.parent/'config.json'
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    base = args.base_model or config.get('model')
    if not base:
        family = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True).get_text_config().model_type
        base = {'qwen3_5_text': args.op_root/TEXT_MODEL,
                'qwen2': '/mnt/shared-storage-user/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen--Qwen2.5-7B-Instruct'}.get(family)
        if not base:
            parser.error('Supply --base-model when the base cannot be inferred from this checkpoint.')
    with (gzip.open if args.train_data.suffix=='.gz' else open)(args.train_data, 'rt') as f:
        rows = [json.loads(next(f)) for _ in range(16)]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if all('question' in row for row in rows):
        render_planner_prompts(rows, tokenizer, args.op_root)
    prompts = tokenizer([row['planner_prompt'] for row in rows], add_special_tokens=False)['input_ids']
    if len({tuple(ids) for ids in prompts}) != len(prompts):
        raise ValueError('Expected 16 distinct planner prompts')
    model = model_from(args.checkpoint).to('cuda:0')
    served_model = args.served_model_name or config.get('served_model_name') or planner_model_name(model.config)
    with httpx.Client(base_url='http://localhost', transport=httpx.HTTPTransport(uds=args.sampler_socket),
                      timeout=180, trust_env=False) as client:
        if not init_ipc_sync(client):
            raise RuntimeError('CUDA IPC must be enabled on the private verification sampler')
        reload_sampler(client, args.checkpoint)
        reference = probe(client, prompts, served_model)
        reference_again = probe(client, prompts, served_model)
        # A no-op transfer must not pass because the reference was already loaded.
        reload_sampler(client, base)
        before = probe(client, prompts, served_model)
        start = time.monotonic()
        sync_sampler_ipc(client, model, torch.device('cuda:0'))
        sync_seconds = time.monotonic()-start
        ipc = probe(client, prompts, served_model)
        ipc_again = probe(client, prompts, served_model)
    count, tolerance = len(rows), 1e-5
    comparisons = dict(file_repeat=compare(reference, reference_again), ipc_repeat=compare(ipc, ipc_again),
                       same_checkpoint=compare(reference, ipc), base_control=compare(reference, before))
    def matches(result):
        return (result['same_next_token'] == count and result['same_top20'] == count
                and result['max_shared_logprob_delta'] <= tolerance)
    passed = all(matches(comparisons[name]) for name in ('file_repeat','ipc_repeat','same_checkpoint'))
    passed = passed and not matches(comparisons['base_control'])
    result = dict(passed=passed, checkpoint=str(args.checkpoint.resolve()), base_model=str(base), served_model_name=served_model,
                  task_ids=[r['id'] for r in rows],
                  top_k=20, batch_size=1, absolute_tolerance=tolerance, ipc_seconds=sync_seconds,
                  comparisons=comparisons)
    with args.out.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    if not passed:
        raise RuntimeError(f'Same-checkpoint IPC validation failed: {comparisons}')


if __name__ == '__main__':
    main()
