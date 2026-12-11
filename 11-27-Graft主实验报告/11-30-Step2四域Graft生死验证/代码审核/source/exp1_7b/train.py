"""Online 16-by-8 GRPO on one training GPU, with overlapped exact microbatches, streaming FP32 AdamW, and CUDA IPC weight sync."""
import argparse
import base64
import collections
import gzip
import hashlib
import importlib.util
import json
import math
import pickle
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import torch
from datasets import Dataset
from torch.multiprocessing.reductions import reduce_tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig
from trl.trainer.utils import pad

from rollout import TACO_MAX_TOKENS, Workers, sample_and_dispatch

DEFAULT_OP_ROOT = Path('/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base')
TEXT_MODEL = Path('models/Qwen3.5-9B-text-bf16')
MODEL = str(DEFAULT_OP_ROOT / TEXT_MODEL)
N, G, MICRO = 16, 8, 4
BATCH = N * G
STREAMING_CHUNK_ELEMS = 64 * 1024 * 1024  # 64M FP32 elems = 256MB per buffer (~2GB total VRAM for 2x4 staging)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--op-root', required=True, type=Path)
    p.add_argument('--train-data', required=True, type=Path)
    p.add_argument('--sampler-socket', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--model', help='Initial text policy; defaults to the Qwen3.5-9B export under --op-root.')
    p.add_argument('--served-model-name', help='vLLM model ID when using a custom alias.')
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--timing', action='store_true', help='One nonzero constant-LR update matching the prior timing run.')
    p.add_argument('--verify-gradients', action='store_true', help='After export, replay the frozen batch with full-batch TRL advantages and no update.')
    p.add_argument('--stream-workers', action='store_true')
    p.add_argument('--no-diversity-reward', dest='diversity_reward', action='store_false',
                   help='Use a binary correctness reward for GRPO regardless of the workers selected.')
    p.add_argument('--diversity-reward',dest='diversity_reward',action='store_true',
                   help='Explicitly enable the historical diversity bonus, including with a zero step penalty.')
    p.set_defaults(diversity_reward=None)
    p.add_argument('--no-loop-guard', action='store_true', help='Disable text and TACO repetition guards.')
    p.add_argument('--taco-worker-max-tokens', type=int, default=TACO_MAX_TOKENS,
                   help='Maximum new tokens for each TACO worker call, subject to the remaining context.')
    p.add_argument('--optimizer', choices=('streaming', 'cpu'), default='streaming',
                   help='Exact FP32 master AdamW backend: streaming (pinned CPU->GPU double-buffered) or legacy cpu.')
    p.add_argument('--measure-sync', action='store_true', help='Also time one post-update sampler weight sync during --timing.')
    p.add_argument('--step-cost-lambda',type=float,default=.03)
    p.add_argument('--kl-beta',type=float,default=.02)
    p.add_argument('--prompt-mode',choices=('legacy','balanced-v2'),default='legacy')
    p.add_argument('--advantage-mode', choices=('grpo', 'drgrpo'), default='grpo')
    p.add_argument('--learning-rate', type=float, help='Peak rate (normal 1e-6, timing 1.25e-7).')
    args = p.parse_args()
    if args.learning_rate is None:
        args.learning_rate = 1.25e-7 if args.timing else 1e-6
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        p.error('--learning-rate must be finite and positive')
    if not all(math.isfinite(x) and x>=0 for x in (args.kl_beta,args.step_cost_lambda)):p.error('invalid KL or step penalty')
    if args.diversity_reward is None:args.diversity_reward=False
    if args.model is None:
        args.model = str(args.op_root / TEXT_MODEL)
    if args.steps < 1 or ((args.timing or args.verify_gradients) and args.steps != 1):
        p.error('Timing and gradient verification require exactly one update.')
    if args.taco_worker_max_tokens < 1:
        p.error('--taco-worker-max-tokens must be positive')
    return args


class Log:
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()

    def emit(self, name, data):
        line = json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n'
        with self.lock, (self.path / (name+'.jsonl')).open('a') as f:
            f.write(line)

    def save(self, name, data):
        file = self.path / (name+'.json')
        tmp = file.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
        tmp.replace(file)


class StreamingMasterAdamW(torch.optim.Optimizer):
    """Exact FP32 master weights + AdamW moments in pinned CPU RAM, updated in 256MB GPU-fused chunks.

    Each parameter carries its own Adam step, including across format-version 1 checkpoints.
    """
    def __init__(self, groups, lr, betas, eps, chunk_elems=STREAMING_CHUNK_ELEMS):
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps))
        self.chunk_elems = chunk_elems
        self.updated_numel = 0
        self._step_counts = {}

        # Plan contiguous flat layout across all trainable params so we only make 3 pinned allocations total.
        total_elems = sum(p.numel() for g in self.param_groups for p in g['params'])
        self._master_buf = torch.empty(total_elems, dtype=torch.float32, pin_memory=True)
        self._exp_avg_buf = torch.zeros(total_elems, dtype=torch.float32, pin_memory=True)
        self._exp_avg_sq_buf = torch.zeros(total_elems, dtype=torch.float32, pin_memory=True)

        self._param_views = []  # per group: list of (p, master_view, m_view, v_view)
        self._chunks = []       # list of (group_idx, buf_start, buf_end, [(p, p_start, p_end, chunk_off), ...])
        offset = 0
        dev = None
        for gi, group in enumerate(self.param_groups):
            g_views = []
            cur_slices = []
            cur_start = offset
            cur_len = 0
            for p in group['params']:
                if dev is None:
                    dev = p.device
                n = p.numel()
                mv = self._master_buf[offset:offset+n].view(p.shape)
                ev1 = self._exp_avg_buf[offset:offset+n].view(p.shape)
                ev2 = self._exp_avg_sq_buf[offset:offset+n].view(p.shape)
                mv.copy_(p.detach().float().cpu())
                g_views.append((p, mv, ev1, ev2))
                self._step_counts[p] = 0

                # Split giant tensors (e.g. embed_tokens / lm_head) so GPU staging stays bounded at ~2GB.
                p_off = 0
                while p_off < n:
                    room = self.chunk_elems - cur_len
                    if room == 0:
                        self._chunks.append((gi, cur_start, cur_start + cur_len, cur_slices))
                        cur_start = offset + p_off
                        cur_len = 0
                        cur_slices = []
                        room = self.chunk_elems
                    take = min(n - p_off, room)
                    cur_slices.append((p, p_off, p_off + take, cur_len))
                    cur_len += take
                    p_off += take
                offset += n
            if cur_slices:
                self._chunks.append((gi, cur_start, cur_start + cur_len, cur_slices))
            self._param_views.append(g_views)

        self._device = dev
        max_chunk = max((end - start for _, start, end, _ in self._chunks), default=0)
        self._streams = [torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)]
        self._slots = [
            (
                torch.empty(max_chunk, dtype=torch.float32, device=dev),
                torch.empty(max_chunk, dtype=torch.float32, device=dev),
                torch.empty(max_chunk, dtype=torch.float32, device=dev),
                torch.empty(max_chunk, dtype=torch.float32, device=dev),
            )
            for _ in range(2)
        ]

    def master_params(self):
        return [mv for g_views in self._param_views for _, mv, _, _ in g_views]

    def state_dict(self):
        # Format-version 1 compatible with yinlian_full.MasterAdamW.
        cpu_state = {}
        cpu_groups = []
        idx = 0
        for group, g_views in zip(self.param_groups, self._param_views, strict=True):
            ids = []
            for p, mv, ev1, ev2 in g_views:
                ids.append(idx)
                if self._step_counts[p] > 0:
                    cpu_state[idx] = {
                        'step': torch.tensor(self._step_counts[p], dtype=torch.float32),
                        'exp_avg': ev1.clone(),
                        'exp_avg_sq': ev2.clone(),
                    }
                idx += 1
            cpu_groups.append({
                'lr': group['lr'], 'betas': group['betas'], 'eps': group['eps'],
                'weight_decay': group['weight_decay'], 'amsgrad': False, 'maximize': False,
                'foreach': False, 'capturable': False, 'differentiable': False, 'fused': None,
                'params': ids,
            })
        return dict(
            format_version=1,
            outer=super().state_dict(),
            cpu_optimizer={'state': cpu_state, 'param_groups': cpu_groups},
            master_weights=[[mv.detach().clone() for _, mv, _, _ in g_views] for g_views in self._param_views],
        )

    def load_state_dict(self, state_dict):
        if state_dict.get('format_version') != 1:
            raise ValueError('Checkpoint lacks exact FP32 master optimizer state')
        super().load_state_dict(state_dict['outer'])
        cpu_opt = state_dict['cpu_optimizer']
        cpu_state = cpu_opt['state']
        with torch.no_grad():
            for g_views, saved_group, cpu_group in zip(self._param_views, state_dict['master_weights'],
                                                       cpu_opt['param_groups'], strict=True):
                for (p, mv, ev1, ev2), saved, state_id in zip(g_views, saved_group, cpu_group['params'], strict=True):
                    if saved.shape != mv.shape or saved.dtype != torch.float32:
                        raise ValueError('Incompatible master weight checkpoint')
                    mv.copy_(saved.to(device='cpu'))
                    p.copy_(mv)
                    st = cpu_state.get(state_id)
                    if st:
                        ev1.copy_(st['exp_avg'].to(device='cpu', dtype=torch.float32))
                        ev2.copy_(st['exp_avg_sq'].to(device='cpu', dtype=torch.float32))
                        self._step_counts[p] = int(st['step'].item())
                    else:
                        ev1.zero_()
                        ev2.zero_()
                        self._step_counts[p] = 0

    @staticmethod
    def _update_fp32(master, exp_avg, exp_avg_sq, grad, group, step):
        beta1, beta2 = group['betas']
        lr = float(group['lr'])
        if group['weight_decay']:
            master.mul_(1.0 - lr * group['weight_decay'])
        exp_avg.mul_(beta1).add_(grad, alpha=1.0-beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0-beta2)
        denom = exp_avg_sq.sqrt().mul_(1.0/math.sqrt(1.0-beta2**step)).add_(group['eps'])
        master.addcdiv_(exp_avg, denom, value=-lr/(1.0-beta1**step))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('The GRPO full-policy optimizer expects precomputed gradients')
        self.updated_numel = 0
        ready_evt = torch.cuda.Event()
        ready_evt.record(torch.cuda.current_stream(self._device))
        for s in self._streams:
            s.wait_event(ready_evt)

        for p in self._step_counts:
            if p.grad is not None:
                self._step_counts[p] += 1

        for ci, (gi, start, end, slices) in enumerate(self._chunks):
            active = [part for part in slices if part[0].grad is not None]
            if not active:
                continue
            group = self.param_groups[gi]

            total = end - start
            cm = self._master_buf[start:end]
            ce1 = self._exp_avg_buf[start:end]
            ce2 = self._exp_avg_sq_buf[start:end]
            s = self._streams[ci & 1]
            gm, ge1, ge2, gg = self._slots[ci & 1]
            with torch.cuda.stream(s):
                gm_v = gm[:total]
                ge1_v = ge1[:total]
                ge2_v = ge2[:total]
                gg_v = gg[:total]
                gm_v.copy_(cm, non_blocking=True)
                ge1_v.copy_(ce1, non_blocking=True)
                ge2_v.copy_(ce2, non_blocking=True)

                for p, p0, p1, coff in active:
                    n = p1 - p0
                    gg_v[coff:coff+n].copy_(p.grad.detach().reshape(-1)[p0:p1])
                    self.updated_numel += n
                step_n = self._step_counts[active[0][0]]
                if len(active) == len(slices) and all(self._step_counts[p] == step_n for p, *_ in active):
                    self._update_fp32(gm_v, ge1_v, ge2_v, gg_v, group, step_n)
                else:
                    for p, p0, p1, coff in active:
                        part = slice(coff, coff+p1-p0)
                        self._update_fp32(gm_v[part], ge1_v[part], ge2_v[part], gg_v[part],
                                          group, self._step_counts[p])
                for p, p0, p1, coff in active:
                    p.detach().reshape(-1)[p0:p1].copy_(gm_v[coff:coff+p1-p0])

                cm.copy_(gm_v, non_blocking=True)
                ce1.copy_(ge1_v, non_blocking=True)
                ce2.copy_(ge2_v, non_blocking=True)

        for s in self._streams:
            s.synchronize()


def read_tasks(path, steps):
    open_file = gzip.open if path.suffix == '.gz' else open
    with open_file(path, 'rt') as f:
        rows = []
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) == N * steps:
                    break
    if len(rows) != steps*N or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Need {steps*N} distinct training questions for {steps} updates.')
    for start in range(0, len(rows), N):
        if collections.Counter(r['domain'] for r in rows[start:start+N]) != {'taco':4,'musique':4,'logiqa':4,'dapo':4}:
            raise ValueError('Each 16-question batch requires four questions per training domain.')
    return rows


def fingerprint(tensors):
    h = hashlib.sha256()
    for p in tensors:
        flat = p.detach().reshape(-1)
        h.update(flat[::max(1, flat.numel()//96)].float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def advantages(rewards, mode='grpo'):
    centered = rewards - rewards.mean(-1, keepdim=True)
    if mode == 'drgrpo':
        return centered
    if mode != 'grpo':
        raise ValueError(f'Unknown advantage mode: {mode}')
    return centered / (rewards.std(-1, keepdim=True) + 1e-4)


def model_from(path):
    return AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')


def planner_model_name(config):
    model_type = config.get_text_config().model_type
    names = {'qwen2': 'Qwen/Qwen2.5-7B-Instruct', 'qwen3_5_text': 'Qwen/Qwen3.5-9B'}
    if model_type not in names:
        raise ValueError(f'Specify --served-model-name for model type {model_type}')
    return names[model_type]


def planner_stop_token_ids(config, tokenizer):
    # The sampler uses --generation-config vllm. Qwen3.5 has distinct model and chat EOS IDs.
    eos = config.get_text_config().eos_token_id
    model_ids = eos if isinstance(eos,(list,tuple)) else [eos]
    return sorted({token for token in [tokenizer.eos_token_id, *model_ids] if token is not None})


def render_planner_prompts(rows, tokenizer, op_root, mode='legacy'):
    sys.path.insert(0, str(op_root/'code/src'))
    from p05 import render
    for row in rows:
        content=render(row,mode)
        row['planner_prompt'] = tokenizer.apply_chat_template(
            [{'role':'user','content':content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def make_trainer(args, rows, tok, optimizer=True):
    sys.path.insert(0, str(args.op_root / 'code/src'))
    from fugu_ultra_repro.algorithms import algorithm_config
    src = args.op_root.parents[2] / 'conductor-scale-20261122-v1/code/src/fugu_ultra_repro/yinlian_full.py'
    spec = importlib.util.spec_from_file_location('conductor_full_grpo', src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    opt_kind = getattr(args, 'optimizer', 'streaming')

    class FastFullGRPOTrainer(module.FullGRPOTrainer):
        def create_optimizer(self):
            if opt_kind != 'streaming':
                return super().create_optimizer()
            if self.optimizer is None:
                decayed = set(self.get_decay_parameter_names(self.model))
                groups = [dict(params=[], weight_decay=self.args.weight_decay),
                          dict(params=[], weight_decay=0.)]
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        groups[0 if name in decayed else 1]['params'].append(p)
                self.optimizer = StreamingMasterAdamW(
                    groups, self.args.learning_rate,
                    (self.args.adam_beta1, self.args.adam_beta2), self.args.adam_epsilon,
                )
                self.master_adam = self.optimizer
            return self.optimizer

    cfg = GRPOConfig(output_dir=str(args.out), max_steps=args.steps, per_device_train_batch_size=MICRO,
        gradient_accumulation_steps=BATCH//MICRO, generation_batch_size=BATCH, num_generations=G,
        max_completion_length=1024, learning_rate=args.learning_rate,
        lr_scheduler_type='constant' if args.timing else 'cosine',
        warmup_steps=0 if args.timing else math.ceil(.03*args.steps),
        bf16=True, gradient_checkpointing=True, report_to='none', shuffle_dataset=False,
        dataloader_num_workers=0, seed=7, data_seed=7, use_vllm=False, remove_unused_columns=False,
        temperature=1., top_p=1., top_k=0, **algorithm_config('grpo'))
    def reward_placeholder(completions, **kwargs):
        raise RuntimeError('The live rollout supplies completed rewards by candidate ID.')
    data = Dataset.from_list([{'prompt':r['planner_prompt'],'task_id':r['id']} for r in rows])
    trainer = FastFullGRPOTrainer(model=model_from(args.model), args=cfg, reward_funcs=reward_placeholder,
                                  train_dataset=data, processing_class=tok)
    trainer.planner_eos_ids = planner_stop_token_ids(trainer.model.config, tok)
    if trainer.accelerator.num_processes != 1 or trainer.accelerator.gradient_accumulation_steps != 1:
        raise RuntimeError('This loop expects one GPU process, TRL loss scaling.')
    # Initialize TRL with beta zero to prevent Accelerate placing a duplicate model on GPU.
    trainer.advantage_mode = args.advantage_mode
    trainer.beta=args.kl_beta
    trainer.args.beta=args.kl_beta
    trainer.cpu_reference=model_from(args.model).to('cpu').eval().requires_grad_(False) if trainer.beta else None
    trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=cfg.gradient_checkpointing_kwargs)
    trainer.model.train()
    model = trainer.accelerator.prepare_model(trainer.model)
    if optimizer:
        trainer.create_optimizer_and_scheduler(num_training_steps=args.steps)
    trainer.current_gradient_accumulation_steps = BATCH//MICRO
    return trainer, model


def reference_logps(trainer, prompts, tokens, batches):
    """Return candidate-indexed FP32 CPU vectors. Attention includes truncated completions."""
    dev = trainer.accelerator.device
    reference = trainer.cpu_reference
    values = [None] * len(tokens)

    def compute(indices):
        prefix = [torch.as_tensor(prompts[i//G], device=dev) for i in indices]
        suffix = [torch.as_tensor(tokens[i], device=dev) for i in indices]
        def packed(parts, side):
            ids = pad(parts, padding_value=trainer.pad_token_id, padding_side=side)
            mask = pad([torch.ones_like(x) for x in parts], padding_value=0, padding_side=side)
            return ids, mask
        a, am = packed(prefix, 'left')
        b, bm = packed(suffix, 'right')
        # TRL's helper sets use_cache=False and extracts next-token log probabilities.
        logps, _ = trainer._get_per_token_logps_and_entropies(
            reference, torch.cat((a,b),1), torch.cat((am,bm),1), b.size(1), batch_size=MICRO)
        host = logps.to(device='cpu', dtype=torch.float32)
        for j,i in enumerate(indices):
            row = host[j,:len(tokens[i])].clone()
            if not row.isfinite().all():
                raise ValueError(f'Non-finite reference log probabilities for candidate {i}')
            values[i] = row
    try:
        reference.to(dev)
        with torch.inference_mode():
            for indices in batches:
                compute(indices)
    finally:
        reference.to('cpu')
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return values


def backward(trainer, model, prompts, tokens, adv, indices, completion_width=None, ref_logps=None):
    dev = trainer.accelerator.device
    ids = [torch.tensor(prompts[i//G], device=dev) for i in indices]
    completions = [torch.tensor(tokens[i], device=dev) for i in indices]
    cmask = [torch.full_like(x, int(tokens[i][-1] in trainer.planner_eos_ids))
             for i,x in zip(indices, completions)]
    batch = dict(prompt_ids=pad(ids, padding_value=trainer.pad_token_id, padding_side='left'),
                 prompt_mask=pad([torch.ones_like(x) for x in ids], padding_value=0, padding_side='left'),
                 completion_ids=pad(completions, padding_value=trainer.pad_token_id, padding_side='right'),
                 completion_mask=pad(cmask, padding_value=0, padding_side='right'), advantages=adv)
    if completion_width is not None:
        length = completion_width - batch['completion_ids'].size(1)
        batch['completion_ids'] = torch.nn.functional.pad(batch['completion_ids'], (0, length), value=trainer.pad_token_id)
        batch['completion_mask'] = torch.nn.functional.pad(batch['completion_mask'], (0, length), value=0)
    if trainer.beta:
        if ref_logps is None:
            ref_logps = reference_logps(trainer, prompts, tokens, [indices])
        ref = pad([ref_logps[i] for i in indices], padding_value=0., padding_side='right')
        extra = batch['completion_ids'].size(1) - ref.size(1)
        batch['ref_per_token_logps'] = torch.nn.functional.pad(ref, (0, extra)).to(dev)
    with trainer.compute_loss_context_manager():
        loss = trainer._compute_loss(model, batch)
    if not loss.isfinite():
        raise ValueError('Non-finite GRPO loss')
    trainer.accelerator.backward(loss)
    return loss.detach().item()


def reference_microbatches(seed):
    permutation = torch.randperm(BATCH, generator=torch.Generator().manual_seed(seed)).tolist()
    return [permutation[i:i+MICRO] for i in range(0, BATCH, MICRO)]


def run_micro(trainer, model, prompts, tokens, per_id_adv, indices, width, force=False, ref_logps=None):
    dev = trainer.accelerator.device
    adv = torch.tensor([per_id_adv[j] for j in indices], device=dev, dtype=torch.float32)
    if not force and not trainer.beta and bool((adv == 0).all()):
        return False
    backward(trainer, model, prompts, tokens, adv, indices, width, ref_logps)
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    return True


def collect_step(trainer, model, client, workers, tok, rows, step, stream_workers, log, start, served_model, replay=None):
    prompts, images, extras = trainer._tokenize_prompts([r['planner_prompt'] for r in rows])
    assert images is None and not extras and len({tuple(ids) for ids in prompts}) == N
    events = queue.Queue()
    seed = 7+step-1
    dispatch = replay.dispatch if replay is not None and step<=2 else sample_and_dispatch
    producer = threading.Thread(target=dispatch, args=(client, workers, events, tok, rows, prompts,
        step, seed, stream_workers, log.emit, served_model, trainer.planner_eos_ids))
    producer.start()
    tokens, sampled, width = None, None, None
    ref_logps, ref_seconds = None, 0.
    outcomes, ready_at, per_id_adv = [None]*BATCH, [None]*BATCH, [None]*BATCH
    counts = [0]*N
    groups, micros = [], []
    group_ready = {}
    pending = dict(enumerate(reference_microbatches(seed)))
    try:
        while pending:
            kind, obj = events.get()
            if kind == 'error':
                raise obj
            if kind == 'sampled':
                sampled_at, tokens = obj
                sampled = sampled_at-start
                width = max(map(len,tokens))
                if trainer.beta:
                    before = time.monotonic()
                    ref_logps = reference_logps(trainer, prompts, tokens, pending.values())
                    ref_seconds = time.monotonic() - before
            else:
                i, ids, outcome, ready = obj
                g = i//G
                assert outcome['candidate'] == i and outcome['task_id'] == rows[g]['id'] and outcomes[i] is None
                outcomes[i], ready_at[i] = outcome, ready-start
                counts[g] += 1
                if counts[g] != G:
                    continue
                ix = list(range(g*G,(g+1)*G))
                scores = torch.tensor([outcomes[j]['reward'] for j in ix], device=trainer.accelerator.device, dtype=torch.float32)
                adv = advantages(scores, getattr(trainer, 'advantage_mode', 'grpo'))
                per_id_adv[g*G:(g+1)*G] = adv.tolist()
                group_ready[g] = max(ready_at[j] for j in ix)
                group = dict(step=step, group=g, task_id=rows[g]['id'], ready=group_ready[g], zero_advantages=bool((adv==0).all()))
                log.emit('groups',group)
                groups.append(group)
                print('group', step, len(groups), 'of', N, round(group['ready'],1), 'zero_adv', group['zero_advantages'], flush=True)
            if width is None:
                continue
            # Keep the legacy mixed microbatch intact; pad each microbatch dynamically to its own max length (causal-mask lossless).
            if replay is not None and step==1 and len(groups)<N:
                continue
            order=replay.micro_order if replay is not None and step==1 else list(pending)
            for m in order:
                ix=pending[m]
                if not all(j//G in group_ready for j in ix):
                    continue
                begin = time.monotonic()-start
                force = len(pending)==1 and not any(not r['skipped'] for r in micros)
                active = run_micro(trainer, model, prompts, tokens, per_id_adv, ix, None, force, ref_logps)
                item = dict(step=step, microbatch=m, ready=max(group_ready[j//G] for j in ix),
                            start=begin, end=time.monotonic()-start, skipped=not active)
                micros.append(item)
                log.emit('microbatches',item)
                del pending[m]
    finally:
        producer.join()
    return dict(prompts=prompts, tokens=tokens, outcomes=outcomes, groups=groups, microbatches=micros, sampling_seconds=sampled,
                last_reward_seconds=max(ready_at), per_id_adv=per_id_adv, ref_logps=ref_logps, ref_logps_seconds=ref_seconds)


def reload_sampler(client, path):
    r = client.post('/collective_rpc', json={'method':'reload_weights','kwargs':{'weights_path':str(path)}}, timeout=300)
    r.raise_for_status()
    if r.json()['results'] != [None]:
        raise RuntimeError(f'Unexpected sampler reload response: {r.text[:250]}')
    r = client.post('/reset_prefix_cache')
    r.raise_for_status()
    if r.json().get('success') is not True:
        raise RuntimeError('Planner prefix cache could not be reset.')


def init_ipc_sync(client):
    """Attempt to initialize vLLM 0.33+ native CUDA IPC weight transfer on the private sampler."""
    try:
        r = client.post('/init_weight_transfer_engine', json={'init_info': {'packed': False}}, timeout=60)
        if r.status_code == 200:
            return True
    except httpx.HTTPError:
        pass
    return False


def sync_sampler_ipc(client, unwrapped_model, dev):
    """Zero-copy GPU-to-GPU CUDA IPC weight update directly into the colocated vLLM sampler."""
    torch.cuda.synchronize(dev)
    gpu_uuid = str(torch.cuda.get_device_properties(dev).uuid)
    names, dtype_names, shapes, ipc_handles, refs = [], [], [], [], []
    for name, tensor in unwrapped_model.named_parameters():
        w = tensor.detach().contiguous()
        refs.append(w)
        _, ipc_args = reduce_tensor(w)
        names.append(name)
        dtype_names.append(str(w.dtype).split('.')[-1])
        shapes.append(list(w.shape))
        ipc_handles.append({gpu_uuid: ipc_args})
    pickled = base64.b64encode(pickle.dumps(ipc_handles)).decode('utf-8')
    client.post('/start_weight_update', timeout=60).raise_for_status()
    client.post('/update_weights', json={'update_info': {
        'names': names,
        'dtype_names': dtype_names,
        'shapes': shapes,
        'ipc_handles_pickled': pickled,
    }}, timeout=180).raise_for_status()
    client.post('/finish_weight_update', timeout=60).raise_for_status()
    r = client.post('/reset_prefix_cache', timeout=60)
    r.raise_for_status()
    if r.json().get('success') is not True:
        raise RuntimeError('Planner prefix cache could not be reset.')
    del refs
    torch.cuda.ipc_collect()


def verify(trainer, model, args, batch, live_norm, log):
    # Capture post-clip gradients after the real timer and checkpoint export. Never take another Adam step.
    live = {name:p.grad.detach().cpu() for name,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    base = model_from(args.model)
    trainer.accelerator.unwrap_model(model).load_state_dict(base.state_dict(), strict=True)
    del base
    rewards = torch.tensor([x['reward'] for x in batch['outcomes']], dtype=torch.float32, device=trainer.accelerator.device)
    adv = advantages(rewards.reshape(N,G), args.advantage_mode).reshape(-1)
    actual = torch.tensor(batch['per_id_adv'], dtype=adv.dtype, device=adv.device)
    torch.testing.assert_close(actual, adv, atol=1.e-5, rtol=1.e-5)
    # The old trainer shuffled all 128 before splitting, and padded completions to whole-batch width.
    shuffle = torch.randperm(BATCH, generator=torch.Generator().manual_seed(7)).tolist()
    width = max(map(len, batch['tokens']))
    torch.cuda.synchronize()
    start = time.monotonic()
    for pos in range(0,BATCH,MICRO):
        ix = shuffle[pos:pos+MICRO]
        backward(trainer, model, batch['prompts'], batch['tokens'], adv[ix], ix, width, batch['ref_logps'])
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    ref_norm = float(trainer.accelerator.clip_grad_norm_(model.parameters(), trainer.args.max_grad_norm))
    totals = torch.zeros(4, dtype=torch.float64, device=adv.device)
    numel = 0
    for name,p in model.named_parameters():
        if name not in live:
            assert p.grad is None
            continue
        reference = p.grad.detach().flatten()
        value = live.pop(name).flatten()
        numel += value.numel()
        for left in range(0,value.numel(),2**21):
            a = value[left:left+2**21].to(device=adv.device, dtype=torch.float64)
            b = reference[left:left+2**21].to(torch.float64)
            totals += torch.stack((torch.dot(a,a), torch.dot(b,b), torch.dot(a,b), torch.dot(a-b,a-b)))
    aa,bb,ab,dd = totals.tolist()
    assert not live
    result = dict(advantage_mode=args.advantage_mode, learning_rate=args.learning_rate, parameters=numel, max_advantage_abs_error=float((actual-adv).abs().max()),
                  live_preclip_norm=live_norm, reference_preclip_norm=ref_norm,
                  postclip_relative_l2=math.sqrt(dd/bb) if bb else 0.0,
                  postclip_cosine=ab/math.sqrt(aa*bb) if aa and bb else None,
                  reference_backward_seconds=elapsed, reference_microbatches=BATCH//MICRO, reference_updates=0)
    log.save('gradient-check',result)
    if result['postclip_relative_l2'] > .05 or (aa and bb and result['postclip_cosine'] < .999):
        raise RuntimeError(f'Full-gradient consistency check failed: {result}')


def main(*, rows_reader=read_tasks, worker_factory=None, prompt_builder=render_planner_prompts,
         budget_error=(), budget_done=lambda:False, contract=None, budget_lr=None, replay=None):
    args = options()
    rows = rows_reader(args.train_data,args.steps)
    log = Log(args.out)
    set_seed(7)
    torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    prompt_builder(rows, tok, args.op_root,args.prompt_mode)
    workers = (worker_factory or Workers)(args.op_root, log.emit, loop_guard=not args.no_loop_guard,
                      taco_max_tokens=args.taco_worker_max_tokens, diversity_reward=args.diversity_reward,step_cost_lambda=args.step_cost_lambda)
    trainer, model = make_trainer(args,rows,tok)
    master = trainer.master_adam
    def master_signature():
        if hasattr(master, 'master_params'):
            return fingerprint(master.master_params())
        return fingerprint(p for group in master.cpu_optimizer.param_groups for p in group['params'])
    dev = trainer.accelerator.device
    shm_root = '/dev/shm' if Path('/dev/shm').is_dir() else None
    policy_hash, master_hash = fingerprint(model.parameters()), master_signature()
    with tempfile.TemporaryDirectory(prefix='conductor-live-policy-', dir=shm_root) as scratch, httpx.Client(
            transport=httpx.HTTPTransport(uds=args.sampler_socket), base_url='http://localhost', timeout=180,
            trust_env=False) as client:
        served_model = args.served_model_name or planner_model_name(trainer.model.config)
        names = [m['id'] for m in client.get('/v1/models').raise_for_status().json()['data']]
        if names != [served_model]:
            raise RuntimeError(f'Expected planner {served_model}, got {names}')
        use_ipc = init_ipc_sync(client)
        unwrapped = trainer.accelerator.unwrap_model(model)
        # Ensure the private sampler starts every run from the same policy as the trainer.
        if use_ipc:
            sync_sampler_ipc(client, unwrapped, dev)
        else:
            reload_sampler(client, args.model)
        log.save('config', dict(model=args.model, served_model_name=served_model, planner_thinking=False,
            planner_eos_token_ids=trainer.planner_eos_ids,
            prompt_template='planner tokenizer, user message, active IDs 0/1/2, enable_thinking=False',
            train_data=str(args.train_data), dataset_sha256=hashlib.sha256(args.train_data.read_bytes()).hexdigest(),
            steps=args.steps, batch_size=BATCH, questions=N, group_size=G, train_micro_batch=MICRO, accumulation=BATCH//MICRO,
            worker_model_ids=workers.models, worker_limits=workers.limits, worker_stream=args.stream_workers,
            worker_loop_guard=not args.no_loop_guard, planner_stream=True,
            worker_guard_domains=sorted(d for d in workers.max_tokens if workers.loop_guard and
                                        (d != 'taco' or workers.max_tokens[d] > 4096)),
            taco_guard='after 4096 reported tokens, 128 identical blank lines outside a Python string'
                       if workers.loop_guard and args.taco_worker_max_tokens > 4096 else 'off',
            worker_max_tokens_by_domain=workers.max_tokens, worker_context_windows=workers.context_windows,
            weight_sync='cuda_ipc' if use_ipc else 'file_reload_shm',
            seed=7, learning_rate=trainer.args.learning_rate, warmup_steps=trainer.args.warmup_steps,
            scheduler=str(trainer.args.lr_scheduler_type),
            optimizer='Streaming pinned-CPU->GPU FP32 master AdamW' if args.optimizer == 'streaming' else 'CPU FP32 master AdamW',
            policy_dtype='bfloat16', loss='trl.grpo',
            scheduling='ready mixed microbatches, dynamic per-microbatch padding', beta=trainer.beta,
            advantage_mode=args.advantage_mode, diversity_reward=workers.diversity_reward,
            step_cost_lambda=args.step_cost_lambda,prompt_mode=args.prompt_mode,
            step2_contract=contract,
            reward=contract['reward'] if contract else '0 if invalid or incorrect; else max(0.1,1-lambda*(K-1))'+(' + correct trajectory diversity bonus' if workers.diversity_reward else '')))
        scratch = Path(scratch)
        completed = 0
        for step in range(1,args.steps+1):
            if budget_done():break
            batch_rows = rows[(step-1)*N:step*N]
            model.zero_grad(set_to_none=True)
            trainer.state.global_step = step-1
            if budget_lr is not None:
                scheduled=budget_lr(args.learning_rate,step,args.steps)
                for group in master.param_groups:
                    group['lr']=scheduled
            lr = master.param_groups[0]['lr']
            start = time.monotonic()
            kl_start=len(trainer._metrics['train']['kl']) if trainer.beta else 0
            try:
                batch = collect_step(trainer, model, client, workers, tok, batch_rows, step, args.stream_workers, log, start, served_model, replay)
            except budget_error:
                model.zero_grad(set_to_none=True)
                if not budget_done():raise
                break
            update_start = time.monotonic()-start
            norm = float(trainer.accelerator.clip_grad_norm_(model.parameters(),trainer.args.max_grad_norm))
            if not math.isfinite(norm):
                raise RuntimeError('Non-finite gradient norm')
            master.step()
            trainer.lr_scheduler.step()
            trainer.state.global_step = step
            torch.cuda.synchronize(dev)
            next_policy, next_master = fingerprint(model.parameters()), master_signature()
            if replay is not None and step==1:
                replay.verify_update(policy_hash,master_hash,next_policy,next_master,lr)
            end = time.monotonic()-start
            sync_seconds = None
            if step < args.steps or args.measure_sync:
                sync_t0 = time.monotonic()
                if use_ipc:
                    sync_sampler_ipc(client, unwrapped, dev)
                else:
                    unwrapped.save_pretrained(scratch)
                    reload_sampler(client, scratch)
                sync_seconds = time.monotonic() - sync_t0
            groups = batch['groups']
            last = batch['last_reward_seconds']
            active = [m for m in batch['microbatches'] if not m['skipped']]
            outs = batch['outcomes']
            record = dict(step=step, seconds=end, ref_logps_seconds=batch['ref_logps_seconds'], sampling_seconds=batch['sampling_seconds'], last_reward_seconds=last,
                update_start_seconds=update_start, clip_adam_verify_seconds=end-update_start, post_reward_seconds=end-last,
                sync_seconds=sync_seconds,
                total_step_with_sync_seconds=(end + sync_seconds) if sync_seconds is not None else end,
                overlap_backward_seconds=sum(max(0.,min(last,g['end'])-g['start']) for g in active),
                microbatch_backward_seconds=sum(g['end']-g['start'] for g in active),
                zero_advantage_groups=sum(g['zero_advantages'] for g in groups), skipped_microbatches=BATCH//MICRO-len(active),
                valid=sum(o['valid'] for o in outs), correct=sum(o['correct'] for o in outs), mean_reward=sum(o['reward'] for o in outs)/BATCH,
                reward_histogram=dict(collections.Counter(o['reward'] for o in outs)),
                group_completion_order=[g['group'] for g in groups], trainable_parameters_with_grad=master.updated_numel,
                policy_before=policy_hash, policy_after=next_policy, master_before=master_hash, master_after=next_master,
                lr=lr, learning_rate=args.learning_rate, advantage_mode=args.advantage_mode, preclip_grad_norm=norm)
            from p05 import collapse
            kl=trainer._metrics['train']['kl'][kl_start:] if trainer.beta else []
            record.update(collapse(outs,sum(kl)/len(kl) if kl else 0.))
            log.emit('steps',record)
            print('updated', step, 'seconds', round(end,2), 'sync', round(sync_seconds,3) if sync_seconds is not None else None,
                  'correct', record['correct'], 'grad norm', norm, flush=True)
            if args.timing and (next_master == master_hash or next_policy == policy_hash):
                raise RuntimeError('Timing step did not change both policy and FP32 master weights')
            completed = step
            policy_hash, master_hash = next_policy, next_master
        destination = args.out / f'policy-step-{completed}'
        unwrapped.save_pretrained(destination)
        tok.save_pretrained(destination)
        if not args.timing:
            torch.save(master.state_dict(), args.out/'optimizer.pt')
            torch.save(trainer.lr_scheduler.state_dict(), args.out/'scheduler.pt')
        if args.verify_gradients:
            verify(trainer, model, args, batch, norm, log)
        log.save('status',dict(completed=True, optimizer_steps=completed, policy_checkpoint=str(destination),
                               gradient_verification=args.verify_gradients, weight_sync='cuda_ipc' if use_ipc else 'file_reload_shm'))
    workers.close()


if __name__ == '__main__':
    main()
