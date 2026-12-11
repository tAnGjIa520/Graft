"""Dispatch each streamed planner completion and return each scored trajectory by ID."""
import collections
import concurrent.futures
import io
import json
import re
import subprocess
import sys
import threading
import time
import tokenize
from pathlib import Path

import httpx

SYSTEM = {
    'taco': 'When giving the final solution, output a complete Python 3 program in a fenced python block that reads stdin and writes stdout.',
    'musique': 'When answering the original question, put only the short answer span in <answer>...</answer>.',
    'dapo': 'When answering the original problem, put the final integer in <answer>...</answer>.',
    'logiqa': 'For the final answer, return the option letter inside <answer>...</answer>.',
}

WORKER_MAX_TOKENS = 4096
TACO_MAX_TOKENS = 6144

# Heuristic stops for text tasks. Whitespace and repeated lines can be meaningful Python source.
WS_STOPS = [
    '\n    ' * 12,
    '\n        ' * 12,
    '\n' * 16,
]
_WS_LINES_RE = re.compile(r'(?:\n[ \t]*){12,}$')
_TACO_BLANK_TAIL = re.compile(r'\n([ \t]{0,32})(?:\n\1){127,}(?:\n[ \t]{0,32})?\Z')
_FENCE_LINE = re.compile(r'^```([^\n]*)\n', re.MULTILINE)


def has_token_counts(usage):
    return isinstance(usage, dict) and all(
        type(usage.get(key)) is int and usage[key] >= 0 for key in ('prompt_tokens', 'completion_tokens')
    )


def taco_blank_loop(text):
    """Recognize 128 identical blank lines outside a string in an explicit Python block."""
    blank = _TACO_BLANK_TAIL.search(text)
    if blank is None:
        return False
    prefix = text[:blank.start()] + '\n'
    fences = list(_FENCE_LINE.finditer(prefix))
    if not fences or fences[0][1].strip().lower() not in ('python', 'python3', 'py'):
        return False
    if len(fences) == 1:
        source = prefix[fences[0].end():]
    elif len(fences) == 2 and not fences[1][1].strip() and not prefix[fences[1].end():].strip():
        source = prefix[fences[0].end():fences[1].start()]
    else:
        return False
    if not source.strip():
        return False
    try:
        return all(t.type != tokenize.ERRORTOKEN for t in tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):
        return False


def detect_rep_loop(text):
    """Detect degenerate consecutive or quasi-periodic repetition loops at the tail of text."""
    if _WS_LINES_RE.search(text):
        return 'ws_lines'
    tail = text[-3600:]
    n = len(tail)
    if n < 300:
        return None
    anchor = tail[-24:]
    pos = tail.rfind(anchor, 0, n - 24)
    while pos != -1:
        period = (n - 24) - pos
        if period > 600:
            break
        unit = tail[n - period:]
        k = 1
        cur = n - period
        while cur >= period and tail[cur - period:cur] == unit:
            k += 1
            cur -= period
        if (k >= 5 and k * period >= 180) or (period >= 8 and k >= 8 and k * period >= 120):
            return f'period_{period}x{k}'
        pos = tail.rfind(anchor, 0, pos)
    for plen in range(6, 24):
        unit = tail[-plen:]
        if not unit.strip():
            continue
        k = 1
        cur = n - plen
        while cur >= plen and tail[cur - plen:cur] == unit:
            k += 1
            cur -= plen
        if k >= 10 and k * plen >= 100:
            return f'tiny_{plen}x{k}'
    if n >= 1800:
        recent = [ln.strip() for ln in tail.splitlines() if ln.strip()][-20:]
        if len(recent) == 20 and all(len(ln) >= 36 for ln in recent):
            _, top_cnt = collections.Counter(recent).most_common(1)[0]
            if top_cnt >= 8 and len(set(recent)) <= 4:
                return f'line_bag_{top_cnt}of20_uniq{len(set(recent))}'
    return None


def trim_loop_tail(text, kind):
    """Strip degenerate trailing whitespace/repetition before passing context downstream."""
    if not kind:
        return text
    if kind == 'ws_lines':
        match = _WS_LINES_RE.search(text)
        return text[:match.start()] if match else text
    m = re.match(r'(?:period|tiny)_(\d+)x(\d+)$', kind)
    if m:
        period, count = int(m.group(1)), int(m.group(2))
        drop = period * max(0, count - 1)
        if period and count > 1 and period*count <= len(text) and text.endswith(text[-period:]*count):
            return text[:-drop]
    # The server already excludes its matched stop. A bag of lines has no exact repeated span.
    return text


class WorkerContextOverflow(Exception):
    """The complete TACO prompt leaves no room for an output token."""


class Workers:
    def __init__(self, op_root, emit, loop_guard=True, taco_max_tokens=TACO_MAX_TOKENS, *, diversity_reward=True, step_cost_lambda=0.):
        sys.path.insert(0, str(op_root / 'code/src'))
        sys.path.insert(0, str(op_root / 'smoke-four-domains'))
        from fugu_ultra_repro.gateway_workers import WORKERS
        from score import grade
        self.grade = grade
        self.score_script = op_root / 'smoke-four-domains/score.py'
        self.emit = emit
        self.loop_guard = loop_guard
        self.diversity_reward = diversity_reward
        self.step_cost_lambda=step_cost_lambda
        if taco_max_tokens < 1:
            raise ValueError('TACO output budget must be positive')
        self.max_tokens = {domain: taco_max_tokens if domain == 'taco' else WORKER_MAX_TOKENS for domain in SYSTEM}
        self.models = WORKERS
        self.limits = {0: 32, 1: 64, 2: 32}
        self.gates = {i: threading.BoundedSemaphore(cap) for i, cap in self.limits.items()}
        self.judge_gate = threading.BoundedSemaphore(8)
        key = Path('/mnt/shared-storage-user/solution/tangjia/services/h-vllm-0930/api_key').read_text().strip()
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
        self.http_clients = {
            i: httpx.Client(
                base_url=f'http://127.0.0.1:{18101+i}',
                headers={'Authorization': f'Bearer {key}'},
                timeout=httpx.Timeout(180.0, connect=15.0),
                limits=limits,
                trust_env=False,
            )
            for i in self.models
        }
        self.context_windows = {}
        for i, client in self.http_clients.items():
            models = client.get('/v1/models').raise_for_status().json()['data']
            if [row['id'] for row in models] != [self.models[i]]:
                raise RuntimeError(f'Unexpected model on worker {i}')
            self.context_windows[i] = int(models[0]['max_model_len'])

    def close(self):
        for c in self.http_clients.values():
            c.close()

    def score(self, row, answer):
        if row['domain'] != 'taco':
            return self.grade(row, answer)
        with self.judge_gate:
            result = subprocess.run(['/usr/bin/python3', str(self.score_script)],
                                    input=json.dumps([{'domain': 'taco', 'tests': row['tests']}, answer]),
                                    text=True, capture_output=True, timeout=15+6*len(row['tests']), check=True)
        return json.loads(result.stdout)

    def _request_raw_stream(self, role, payload, guard, timeout, *, taco_guard=False):
        payload = dict(payload, stream=True, stream_options={'include_usage': True, 'continuous_usage_stats': True})
        chunks = []
        total_chars = 0
        chunk_count = 0
        finish_reason = None
        stop_reason = None
        usage = None
        final_usage = None
        loop_guard = None
        with self.http_clients[role].stream('POST', '/v1/chat/completions', json=payload, timeout=timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith('data:'):
                    continue
                body = line[5:].strip()
                if body == '[DONE]':
                    break
                ev = json.loads(body)
                if 'error' in ev:
                    raise RuntimeError(ev['error'])
                if has_token_counts(ev.get('usage')):
                    usage = ev['usage']
                for ch in ev.get('choices') or ():
                    delta = ch.get('delta') or {}
                    text = delta.get('content')
                    if text:
                        chunks.append(text)
                        total_chars += len(text)
                        chunk_count += 1
                        check_taco = taco_guard and usage is not None and usage['completion_tokens'] >= WORKER_MAX_TOKENS
                        if (guard or check_taco) and ch.get('finish_reason') is None and total_chars >= 300 and chunk_count % 32 == 0:
                            joined = ''.join(chunks)
                            chunks = [joined]
                            kind = detect_rep_loop(joined) if guard else ('taco_blank_loop' if taco_blank_loop(joined) else None)
                            if kind is not None:
                                source = 'server_at_cancel' if usage is not None else 'unavailable'
                                return trim_loop_tail(joined, kind), 'loop_guard', usage or {}, kind, source
                    if ch.get('finish_reason') is not None:
                        finish_reason = ch['finish_reason']
                        stop_reason = ch.get('stop_reason')
                if finish_reason is not None and has_token_counts(ev.get('usage')):
                    final_usage = ev['usage']
        content = ''.join(chunks)
        if guard and stop_reason in WS_STOPS:
            loop_guard = 'ws_stop'
        if finish_reason not in ('stop', 'length') or final_usage is None:
            raise RuntimeError('Incomplete worker result')
        return content, finish_reason, final_usage, loop_guard, 'server_final'

    def _request_raw_buffered(self, role, payload, timeout):
        resp = self.http_clients[role].post('/v1/chat/completions', json=dict(payload, stream=False), timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        choice = data['choices'][0]
        finish_reason = choice.get('finish_reason')
        usage = data.get('usage')
        content = (choice.get('message') or {}).get('content')
        if finish_reason not in ('stop', 'length') or not has_token_counts(usage) or not isinstance(content, str):
            raise RuntimeError('Incomplete worker result')
        loop_guard = 'ws_stop' if choice.get('stop_reason') in payload.get('stop', ()) else None
        return content, finish_reason, usage, loop_guard, 'server_final'

    def execute(self, step, idx, row, plan, stream, *, worker_seed=None):
        from fugu_ultra_repro.conductor import execute, parse_workflow, worker_messages
        from fugu_ultra_repro.gateway_workers import options
        from fugu_ultra_repro.workflow import InvalidWorkflow

        calls = []
        def dispatch(role, question, subtask, context):
            messages = [dict(role='system', content=SYSTEM[row['domain']])]
            messages += worker_messages(question, subtask, context)
            name = self.models[role]
            domain = row['domain']
            guard = self.loop_guard and domain != 'taco'
            request = dict(model=name, messages=messages, **options(name).get('extra_body', {}))
            requested = self.max_tokens[domain]
            timeout = httpx.Timeout(180.0 * max(1, requested / WORKER_MAX_TOKENS), connect=15)
            with self.gates[role]:
                for attempt in range(3):
                    started = time.time()
                    try:
                        budget = requested
                        if domain == 'taco':
                            encoded = self.http_clients[role].post('/tokenize', json=request).raise_for_status().json()
                            prompt_tokens, window = encoded['count'], self.context_windows[role]
                            budget = min(requested, window - prompt_tokens)
                            if budget < 1:
                                raise WorkerContextOverflow(f'TACO worker {name}, substep {len(calls)}: '
                                                            f'{prompt_tokens} prompt tokens, context window {window}')
                        payload = dict(request, temperature=.2, max_tokens=budget)
                        if worker_seed is not None:
                            payload['seed'] = worker_seed + len(calls)
                        if guard:
                            payload['stop'] = WS_STOPS
                        taco_guard = domain == 'taco' and self.loop_guard and budget > WORKER_MAX_TOKENS
                        if stream or taco_guard or (guard and role == 1):
                            reply = self._request_raw_stream(role, payload, guard, timeout, taco_guard=taco_guard)
                        else:
                            reply = self._request_raw_buffered(role, payload, timeout)
                        break
                    except httpx.HTTPError as exc:
                        code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                        self.emit('api-errors', dict(step=step, candidate=idx, worker=role, attempt=attempt+1,
                                                      error=type(exc).__name__, status=code))
                        if attempt == 2 or code not in (None, 408, 429, 500, 502, 503, 504):
                            raise
                        time.sleep(2**attempt)
            content, finish_reason, usage, guard_hit, usage_source = reply
            call = dict(step=step, candidate=idx, worker=role, substep=len(calls), start=started,
                        seconds=time.time()-started, prompt_tokens=usage.get('prompt_tokens'),
                        completion_tokens=usage.get('completion_tokens'), usage_source=usage_source,
                        requested_max_tokens=requested, max_tokens=budget, finish_reason=finish_reason)
            if guard_hit is not None:
                call['loop_guard'] = guard_hit
            calls.append(call)
            self.emit('calls', call)
            return content

        try:
            instructions = parse_workflow(plan, self.models)
            funcs = {i: (lambda q,s,c,i=i: dispatch(i,q,s,c)) for i in self.models}
            answer, trace = execute(instructions, row['question'], funcs)
        except (InvalidWorkflow, WorkerContextOverflow) as exc:
            valid, correct, trace, error = False, False, [], str(exc)
        else:
            correct = self.score(row, answer)
            if type(correct) is not bool:
                raise ValueError('Expected a boolean grade')
            valid, error = True, None
        from p05 import reward
        route=[c['worker'] for c in calls]
        unique = len({self.models[call['worker']] for call in calls})
        bonus = min(0.1, 0.05 * max(0, unique-1)) if correct and self.diversity_reward else 0.0
        outcome = dict(step=step, candidate=idx, task_id=row['id'], domain=row['domain'], valid=valid,
                       correct=correct, route=route, distinct_workers=unique, diversity_bonus=bonus, reward=reward(valid,correct,len(route),getattr(self,'step_cost_lambda',0.))+bonus)
        self.emit('trajectories', dict(**outcome, calls=calls, error=error, workflow=plan,
                                       trace=[{k:v for k,v in item.items() if k != 'context'} for item in trace]))
        return outcome, time.monotonic()


def sample_and_dispatch(client, workers, events, tok, rows, prompts, step, seed, stream_workers, emit,
                        served_model=None, stop_token_ids=None):
    """One 16-prompt request. Finishing choices have independent, stable candidate IDs."""
    done = set()
    verified = set()
    pieces = [[] for _ in range(128)]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=64)
    if stop_token_ids is None:
        stop_token_ids = [tok.eos_token_id]
    payload = dict(prompt=prompts, n=8, temperature=1., top_p=1.,
                   top_k=-1, seed=seed, max_tokens=1024, stop_token_ids=stop_token_ids,
                   stream=True, return_token_ids=True)
    if served_model is not None:
        payload['model'] = served_model

    def deliver(future, idx, ids):
        try:
            outcome, ready = future.result()
            events.put(('score', (idx, ids, outcome, ready)))
        except BaseException as exc:
            events.put(('error', exc))

    try:
        with client.stream('POST', '/v1/completions', json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith('data:'):
                    continue
                body = line[5:].strip()
                if body == '[DONE]':
                    break
                event = json.loads(body)
                if 'error' in event:
                    raise RuntimeError(event['error'])
                for choice in event['choices']:
                    i = choice['index']
                    assert 0 <= i < 128 and i not in done
                    if choice.get('prompt_token_ids') is not None:
                        assert choice['prompt_token_ids'] == prompts[i//8]
                        verified.add(i//8)
                    pieces[i].extend(choice.get('token_ids') or [])
                    if choice['finish_reason'] is None:
                        continue
                    ids = pieces[i]
                    assert choice['finish_reason'] in ('stop','length') and 0 < len(ids) <= 1024
                    if choice['finish_reason'] == 'stop' and ids[-1] not in stop_token_ids:
                        raise RuntimeError(f'Planner stopped candidate {i} without a configured EOS token')
                    row = rows[i//8]
                    plan = tok.decode(ids, skip_special_tokens=True)
                    done.add(i)
                    emit('sampled-plans', dict(step=step, candidate=i, task_id=row['id'], token_ids=ids,
                                               finished_at=time.time(), finish_reason=choice['finish_reason']))
                    future = pool.submit(workers.execute, step, i, row, plan, stream_workers)
                    future.add_done_callback(lambda f, i=i, ids=ids: deliver(f, i, ids))
        if len(done) != 128 or len(verified) != 16:
            raise RuntimeError(f'Incomplete generation: {len(done)} plans, {len(verified)} verified prompts')
        events.put(('sampled', (time.monotonic(), pieces)))
    except BaseException as exc:
        events.put(('error', exc))
    finally:
        pool.shutdown(wait=True)
