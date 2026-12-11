import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from settings import BASE, BENCH, CODE, GRAFT, HOME, INSTRUCTION, LEVELS, MODEL, OUT

sys.path.insert(0,str(CODE/'src'))
import fugu_ultra_repro
fugu_ultra_repro.__path__=list(dict.fromkeys([str(CODE/'src/fugu_ultra_repro'),
    *fugu_ultra_repro.__path__,str(GRAFT/'src/fugu_ultra_repro')]))
from fugu_ultra_repro import graft as graft_package
review_core = Path(__file__).resolve().parents[1]/'src/fugu_ultra_repro/graft'
if review_core.is_dir():
    graft_package.__path__=list(dict.fromkeys([str(review_core),*graft_package.__path__,
                                               str(GRAFT/'src/fugu_ultra_repro/graft')]))
from fugu_ultra_repro.conductor import parse_workflow, worker_messages
from fugu_ultra_repro.workflow import InvalidWorkflow
from fugu_ultra_repro.gateway_workers import WORKERS, options
from fugu_ultra_repro.math_training import planner_prompt
from fugu_ultra_repro.mixed_scoring import grade_task
from fugu_ultra_repro.graft.fork import execute_branch

LOCAL_STOPS = ['\n    '*12, '\n        '*12, '\n'*16]
RESPONSE_PROTOCOL = 'p0-worker-v2'

def rows(path):
    with path.open() as f:
        return [json.loads(l) for l in f]

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)

def prompt(tokenizer,q,ids):
    text=planner_prompt(q,active_ids=ids,example_ids=(1,2))
    return tokenizer.apply_chat_template([{'role':'system','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)

def correct(task,cache):
    return int(grade_task(cache[-1]['answer'],task,allow_unanchored=cache[-1]['finish_reason']=='stop')['correct'])

class Exhausted(Exception):
    pass

class CacheMiss(Exception):
    """First missing step in an otherwise reproducible cache replay."""
    def __init__(self, step):
        super().__init__(step)
        self.step=step

class Workers:
    def __init__(self,arm,*,output=None,roles=None,read_roots=(),protocol=RESPONSE_PROTOCOL,cache_only=False):
        if protocol not in ('legacy-v1',RESPONSE_PROTOCOL):raise ValueError('unknown response protocol')
        self.arm=arm
        self.path=(Path(output) if output is not None else OUT)/arm
        self.protocol=protocol;self.cache_only=cache_only
        self.read_roots=tuple(Path(p) for p in read_roots)
        if not cache_only:self.path.mkdir(parents=True,exist_ok=True)
        self.log=self.path/'requests.jsonl'
        self.count=sum(1 for row in rows(self.log) if row['event']=='start') if self.log.exists() else 0
        self.limit=8192 if arm in ('graft','grpo') else float('inf')
        self.lock=threading.Lock()
        self.cache_hits=0;self.successful_calls=0
        local_caps=(32,64,32)
        api_cap=int(os.environ.get('GRAFT_API_CONCURRENCY','8'))
        self.gates=[threading.Semaphore(local_caps[i] if i<3 else api_cap) for i in range(4)]
        self.models={**WORKERS,3:MODEL}
        if cache_only:return
        from openai import OpenAI
        selected=tuple(self.models) if roles is None else tuple(roles)
        spec=json.loads((CODE/'configs/experiment-additional-worker.json').read_text()) if 3 in selected else {}
        self.clients={}
        for i in selected:
            key=Path(spec['api_key_file']) if i==3 else HOME/'services/h-vllm-0930/api_key'
            client=OpenAI(base_url=spec['base_url'] if i==3 else f'http://127.0.0.1:{18101+i}/v1',
                          api_key=key.read_text().strip(),timeout=300,max_retries=0)
            self.clients[i]=client
            if self.models[i] not in {m.id for m in client.models.list().data}:
                raise RuntimeError('Missing worker '+self.models[i])
    def log_row(self,r):
        with self.log.open('a') as f:f.write(json.dumps(r)+'\n')
    def branch(self,task,steps,assignment,key,cache=None,rerun=None):
        def request(role,q,s,ctx,k):
            msgs=[dict(role='system',content=INSTRUCTION)]+worker_messages(q,s,ctx)
            model=self.models[role]
            params=dict(model=model,messages=msgs,temperature=.2,max_tokens=4096,**options(model))
            if role==3:
                params['reasoning_effort']='low'
            elif self.protocol==RESPONSE_PROTOCOL:
                params['stop']=LOCAL_STOPS
            contract=[RESPONSE_PROTOCOL,task['id'],k,params]
            signature=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
            return params,signature

        if cache is not None:
            if len(cache)!=len(steps) or any(not isinstance(row,dict) or not isinstance(row.get('answer'),str) for row in cache):
                cache=None
            else:
                rerun=set(rerun) if rerun is not None else {k for k,s in enumerate(steps) if assignment[k]!=s.worker}
                for k,s in enumerate(steps):
                    if k in rerun or rerun.intersection(s.access):
                        rerun.add(k)
                        continue
                    ctx=[dict(step=j,subtask=steps[j].subtask,answer=cache[j]['answer']) for j in s.access]
                    _,signature=request(assignment[k],task['question'],s.subtask,ctx,k)
                    if self.protocol==RESPONSE_PROTOCOL and (cache[k].get('request_signature')!=signature or cache[k].get('response_protocol')!=RESPONSE_PROTOCOL):
                        rerun.add(k)

        def call(role,q,s,ctx,k):
            params,signature=request(role,q,s,ctx,k)
            model=params['model']
            if self.protocol=='legacy-v1':
                digest=hashlib.sha256(json.dumps([task['id'],key,k,params],sort_keys=True).encode()).hexdigest()
                prefix=Path('responses')
            else:
                digest=hashlib.sha256(json.dumps([key,signature]).encode()).hexdigest()
                prefix=Path('responses')/self.protocol
            relative=prefix/digest[:2]/(digest+'.json')
            file=self.path/relative
            for directory in (self.path,*self.read_roots):
                cached=directory/relative
                if cached.is_file():
                    row=json.loads(cached.read_text())
                    if ('answer' not in row or not isinstance(row['answer'],str) or not row.get('finish_reason')
                        or (self.protocol==RESPONSE_PROTOCOL and
                            (row.get('request_signature')!=signature or row.get('response_protocol')!=self.protocol))):
                        raise ValueError(f'incompatible cached response at {cached}')
                    with self.lock:self.cache_hits+=1
                    return row
            if self.cache_only:raise CacheMiss(k)
            from openai import APIConnectionError, APIStatusError
            with self.gates[role]:
                for attempt in range(2):
                    with self.lock:
                        if self.count>=self.limit:raise Exhausted
                        self.count+=1
                        number=self.count
                        self.log_row(dict(event='start',n=number,time=time.time(),task=task['id'],branch=key,step=k,model=model,effort=params.get('reasoning_effort'),hash=digest))
                    try:
                        res=self.clients[role].chat.completions.create(**params)
                        msg=res.choices[0]; usage=res.usage
                        guard_hit=role!=3 and getattr(msg,'stop_reason',None) in params.get('stop',())
                        if usage is None or (not msg.message.content and msg.finish_reason!='length' and not guard_hit):
                            raise RuntimeError('Incomplete worker response')
                        content=msg.message.content or ''
                        result=dict(answer=content, finish_reason='loop_guard' if guard_hit else msg.finish_reason,
                                    completion_tokens=usage.completion_tokens, response_protocol=self.protocol,
                                    request_signature=signature)
                        save(file,result)
                        with self.lock:
                            self.successful_calls+=1
                            self.log_row(dict(event='finish',n=number,time=time.time(),usage=usage.model_dump()))
                        return result
                    except Exception as exc:
                        with self.lock:self.log_row(dict(event='error',n=number,time=time.time(),kind=type(exc).__name__))
                        if attempt or not (isinstance(exc,APIConnectionError) or isinstance(exc,APIStatusError) and exc.status_code in (408,429,500,502,503,504)):raise
                        time.sleep(2)
        return execute_branch(steps,assignment,task['question'],call,cache,rerun)

def parallel(fn,items):
    cap=int(os.environ.get('GRAFT_POOL_WORKERS','64'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=cap) as pool:return list(pool.map(fn,items))
