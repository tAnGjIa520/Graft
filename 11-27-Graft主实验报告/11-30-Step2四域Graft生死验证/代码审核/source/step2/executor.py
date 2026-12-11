import json
import re
import threading
import time
from pathlib import Path

import httpx
from fugu_ultra_repro.conductor import execute, parse_workflow, worker_messages
from fugu_ultra_repro.gateway_workers import options
from fugu_ultra_repro.workflow import InvalidWorkflow,Step
from fugu_ultra_repro.graft.utility import Utility
from heldout_baselines import DIRECT_TASK
from responses import REFUSAL_1301
from rollout import SYSTEM, WS_STOPS, WorkerContextOverflow, Workers


def response_error(response,messages):
    try:body=response.text
    except httpx.ResponseNotRead:body=response.read().decode('utf-8','replace')
    auth=response.request.headers.get('authorization','').split(' ',1)[-1]
    if auth:body=body.replace(auth,'[redacted]')
    for msg in messages:
        content=msg['content']
        if content:
            for form in (content,json.dumps(content,ensure_ascii=False)[1:-1],json.dumps(content)[1:-1]):
                body=body.replace(form,'[input redacted]')
    body=re.sub(r'(?i)(bearer\s+|sk-)[a-z0-9._-]+',r'\1[redacted]',body)
    body=re.sub(r'(?i)("(?:api[_-]?key|token|authorization|password)"\s*:\s*")[^"]*',r'\1[redacted]',body)
    body=re.sub(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}','[email redacted]',body)
    return RuntimeError(f'Worker status_code={response.status_code} response={body[:500]}')


class Transport(Workers):
    """Reuse the released local clients, model registry, stream guards and task grader."""
    def __init__(self,op,cache):
        super().__init__(op,lambda *_:None,loop_guard=True,taco_max_tokens=6144,diversity_reward=False)
        spec=json.loads((op/'code/configs/experiment-additional-worker.json').read_text())
        if spec['model']!='glm-5.3-flash':raise ValueError('unexpected paid worker')
        self.models={**self.models,3:spec['model']}
        endpoint=spec['base_url'].rstrip('/')
        if not endpoint.endswith('/v1'):raise ValueError('expected OpenAI-compatible /v1 endpoint')
        self.http_clients[3]=httpx.Client(base_url=endpoint[:-3]+'/',
            headers={'Authorization':'Bearer '+Path(spec['api_key_file']).read_text().strip()},
            trust_env=False,timeout=300,transport=httpx.HTTPTransport(retries=0))
        for local_role in (0,1,2):
            self.http_clients[local_role].event_hooks['response'].append(self.check_local_response)
        self.limits[3]=4
        self.gates[3]=threading.BoundedSemaphore(self.limits[3])
        self.cache=cache

    @staticmethod
    def check_local_response(response):
        if response.status_code==200:return
        try:messages=json.loads(response.request.content).get('messages',[])
        except (ValueError,httpx.RequestNotRead):messages=[]
        raise response_error(response,messages)

    def call(self,task,index,role,subtask,context,seed,stage,ceiling):
        domain=task['domain'];model=self.models[role]
        messages=[dict(role='system',content=SYSTEM[domain]),*worker_messages(task['question'],subtask,context)]
        if role==0:
            messages=[dict(msg,content=' ') if msg['role']=='assistant' and msg['content']=='' else msg
                      for msg in messages]
        if role==3:
            payload=dict(model=model,messages=messages,temperature=.2,max_tokens=self.max_tokens[domain],reasoning_effort='low')
            def send_paid(reserve_retry):
                with self.gates[role]:return self._request_raw_buffered(role,payload,300,reserve_retry=reserve_retry)
            return self.cache.request(stage,task['id'],index,payload,True,send_paid,ceiling,retryable=True)[0]
        guard=domain!='taco'
        request=dict(model=model,messages=messages,**options(model).get('extra_body',{}))
        budget=self.max_tokens[domain]
        if domain=='taco':
            count=self.http_clients[role].post('/tokenize',json=request).raise_for_status().json()['count']
            budget=min(budget,self.context_windows[role]-count)
            if budget<1:raise WorkerContextOverflow('TACO worker context exhausted')
        payload=dict(request,max_tokens=budget,temperature=.2,seed=seed+index)
        if guard:payload['stop']=WS_STOPS
        taco_guard=not guard and budget>4096
        stream=taco_guard or (guard and role==1)
        key=dict(payload,stream=stream)
        if stream:key['stream_options']={'include_usage':True,'continuous_usage_stats':True}
        def send():
            with self.gates[role]:
                if stream:return self._request_raw_stream(role,payload,guard,300,taco_guard=taco_guard)
                return self._request_raw_buffered(role,payload,300)
        return self.cache.request(stage,task['id'],index,key,False,send,ceiling)[0]

    def _request_raw_buffered(self,role,payload,timeout,*,reserve_retry=None):
        if role!=3:return super()._request_raw_buffered(role,payload,timeout)
        for delay in (5,15,30,60,None):
            response=self.http_clients[role].post('/v1/chat/completions',json=payload,timeout=timeout)
            if response.status_code not in (429,502,503,504) or delay is None or reserve_retry is None:
                break
            time.sleep(delay)
            reserve_retry(response.status_code)
        if response.status_code!=200:
            if response.status_code==400:
                try:body=response.json()
                except ValueError:body=None
                error=body.get('error') if isinstance(body,dict) else None
                if isinstance(error,dict) and error.get('code')=='1301':return REFUSAL_1301
            raise response_error(response,payload['messages'])
        data=response.json()
        choice=data['choices'][0]
        content=choice['message']['content']
        if choice['finish_reason'] not in ('stop','length') or not isinstance(content,str):
            raise RuntimeError('Incomplete GLM worker result')
        return content,choice['finish_reason'],data.get('usage'),None,'server_final'


class Engine:
    def __init__(self,transport):self.transport=transport

    def branch(self,task,steps,route,seed,stage,base=None,ceiling=None):
        if len(route)!=len(steps):raise ValueError('unaligned route')
        signature=[[s.subtask,list(s.access)] for s in steps]
        if base and (base['id'],base['signature'],base['seed'])!=(task['id'],signature,seed):
            raise ValueError('base belongs to another problem, plan or sample')
        if base and list(route)==base['route']:return base
        answers=[];calls=[]
        try:
            for k,(s,w) in enumerate(zip(steps,route)):
                if base and k<len(base['answers']) and w==base['route'][k] and all(answers[i]==base['answers'][i] for i in s.access):
                    answer=base['answers'][k]
                else:
                    context=[dict(subtask=steps[i].subtask,answer=answers[i]) for i in s.access]
                    answer=self.transport.call(task,k,w,s.subtask,context,seed,stage,ceiling)
                answers.append(answer);calls.append(w)
        except WorkerContextOverflow:
            pass
        valid=bool(answers) and len(answers)==len(route)
        correct=bool(self.transport.score(task,answers[-1])) if valid else False
        return dict(id=task['id'],signature=signature,seed=seed,route=list(route),calls=calls,
                    valid=valid,correct=int(correct),answers=answers)

    def direct(self,task,seed,stage):
        return self.branch(task,[Step(DIRECT_TASK,3,())],[3],seed,stage)


def rl_reward(result,utility=Utility(.15,5)):
    return utility.value(result['correct'],result['calls']) if result['valid'] else -utility.alpha-.1
